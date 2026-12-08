"""Exercises the Python overlay and both DMA wire layouts using host RAM only."""
import array
import contextlib
import errno
import mmap
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from hardware import ROOT, load_overlay
load_overlay()
from tinygrad.runtime.support.system import APLRemotePCIDevice
from tinygrad.runtime.support.tinygpu_transport import Op, REQ, RESP, Session, exact

class ClientTest(unittest.TestCase):
  def test_fragmented_descriptor_and_dma(self):
    for v2 in (False, True):
      with self.subTest(v2=v2), tempfile.TemporaryFile(dir=ROOT/'build') as data:
        count = 4096 if v2 else 1
        page = mmap.PAGESIZE
        size = count*page
        data.truncate(size)
        segments = [(0x80000000+i*2*page,page) for i in range(count)]
        packed = b''.join(struct.pack('<QQ',*seg) for seg in segments)
        if not v2: data.write(packed+bytes(16)); data.flush()
        left,right = socket.socketpair()
        errors = []
        def peer():
          try:
            with right:
              self.assertEqual(REQ.unpack(exact(right,REQ.size))[0],15)
              right.sendall(RESP.pack(0 if v2 else 1,1 if v2 else 0,2 if v2 else 0))
              self.assertEqual(REQ.unpack(exact(right,REQ.size))[0],13 if v2 else 2)
              reply = RESP.pack(0,size,7)
              right.sendmsg([reply[:1]],[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array('i',[data.fileno()]))])
              right.sendall(reply[1:])
              if v2:
                right.sendall(struct.pack('<I',count)+packed)
                self.assertEqual(REQ.unpack(exact(right,REQ.size))[0:4],(14,0,0,7))
                right.sendall(RESP.pack(0,0,0))
          except BaseException as e: errors.append(e)
        t = threading.Thread(target=peer)
        t.start()
        with left:
          dev = object.__new__(APLRemotePCIDevice)
          dev.session, dev._pool, dev._dma, dev._pooled_size = Session(left), {}, {}, 0
          view, pages = dev.alloc_sysmem(size)
          self.assertEqual(dev.dma_runs(view), segments)
          self.assertEqual(len(pages), size//4096)
          self.assertEqual(pages[1],segments[0][0]+4096)
          self.assertEqual(bytes(view[0:32]),bytes(32))
          view[0:4] = b'test'
          dev.release_sysmem(view)
          if not v2:
            another, _ = dev.alloc_sysmem(size)
            self.assertEqual(another.addr,view.addr)
            self.assertEqual(bytes(another[:4]), bytes(4))
            dev.release_sysmem(another)
            dev._pool.pop((size,False))[0][0].close()
        t.join(timeout=2)
        self.assertFalse(t.is_alive())
        if errors: raise errors[0]

  def test_v1_posted_batch_order(self):
    left, right = socket.socketpair()
    received, errors = [], []
    def peer():
      try:
        with right:
          self.assertEqual(REQ.unpack(exact(right,REQ.size))[0],15)
          right.sendall(RESP.pack(1,0,0))
          self.assertEqual(REQ.unpack(exact(right,REQ.size))[0],1)
          right.sendall(RESP.pack(0,0,65536))
          for _ in range(300):
            cmd, _, bar, off, width, _ = REQ.unpack(exact(right,REQ.size))
            received.append((cmd,bar,off,int.from_bytes(exact(right,width),'little')))
          self.assertEqual(REQ.unpack(exact(right,REQ.size))[0],6)
          right.sendall(RESP.pack(0,4,0)+b'done')
      except BaseException as e: errors.append(e)
    thread = threading.Thread(target=peer)
    thread.start()
    with left:
      dev = object.__new__(APLRemotePCIDevice)
      dev.sock, dev.dev_id, dev.session, dev._bars = left,0,Session(left),{}
      dev.write_batch([(0,4*i,4,i) for i in range(300)])
      self.assertEqual(dev._bulk_read(6,0,0,4),b'done')
    thread.join(timeout=2)
    if errors: raise errors[0]
    self.assertEqual(received,[(7,0,4*i,i) for i in range(300)])

  def test_ordered_gpu_shutdown(self):
    from tinygrad.runtime.ops_amd import PCIIface
    for broken in (None, 'fence', 'stop'):
      trace = []
      def step(name):
        trace.append(name)
        if broken == name: raise RuntimeError(broken)
      pci = object.__new__(APLRemotePCIDevice)
      pci.lock_fd = 42
      pci.finish_after_gpu_idle = lambda: step('finish')
      iface = SimpleNamespace(pci_dev=pci,dev=SimpleNamespace(synchronize=lambda: step('fence')),
                              dev_impl=SimpleNamespace(fini=lambda: step('stop')))
      if broken is None: PCIIface.device_fini(iface)
      else:
        with self.assertRaises(RuntimeError): PCIIface.device_fini(iface)
      self.assertEqual(trace,['fence','stop','finish'] if broken is None else ['fence','stop'] if broken=='stop' else ['fence'])

  def test_finished_session_drops_local_maps_on_explicit_close(self):
    pci = object.__new__(APLRemotePCIDevice)
    pci.lock_fd = os.open(os.devnull,os.O_RDONLY)
    calls = []
    ring, data = mmap.mmap(-1,16384), mmap.mmap(-1,16384)
    pci.session = SimpleNamespace(flags=2, rpc=lambda cmd: calls.append(cmd), abort=lambda: None, ring=ring)
    pci._dma, pci._pool, pci._bars, pci._pooled_size = {1:(data,[],1,())}, {}, {}, 0
    pci.finish_after_gpu_idle()
    pci.finish_after_gpu_idle()
    self.assertEqual(calls,[16])
    self.assertFalse(data.closed)
    pci.close()
    pci.close()
    self.assertTrue(data.closed and ring.closed)

  def test_benchmark_dma_direction_gate(self):
    session = object.__new__(Session)
    for caps in (0,1,5,7):
      session.flags = caps
      with self.assertRaises(RuntimeError): session.require_hardware_rw_dma()
    session.flags = 3
    session.require_hardware_rw_dma()

  def test_tlb_ack_uses_resolved_direct_instance_only(self):
    from tinygrad.runtime.support.am.ip import AM_GMC
    pci = object.__new__(APLRemotePCIDevice)
    pci.session = SimpleNamespace(ring=True)
    pci.poll_register = Mock(side_effect=[0,0x12])  # first batch missed, second matched VMID 1
    mmio = MagicMock(residx=5,fmt='I',off=64)
    mmio.__len__.return_value = 128
    ack = SimpleNamespace(addr=[8,40],read=Mock(return_value=0x12))
    dev = SimpleNamespace(pci_dev=pci,reg=Mock(return_value=ack),mmio=mmio,is_vf=False,vf_rlc_gated=[])
    gmc = AM_GMC(dev)
    gmc._wait_tlb_ack('GC',1,1)
    self.assertEqual(pci.poll_register.call_count,2)
    pci.poll_register.assert_called_with(5,64+40*4,2,2,limit=8,return_last=True)
    ack.read.assert_not_called()
    for fallback in ('vf','indirect','gated','v1'):
      dev.is_vf = fallback=='vf'
      mmio.__len__.return_value = 16 if fallback=='indirect' else 128
      dev.vf_rlc_gated = [(30,50)] if fallback=='gated' else []
      pci.session.ring = None if fallback=='v1' else True
      gmc._wait_tlb_ack('MM',1,1)
    self.assertEqual(pci.poll_register.call_count,2)
    self.assertEqual(ack.read.call_count,4)
    ack.read.assert_called_with(inst=1)

  def test_poll_budget_is_distinct_from_transport_timeout(self):
    from tinygrad.runtime.support.tinygpu_transport import RingCommandError
    pci = object.__new__(APLRemotePCIDevice)
    pci._bars = {5:(0,65536)}
    pci.session = SimpleNamespace(ring=True,submit=Mock(side_effect=RingCommandError(0,errno.ETIMEDOUT,0x40)))
    self.assertEqual(pci.poll_register(5,4,1,1,limit=8,return_last=True),0x40)
    pci.session.submit.side_effect = TimeoutError(errno.ETIMEDOUT, "dead transport")
    with self.assertRaises(TimeoutError): pci.poll_register(5,4,1,1,limit=8,return_last=True)

  def test_ring_window_and_scalars(self):
    server = ROOT/'build/tinygpu-server'
    if not server.exists(): server = ROOT/'build/transport-check/tinygpu-server-sim'
    with tempfile.TemporaryDirectory(dir=ROOT/'build') as tmp:
      path = str(Path(tmp)/'sim.sock')
      proc = subprocess.Popen([server,'--simulate',path], stderr=subprocess.DEVNULL)
      try:
        for _ in range(250):
          if os.path.exists(path) or proc.poll() is not None: break
          time.sleep(.01)
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
          sock.connect(path)
          session = Session(sock)
          try:
            self.assertTrue(session.flags & 4)
            session.rpc(1,bar=0)
            session.write(0,0,b'ABCD')
            self.assertEqual(session.read(0,0,4),b'ABCD')
            payload = bytes(range(256))*256
            session.write(0,12,payload)
            self.assertEqual(session.read(0,12,len(payload)),payload)
            with session.shared_window() as window:
              window[:8] = b'12345678'
              session.submit([Op(4,0,104,width=8),Op(5,0,104,width=8,window_offset=8)])
              self.assertEqual(window[8:16],b'12345678')
            ops = [Op(2,0,8,i,width=4) for i in range(255)] + [Op(3,0,8,254,0xffffffff,width=4,limit=4)]
            self.assertEqual(session.submit(ops)[-1],254)
            with self.assertRaises(OSError) as error: session.submit([Op(3,0,8,255,0xffffffff,width=4,limit=4)])
            self.assertEqual(error.exception.errno, errno.ETIMEDOUT)
          finally: session.ring.close()
      finally:
        proc.terminate()
        proc.wait(timeout=3)

if __name__ == '__main__': unittest.main()
