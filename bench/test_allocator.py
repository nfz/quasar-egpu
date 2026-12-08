"""Arena, fence, and staging regression tests with anonymous RAM and synthetic DART tables."""
import ctypes as C
import mmap
import os
from pathlib import Path
import socket
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tinygpu_overlay import activate
activate()
from tinygrad.runtime.ops_amd import AMDAllocator
from tinygrad.runtime.support.hcq import HCQBuffer, MMIOInterface
from tinygrad.runtime.support.memory import AddrSpace,VirtMapping
from tinygrad.runtime.support.system import PCIAllocationMeta, APLRemotePCIDevice
from tinygrad.runtime.support.tinygpu_arena import HostArena
from tinygrad.runtime.support.tinygpu_transport import Session

class FakeIface:
  def __init__(self):
    self.dev = SimpleNamespace()
    self.maps = []
  def alloc(self,size,host,arena):
    mm = mmap.mmap(-1,size)
    self.maps.append(mm)
    addr = C.addressof(C.c_ubyte.from_buffer(mm))
    va = 0x200000000000+len(self.maps)*(1<<32)
    half = size//2
    mapping = VirtMapping(va,size,[(0x40000,half),(0x20000000,size-half)],AddrSpace.SYS,True,True)
    return HCQBuffer(va,size,PCIAllocationMeta(mapping,True,0x40000),view=MMIOInterface(addr,size),owner=self.dev)
  def close(self):
    for mm in self.maps: mm.close()

class ArenaTest(unittest.TestCase):
  def test_fragmented_ranges_and_borrowed_owner(self):
    page = mmap.PAGESIZE
    iface = FakeIface()
    self.addCleanup(iface.close)
    arena = HostArena(iface,4*page,1)
    a,b = arena.allocate(page),arena.allocate(2*page)
    self.assertEqual(b.meta.mapping.paddrs,[(0x40000+page,page),(0x20000000,page)])
    self.assertEqual(arena.location(b.offset(13,8))[1],page+13)
    lib = SimpleNamespace(tg_metal_wrap=Mock(return_value=1234),tg_metal_destroy=Mock())
    self.assertEqual(arena.metal(a,lib),(1234,0))
    self.assertEqual(arena.metal(b,lib),(1234,page))
    lib.tg_metal_wrap.assert_called_once()
    a.view.mv[:] = bytes([9])*page
    arena.release(a)
    c = arena.allocate(page,zero=True)
    self.assertEqual(c.va_addr,a.va_addr)
    self.assertFalse(any(c.view.mv))
    with self.assertRaises(ValueError): arena.release(a)
    with self.assertRaises(ValueError): arena.release(b.offset(4))
    self.assertIsNone(arena.allocate(2*page))
    arena.release(b)
    arena.release(c)
    self.assertEqual(arena.shards[0].holes,[(0,4*page)])
    d = arena.allocate(4*page)
    self.assertEqual(d.size,4*page)
    self.assertEqual(len(iface.maps),1)
    arena.release(d)
    arena.finish()
    lib.tg_metal_destroy.assert_called_once_with(1234)

  def test_timeline_read_and_write(self):
    iface = FakeIface()
    self.addCleanup(iface.close)
    buf = iface.alloc(mmap.PAGESIZE,True,False)
    alloc = object.__new__(AMDAllocator)
    dev = iface.dev
    alloc.dev,alloc.small_limit = dev,65536
    dev.timeline_signal,dev.timeline_value,dev.error_state = object(),3,None
    alloc.synced_signal,alloc.synced_value = dev.timeline_signal,1
    def complete():
      alloc.synced_signal,alloc.synced_value = dev.timeline_signal,dev.timeline_value-1
      buf.view.mv[5:9] = b'DONE'
    dev.synchronize = Mock(side_effect=complete)
    dst = memoryview(bytearray(4))
    alloc._copyout(dst,buf.offset(5,4))
    self.assertEqual(dst,b'DONE')
    alloc._copyin(buf.offset(5,4),memoryview(b'NEXT'))
    self.assertEqual(buf.view.mv[5:9],b'NEXT')
    self.assertEqual(dev.synchronize.call_count,1)
    dev.timeline_signal = object()  # same value after a timeline wrap is a different fence
    alloc._copyout(dst,buf.offset(5,4))
    self.assertEqual(dst,b'DONE')
    self.assertEqual(dev.synchronize.call_count,2)
    dev.error_state = RuntimeError("GPU lost")
    with self.assertRaisesRegex(RuntimeError,"GPU lost"): alloc._copyout(dst,buf)

  def test_combined_copy_buffers(self):
    iface = FakeIface()
    self.addCleanup(iface.close)
    iface.pci_dev = object.__new__(APLRemotePCIDevice)
    iface.pci_dev.session = SimpleNamespace(require_hardware_rw_dma=lambda: None)
    dev = iface.dev
    dev.iface,dev.has_sdma_queue,dev.is_usb = iface,True,lambda:False
    alloc = AMDAllocator(dev)
    self.assertEqual(len(iface.maps),1)
    self.assertEqual(len(alloc.b),32)
    for i,b in enumerate(alloc.b):
      self.assertIs(b.base,alloc.copy_backing)
      self.assertEqual(b.va_addr,alloc.copy_backing.va_addr+i*(2<<20))
      self.assertEqual(b.size,2<<20)
      self.assertEqual(b.cpu_view().addr,alloc.copy_backing.cpu_view().addr+i*b.size)
    self.assertEqual(len(alloc.b_timeline),32)

  def test_sdma_indirect_wrap_and_completion(self):
    import array
    from tinygrad.runtime.ops_amd import AMDCopyQueue
    from tinygrad.runtime.autogen.am import sdma_6_0_0 as sdma
    from tinygrad.uop.ops import UOp
    from tinygrad import dtypes
    iface = FakeIface()
    self.addCleanup(iface.close)
    iface.pci_dev = object.__new__(APLRemotePCIDevice)
    dev = iface.dev
    dev.iface,dev.sdma, dev.target, dev.is_am = iface,sdma,(12,0,1),lambda:True
    dev.allocator = SimpleNamespace(alloc=lambda sz,spec: iface.alloc(mmap.PAGESIZE,True,False),free=Mock())
    q = AMDCopyQueue(dev)
    x = UOp.variable('sdma_input',0,(1<<64)-1,dtypes.uint64)
    q.copy(HCQBuffer(0x12340000,32),HCQBuffer(x,32),32)
    done = SimpleNamespace(value_addr=0x10008000,value=0)
    last = []
    def wait_done(expected):
      if last: self.assertEqual(list(q._q[:]),last, "IB changed before its previous execution completed")
      done.value=expected
    done.wait = wait_done
    dev.new_signal = lambda value:done
    q.bind(dev)
    self.assertIs(q.binded_device,dev)
    raw = array.array('I',[0])*64
    addr = raw.buffer_info()[0]
    descriptor = SimpleNamespace(ring=MMIOInterface(addr,256,fmt='I'),read_ptr=[0])
    descriptor.signal_doorbell=lambda dev: last.__setitem__(slice(None),q._q[:])
    dev.sdma_queue = lambda index:descriptor
    for start in range(64):
      raw[:] = array.array('I',[0xdeaddead])*64
      descriptor.put_value, descriptor.read_ptr[0] = start*4,start*4
      q.submit(dev,{x.expr:0x100000000+start*64})
      count = descriptor.put_value//4-start
      written = [raw[(start+j)%64] for j in range(count)]
      ib = written.index(sdma.SDMA_OP_INDIRECT)
      self.assertEqual((start+ib+6)%8,0)
      self.assertLessEqual((start+ib)%64+6,64)
      self.assertEqual(written[ib+1:ib+6],q.indirect_cmd[1:])
      self.assertEqual(written[-1],start+1)
      self.assertEqual(q._q[3],start*64)
      self.assertEqual(q._q[4],1)
    q.close()
    dev.allocator.free.assert_called_once()
    with self.assertRaises(RuntimeError): q.submit(dev)

  def test_bar_window_bounds_and_rollback(self):
    from tinygrad.runtime.support.system import PCIIfaceBase
    aperture = 256<<20
    pci = object.__new__(APLRemotePCIDevice)
    pci._bars = {0:(0,aperture)}
    self.assertEqual(pci.map_bar(0,aperture, size=0).nbytes,0)
    for off,size in ((-1,4),(0,-1),(aperture+1,0),(aperture-4,8)):
      with self.assertRaises(ValueError): pci.map_bar(0,off,size=size)
    bad = VirtMapping(0x200000000000,4096,[(aperture,4096)],AddrSpace.PHYS)
    vm = SimpleNamespace(valloc=Mock(return_value=bad),vfree=Mock())
    iface = SimpleNamespace(vram_bar=0,dev_impl=SimpleNamespace(mm=vm),dev=object(),pci_dev=pci,is_bar_small=lambda:True)
    with self.assertRaises(MemoryError): PCIIfaceBase.alloc(iface,aperture*2,cpu_access=True,force_devmem=True)
    vm.valloc.assert_not_called()
    with self.assertRaises(ValueError): PCIIfaceBase.alloc(iface,4096,cpu_access=True,force_devmem=True)
    vm.vfree.assert_called_once_with(bad)

  def test_directional_measurement_checks_every_sample(self):
    from dma_bw_hw import _measure
    iface = FakeIface()
    self.addCleanup(iface.close)
    backing = iface.alloc
    def allocate(size,*,host=False,force_devmem=False):
      buf = backing(size,True,False)
      if force_devmem:
        mapping = VirtMapping(buf.va_addr,size,[(0,size)],AddrSpace.PHYS)
        buf.meta = PCIAllocationMeta(mapping,True)
      return buf
    iface.alloc, iface.free = allocate,Mock()
    dev = iface.dev
    dev.iface,dev.timeline_value,dev.timeline_signal = iface,1,object()
    pending = []
    def next_tick():
      dev.timeline_value += 1
      return dev.timeline_value-1
    dev.next_timeline = next_tick
    corrupt = False
    def sync():
      while pending:
        dest,src,n = pending.pop(0)
        C.memmove(dest.view.addr,src.view.addr,n)
        if corrupt and dest.meta.mapping.aspace is AddrSpace.SYS: dest.view.mv[n//2] ^= 1
    class Queue:
      def wait(self,signal,val): return self
      def copy(self,d,s,n): self.job = (d,s,n); return self
      def signal(self,signal,val): return self
      def submit(self,device): pending.append(self.job)
    dev.hw_copy_queue_t,dev.synchronize = Queue,sync
    result = _measure(dev,mmap.PAGESIZE,1,3)
    for direction in ('H2D','D2H'):
      self.assertEqual(len(result[direction]['samples_us']),3)
      self.assertEqual(result[direction]['verified_bytes'],4*mmap.PAGESIZE)
    corrupt = True
    with self.assertRaisesRegex(AssertionError,"verification failed"): _measure(dev,mmap.PAGESIZE,0,1)

  def test_checked_v1_direction(self):
    if sys.platform != 'darwin' or mmap.PAGESIZE != 16384: self.skipTest("Darwin 16KiB v1 reference")
    for pci_id,success in ((0x75511002,True),(0xffffffff,False),(0x75501002,False)):
      l,r = socket.socketpair()
      with l,r,patch.dict(os.environ,TINYGPU_PCI_LINK="Link up"):
        session = object.__new__(Session)
        session.flags,session.sock = 0,l
        session.rpc = Mock(return_value=(pci_id,0,None,None))
        if success: session.require_hardware_rw_dma(); session.require_hardware_rw_dma()
        else:
          with self.assertRaises(RuntimeError): session.require_hardware_rw_dma()
        session.rpc.assert_called_once_with(3,0,4)

if __name__ == "__main__": unittest.main()
