"""Exercise the actual PM4 and IH implementations using ordinary host memory, no GPU connection."""
import ctypes
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tinygpu_overlay
tinygpu_overlay.activate()
from tinygrad.runtime.ops_amd import AMDComputeQueue, AMDQueueDesc, PCIIface
from tinygrad.runtime.support.am.ip import AM_IH
from tinygrad.runtime.support.memory import MMIOInterface
from tinygrad.runtime.support.system import APLRemotePCIDevice
from tinygrad.runtime.support.tinygpu_transport import CAP_DMA


def queue():
  memory = (ctypes.c_uint32 * 16)()
  ring = MMIOInterface(ctypes.addressof(memory), ctypes.sizeof(memory), 'I')
  hw = AMDQueueDesc(ring, [12], [0], [0], put_value=12)
  hw.signal_doorbell = Mock()
  dev = NS(target=(12,0,1), is_aql=False, xccs=1, compute_queue=hw, error_state=None)
  iface = NS(dev=dev, pci_dev=object.__new__(APLRemotePCIDevice))
  pkt = object.__new__(AMDComputeQueue)
  pkt.dev, pkt.binded_device, pkt.syms, pkt._q = dev, None, [], [0xc0001000, 0x55aa]
  assert PCIIface.submit_pm4_batch(iface, [pkt]*4) == 8
  hw.signal_doorbell.assert_called_once_with(dev)
  assert hw.put_value == 20 and ring[12:] + ring[:4] == pkt._q*4
  assert PCIIface.submit_pm4_batch(iface, []) == 0
  try: PCIIface.submit_pm4_batch(iface, [pkt]*8)
  except ValueError: pass
  else: raise AssertionError("oversize")
  pkt.syms = [1]
  try: PCIIface.submit_pm4_batch(iface, [pkt])
  except ValueError: pass
  else: raise AssertionError("unresolved PM4")
  pkt.syms = []
  with patch('tinygrad.runtime.ops_amd.time.monotonic', side_effect=[0, 3]):
    try: PCIIface.submit_pm4_batch(iface, [pkt]*5)
    except TimeoutError: pass
    else: raise AssertionError("occupied ring")
  assert hw.put_value == 20 and hw.signal_doorbell.call_count == 1
  hw.read_ptr[0] = 20
  assert PCIIface.submit_pm4_batch(iface, [pkt]*5) == 10
  assert hw.put_value == 30 and hw.signal_doorbell.call_count == 2

  from tinygrad.runtime.support.tinygpu_transport import REQ
  hw.flush_bar_offset, hw.doorbell = 0x700, NS(off=256)
  pci = NS(session=NS(ring=None, sock=Mock(), lock=threading.Lock()), dev_id=0, _bar_span=Mock())
  for value in [123, 124]:
    hw._notify_tinygpu(pci, value)
    payload = pci.session.sock.sendall.call_args.args[0]
    assert payload == REQ.pack(7,0,5,0x700,4,0) + bytes(4) + REQ.pack(7,0,2,256,8,0) + value.to_bytes(8,'little')
  assert pci._bar_span.call_count == 2  # once per aperture


class Reg:
  def __init__(self, raw=0, **fields): self.raw, self.fields, self.reads, self.writes = raw, fields, 0, []
  def read(self): self.reads += 1; return self.raw
  def write(self, v): self.raw = v; self.writes.append(v)
  def update(self, **kw): self.fields.update(kw)
  def decode(self, raw): return self.fields
  def read_bitfields(self): return self.decode(self.read())


def irq():
  a = NS(regIH_RB_WPTR=Reg(32), regIH_RB_RPTR=Reg(), regIH_RB_CNTL=Reg(rb_enable=1, mc_space=4, mc_vmid=0, wptr_writeback_enable=0),
         regIH_STATUS=Reg(mc_wr_idle=1, mc_wr_clean_pending=0), regIH_RB_WPTR_ADDR_LO=Reg(0x1000), regIH_RB_WPTR_ADDR_HI=Reg(8),
         is_err_state=False, devfmt='ram', gmc=NS(vm_base=0x8000, vm_end=0xffff))
  ih = AM_IH(a)
  ih.local_ih, ih.host_wptr, ih.saved_wb = True, None, None
  ih.poll_lock = threading.RLock()
  ih.ring_size, ih.ring_view = 128, list(range(32))
  ih.rptr_bytes, ih.next_health_ns, ih.checked_epoch, ih.health_ns = None, 0, None, 1000000
  ih._handle_iv, ih._check_ras = Mock(), Mock()
  with patch('tinygrad.runtime.support.am.ip.time.monotonic_ns', return_value=1):
    ih.drain(epoch=12)
    ih._handle_iv.assert_called_once_with(list(range(8)), 32, 32)
    assert a.regIH_RB_RPTR.writes == [32]
    ih.drain(epoch=12)
    assert a.regIH_RB_WPTR.reads == 1
    ih.drain(epoch=13)
    assert a.regIH_RB_WPTR.reads == 2
    ih.host_wptr, a.regIH_RB_WPTR.raw = [32], 64
    ih.drain(epoch=14)
    assert a.regIH_RB_WPTR.reads == 2
    ih.interrupt_handler()  # forced even if shadow trails the authoritative WPTR
    assert a.regIH_RB_RPTR.writes[-1] == 64 and ih._check_ras.call_count == 2
    ih.host_wptr[0] = 32
    ih.drain(epoch=15)  # stale hint must not make us reconsume a ring
    assert ih._handle_iv.call_count == 2
    a.regIH_RB_WPTR.raw = 32
    ih.interrupt_handler()
    assert ih._handle_iv.call_count == 5 and a.regIH_RB_RPTR.writes[-1] == 32
    a.regIH_RB_WPTR.raw = 64 | 1
    ih.interrupt_handler()
    assert a.is_err_state and ih._handle_iv.call_count == 8
  a.regIH_RB_WPTR.raw = 0xffffffff
  try: ih.interrupt_handler()
  except RuntimeError: pass
  else: raise AssertionError("dead link")
  raw = (ctypes.c_uint32*4)()
  buf = NS(va_addr=0x8000, cpu_view=lambda:MMIOInterface(ctypes.addressof(raw), 16))
  iface = NS(alloc=Mock(return_value=buf), free=Mock(), pci_dev=NS(session=NS(flags=0)))
  with patch('tinygrad.helpers.getenv', return_value=1):
    assert not ih.enable_host_wptr(iface) and not iface.alloc.called
    iface.pci_dev.session.flags = CAP_DMA
    assert ih.enable_host_wptr(iface) and ih.host_wptr[0] == 0xffffffff
    assert a.regIH_RB_WPTR_ADDR_LO.raw == 0x8000 and a.regIH_RB_CNTL.fields['wptr_writeback_enable']
    ih.restore_host_ring()
    assert (a.regIH_RB_WPTR_ADDR_LO.raw, a.regIH_RB_WPTR_ADDR_HI.raw) == (0x1000,8)
    assert not a.regIH_RB_CNTL.fields['wptr_writeback_enable'] and ih.host_wptr is None
    ih.restore_host_ring()
    iface.free.assert_called_once_with(buf)


if __name__ == '__main__':
  queue()
  irq()
  print("PASS PM4 wrap, full, publication, type checks; IH empty, wrap, overflow, stale hints, forced faults, v1 gate, v2 restore")
