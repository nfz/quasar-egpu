"""Exercise the production VRAM VM manager against byte-addressable RAM and checked fence events."""
from pathlib import Path
import struct, sys, time, unittest
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tinygpu_overlay
tinygpu_overlay.activate()
from tinygrad.runtime.autogen.am import am
from tinygrad.runtime.support.am.tinygpu_vm import TinyGPUMemoryManager
from tinygrad.runtime.support.am.ip import AM_GMC
from tinygrad.runtime.support.memory import AddrSpace

class View:
  def __init__(self, device, offset=0, fmt='B'): self.dev, self.offset, self.fmt = device, offset, fmt
  def view(self, offset=0, size=None, fmt='B'): return View(self.dev, self.offset+offset, fmt)
  def __getitem__(self, key):
    self.dev.events.append(('read', self.offset))
    assert self.fmt == 'Q' and isinstance(key,slice)
    return list(struct.unpack_from('<512Q', self.dev.memory, self.offset))
  def __setitem__(self, key, value):
    off = self.offset + (key.start or 0) * struct.calcsize(self.fmt)
    data = bytes(value) if self.fmt == 'B' else struct.pack(f'<{len(value)}Q',*value)
    self.dev.events.append(('write',off,len(data)))
    if self.dev.fail == 'write':
      self.dev.fail = None
      raise OSError("injected BAR error")
    self.dev.memory[off:off+len(data)] = data

class GPU:
  def __init__(self):
    self.fail, self.events = None, []
    self.memory = bytearray(8 << 20)
    self.vram, self.is_booting, self.smi_dev = View(self), True, False
    self.vram.nbytes = len(self.memory)
    self.ip_ver, self.soc = {am.GC_HWIP:(12,0,1)}, SimpleNamespace(module=SimpleNamespace(MTYPE_UC=1))
    self.gmc = AM_GMC(self)
    self.gmc.address_space_mask, self.gmc.flush_tlb = (1<<44)-1, self.flush
    self.mm = TinyGPUMemoryManager(self, len(self.memory), boot_size=1<<20, va_shifts=[12,21,30,39],
                                   va_bits=48, first_lv=am.AMDGPU_VM_PDB2, va_base=TinyGPUMemoryManager.va_allocator.base,
                                   palloc_ranges=[(4096,4096)])
    self.is_booting = False
  def flush(self, ip, vmid):
    self.events.append(('ack',ip))
    if self.fail in ('once','always'):
      if self.fail == 'once': self.fail = None
      raise TimeoutError("injected TLB timeout")
  def paddr2xgmi(self, addr): return addr
  def xgmi2paddr(self, addr): return addr

class VMTests(unittest.TestCase):
  def setUp(self): self.dev = GPU(); self.mm = self.dev.mm; self.va = self.mm.va_base + 0x30000000
  def test_batch_and_import(self):
    mm, d = self.mm, self.dev
    d.events.clear()
    mm.map_range(self.va, 48*4096, [(0x200000,48*4096)], AddrSpace.SYS)
    self.assertEqual(d.events[-2:], [('ack','GC'),('ack','MM')])
    self.assertIn(384, [e[2] for e in d.events if e[0]=='write'])
    self.assertFalse(any(e[0]=='read' for e in d.events))
    table = mm.page_tables(self.va,4096)[-1]
    del mm._tables[table.paddr]
    del mm._owned[table.paddr] # Inherited table, no allocator ownership in the observer.
    d.events.clear()
    table = mm._table(d,table.paddr,table.lv)
    for _ in range(100): self.assertTrue(table.valid(0) and table.is_page(0) and table.entry(0))
    self.assertEqual(d.events, [('read',table.paddr)])
    mm.unmap_range(self.va, 48*4096)
    self.assertIs(mm._tables[table.paddr],table) # The inherited physical page was never recycled.

  def test_rollback(self):
    d, mm = self.dev, self.mm
    d.fail = 'write'
    with self.assertRaises(OSError): mm.map_range(self.va,4096,[(4096,4096)],AddrSpace.SYS)
    self.assertEqual(len(mm._tables),1)
    self.assertFalse(mm.root_page_table.valid(0))
    mm.map_range(self.va,4096,[(4096,4096)],AddrSpace.SYS)
    d.fail = 'write'
    with self.assertRaises(OSError): mm.unmap_range(self.va,4096)
    self.assertTrue(mm.page_tables(self.va,4096)[-1].valid(0))
    mm.unmap_range(self.va,4096)
    d.fail = 'always'
    d.events.clear()
    with self.assertRaisesRegex(TimeoutError,'acknowledge'): mm.map_range(self.va,4096,[(4096,4096)],AddrSpace.SYS)
    self.assertEqual([e for e in d.events if e[0]=='ack'], [('ack','GC')])
    with self.assertRaisesRegex(RuntimeError,'cannot be reused'): mm.valloc(4096)

  def test_mmhub_timeout_releases_only_acquired_semaphore(self):
    from unittest.mock import Mock, patch
    d = Mock()
    d.is_vf, d.gmc.mm_insts, d.ip_ver = False, [0], {am.GC_HWIP:(12,0,1)}
    d.regMMVM_INVALIDATE_ENG17_SEM.read.return_value = 1
    g = AM_GMC(d)
    g.flush_hdp, g.hub_initted = Mock(), {'MM':True}
    g._wait_tlb_ack = Mock(side_effect=TimeoutError('unacknowledged'))
    with self.assertRaisesRegex(TimeoutError,'unacknowledged'): g.flush_tlb('MM',0)
    d.regMMVM_INVALIDATE_ENG17_SEM.write.assert_called_once_with(0,inst=0)
    d.regMMVM_INVALIDATE_ENG17_SEM.write.reset_mock()
    with patch('tinygrad.runtime.support.am.ip.wait_cond',side_effect=TimeoutError('busy')):
      with self.assertRaisesRegex(TimeoutError,'busy'): g.flush_tlb('MM',0)
    d.regMMVM_INVALIDATE_ENG17_SEM.write.assert_not_called()

  def test_aperture_and_huge_alignment(self):
    from tinygrad.runtime.support.am.tinygpu_vm import alloc_visible
    from tinygrad.runtime.support.memory import TLSFAllocator
    allocator = TLSFAllocator(8<<20,base=1<<20)
    p = alloc_visible(allocator,2<<20,2<<20,4<<20)
    self.assertEqual(p,2<<20)
    with self.assertRaises(MemoryError): alloc_visible(allocator,2<<20,2<<20,4<<20)
    allocator.free(p)
    self.assertEqual(alloc_visible(allocator,2<<20,2<<20,4<<20),p)
    self.mm.map_range(self.va,2<<20,[(0x201000,2<<20)],AddrSpace.SYS)
    self.assertEqual(self.mm.page_tables(self.va,4096)[-1].lv,am.AMDGPU_VM_PTB)

  def test_hot_pool(self):
    mm, d = self.mm, self.dev
    item = mm.valloc(4096)
    mm.vfree(item)
    with self.assertRaises(ValueError): mm.vfree(item)
    current = mm.valloc(4096)
    with self.assertRaises(ValueError): mm.vfree(item)
    mm.vfree(current)
    d.events.clear()
    start = time.perf_counter_ns()
    for _ in range(10000): mm.vfree(mm.valloc(4096))
    print(f'RAM-backed warm valloc+vfree {(time.perf_counter_ns()-start)/1e7:.3f} us')
    self.assertFalse(d.events)
    item = mm.valloc(4096, zero=True)
    self.assertTrue(any(e[0]=='write' for e in d.events))
    mm.vfree(item)
    d.events.clear()
    mm.drain_vram_pool()
    self.assertEqual(d.events[-2:], [('ack','GC'),('ack','MM')])

if __name__ == '__main__': unittest.main()
