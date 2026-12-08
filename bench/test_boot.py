"""No-device tests for read-only boot cache, register binding and ordered writes."""
from pathlib import Path
import struct, sys, tempfile, unittest
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tinygpu_overlay
tinygpu_overlay.activate()
from tinygrad.runtime.support.am.tinygpu_boot import BootCache
from tinygrad.runtime.support.am.amdev import AMDev
from tinygrad.runtime.support.am.ip import AM_SMU

class BootTests(unittest.TestCase):
  def test_discovery(self):
    data = bytearray(10240)
    def seal():
      struct.pack_into('<H',data,10,len(data))
      struct.pack_into('<H',data,8,sum(data[10:])&0xffff)
    seal()
    reads = []
    def read(n):
      reads.append(n)
      return bytes(data[:n])
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'build') as tmp:
      p = Path(tmp)/'boot.json'
      self.assertEqual(BootCache(['boot',1],p).discovery(read,[2,3],len(data)),data)
      reads.clear()
      self.assertEqual(BootCache(['boot',1],p).discovery(read,[2,3],len(data)),data)
      self.assertEqual(reads,[60])
      data[100] = 4
      seal()
      self.assertEqual(BootCache(['boot',1],p).discovery(read,[2,3],len(data)),data)
      self.assertEqual(reads[-2:],[60,len(data)])
      reads.clear()
      BootCache(['boot',2],p).discovery(read,[2,3],len(data))
      self.assertEqual(reads,[len(data)])

  def test_recorded_discovery_and_registers(self):
    # Optional comparison using the recorded ROM only. No GPU connection.
    import base64, ctypes, importlib.util, json, os, time
    cache = Path(__file__).resolve().parents[1]/'build/hardware-cache/boot.json'
    if not cache.exists(): self.skipTest("no recorded discovery blob")
    saved = json.loads(cache.read_text())
    blob, size = base64.b64decode(saved['discovery']), saved['signature'][1]
    ref = Path(os.getenv('TINYGRAD_REFERENCE', str(Path(__file__).resolve().parents[2] / 'tinygrad')))/'tinygrad/runtime/support/am/amdev.py'
    spec = importlib.util.spec_from_file_location('reference_am_for_boot_test',ref)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    def parse(cls):
      d = cls.__new__(cls)
      d.is_vf, d._tinygpu_optim, d._boot_cache = False, True, None
      d.vram = SimpleNamespace(nbytes=size, view=lambda off,n:blob[:n])
      d.rreg = lambda off:size>>20
      t = time.perf_counter_ns()
      d._run_discovery()
      d._build_regs()
      return d,(time.perf_counter_ns()-t)/1e6
    olddev,cold = parse(old.AMDev)
    dev,warm = parse(AMDev)
    for field in ('regs_offset','ip_ver','harvested','aids','reserved_vram_size'): self.assertEqual(getattr(olddev,field),getattr(dev,field))
    self.assertEqual(bytes(dev.gc_info),bytes(olddev.gc_info))
    regs = [(key,r) for key,r in vars(olddev).items() if isinstance(r,old.AMRegister)]
    for name,reg in regs:
      b = dev.reg(name)
      self.assertEqual((b.addr,b.segment,b.offset,b.fields),(reg.addr,reg.segment,reg.offset,reg.fields))
    print(f'Recorded discovery and {len(regs)} register definitions identical. Eager/lazy setup {cold:.2f}/{warm:.2f} ms in one interpreter.')

  def test_smu_cache(self):
    cache = SimpleNamespace(data={},save=lambda:None)
    clks = (1,2)
    levels = {1:[100,200,300,400],2:[150,250,350,450]}
    def smu(partial):
      unit = AM_SMU(SimpleNamespace(_boot_cache=cache,partial_boot=partial))
      unit.smu_mod = SimpleNamespace(PPSMC_MSG_GetSmuVersion=1,PPSMC_MSG_GetDpmFreqByIndex=2)
      calls = []
      def send(msg,param,**_):
        calls.append((msg,param))
        if msg==1: return 53
        vals, i = levels[param>>16], param&65535
        return len(vals) if i==255 else vals[i]
      unit._send_msg = send
      return unit, calls
    unit, cold = smu(False)
    self.assertEqual(unit._boot_clock_table(clks,-1),levels)
    unit, warm = smu(True)
    self.assertEqual(unit._boot_clock_table(clks,-1),levels)
    self.assertLess(len(warm),len(cold))
    levels[1][-1]=999
    unit,_ = smu(True)
    self.assertEqual(unit._boot_clock_table(clks,-1)[1][-1],999)

  def test_mec_delay_scope_and_readback(self):
    from unittest.mock import Mock, patch
    from tinygrad.runtime.autogen.am import am
    from tinygrad.runtime.support.am.ip import AM_GFX
    from tinygrad.runtime.support.system import APLRemotePCIDevice
    pci = object.__new__(APLRemotePCIDevice)
    pci.read_config = Mock(return_value=0x75511002)
    reg = Mock()
    reg.fields_mask.return_value, reg.encode.return_value, reg.read.return_value = 7, 2, 2
    dev = SimpleNamespace(_clean_partial_init=True,is_vf=False,ip_ver={am.GC_HWIP:(12,0,1)},pci_dev=pci,regCP_MEC_RS64_CNTL=reg)
    gfx = AM_GFX(dev)
    gfx.xccs = 1
    with patch('tinygrad.runtime.support.am.ip.time.sleep') as sleep, patch('tinygrad.runtime.support.am.ip.getenv', return_value=1):
      gfx._enable_mec()
      sleep.assert_called_once_with(0.00005)
      self.assertTrue(gfx.fast_mec_delay_used)
      reg.read.return_value = 0
      gfx._enable_mec()
      self.assertFalse(gfx.fast_mec_delay_used)
      sleep.assert_called_with(0.05)
      dev._clean_partial_init = False
      reg.read.reset_mock()
      gfx._enable_mec()
      reg.read.assert_not_called()
      sleep.assert_called_with(0.05)

  def test_register_binding_and_order(self):
    a = AMDev.__new__(AMDev)
    a.is_vf, a._batch_regs, a.mmio = False, True, [0]*200
    a._reg_specs = [({'hi':(2,0,{}),'lo':(1,0,{})},{0:(50,)})]
    calls = []
    a.pci_dev = SimpleNamespace(write_batch=calls.append)
    lo, hi = a.reg('lo'), a.reg('hi')
    self.assertIs(lo,a.lo)
    a.write_regs_ordered(((lo,0x42),(hi,0x99)))
    self.assertEqual(calls,[[(5,51*4,4,0x42),(5,52*4,4,0x99)]])

if __name__ == '__main__': unittest.main()
