"""Offline fault-injection, Small-BAR isolation, and SMU v14 telemetry tests (no GPU required)."""
from pathlib import Path
import ctypes, struct, sys, unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tinygpu_overlay
tinygpu_overlay.activate()

from tinygrad.runtime.autogen import pci
from tinygrad.runtime.autogen.am import am, smu_14_0_2
from tinygrad.runtime.support.am.amdev import AMDev
from tinygrad.runtime.support.am.ip import AM_GMC, AM_GFX, AM_SDMA, AM_SMU
from tinygrad.runtime.support.am.tinygpu_vm import TinyGPUMemoryManager
from tinygrad.runtime.support.system import APLRemotePCIDevice
from tinygrad.runtime.ops_amd import PCIIface


class ApertureView:
  """Byte-addressable 256 MiB BAR0 aperture backed by sparse 4 KiB pages (supports 32 GiB VM tests in <50 ms)."""
  def __init__(self, aperture: int, dev, offset: int = 0, fmt: str = "B"):
    self.aperture, self.dev, self.offset, self.fmt = aperture, dev, offset, fmt
    self.nbytes = aperture - offset

  def view(self, offset: int = 0, size: int | None = None, fmt: str = "B"):
    return ApertureView(self.aperture, self.dev, self.offset + offset, fmt)

  def _page(self, paddr: int) -> bytearray:
    assert 0 <= paddr < self.aperture, f"CPU BAR0 access outside {self.aperture:#x} aperture: {paddr:#x}"
    pg = paddr & ~0xFFF
    buf = self.dev.pages.get(pg)
    if buf is None:
      buf = bytearray(4096)
      self.dev.pages[pg] = buf
    return buf

  def __getitem__(self, key):
    assert self.fmt == "Q" and isinstance(key, slice)
    pg = self._page(self.offset)
    return list(struct.unpack_from("<512Q", pg, 0))

  def __setitem__(self, key, value):
    if isinstance(key, slice) and self.fmt == "B":
      start = self.offset + (key.start or 0)
      data = memoryview(value)
      assert start + len(data) <= self.aperture, f"Zero-fill outside BAR0: {start:#x}+{len(data):#x}"
      # Only materialize non-zero 4 KiB pages so 64 MiB zero-fills stay instantaneous in RAM tests.
      pos = 0
      while pos < len(data):
        cur = start + pos
        pg_off = cur & 0xFFF
        take = min(4096 - pg_off, len(data) - pos)
        chunk = data[pos : pos + take]
        pg_base = cur & ~0xFFF
        if any(chunk):
          pg = self._page(pg_base)
          pg[pg_off : pg_off + take] = chunk
        elif pg_base in self.dev.pages:
          self.dev.pages[pg_base][pg_off : pg_off + take] = b"\x00" * take
        pos += take
      return
    off = self.offset + (key.start or 0) * struct.calcsize(self.fmt)
    raw = struct.pack(f"<{len(value)}Q", *value)
    pg = self._page(off & ~0xFFF)
    pg_off = off & 0xFFF
    pg[pg_off : pg_off + len(raw)] = raw


class RecoveryAndSmuTests(unittest.TestCase):
  def test_dirty_crash_soft_recovery_never_calls_mode1_reset(self):
    events = []
    remote_pci = object.__new__(APLRemotePCIDevice)
    remote_pci.pcibus = "0000:01:00.0"
    remote_pci.session = SimpleNamespace(ring=None, flags=4)
    cfg = {pci.PCI_COMMAND: 0x0002}
    remote_pci.read_config = lambda reg, sz: cfg.get(reg, 0)
    def write_cfg(reg, val, sz):
      cfg[reg] = val
      events.append(("pci_cmd", val))
    remote_pci.write_config_flush = write_cfg
    class FakeBar(list):
      nbytes = 256 << 20
      def view(self, *a, **k): return [0] * 16
    remote_pci.map_bar = lambda bar, fmt="B": FakeBar([0] * 65536)

    regs = {
      "regSCRATCH_REG7": AMDev.Version,
      "regSCRATCH_REG6": 1,  # crashed previous session!
      "regGCVM_L2_PROTECTION_FAULT_STATUS_LO32": 0xDEAD,
      "regMMVM_L2_PROTECTION_FAULT_STATUS_LO32": 0,
    }
    def make_reg(name):
      r = Mock(name=name)
      r.read.side_effect = lambda **_: regs.get(name, 0)
      def _wr(val=0, **kw):
        regs[name] = val
        events.append(("wreg", name, val))
      r.write.side_effect = _wr
      return r
    reg_map = {k: make_reg(k) for k in list(regs) + ["regRCC_IOV_FUNC_IDENTIFIER"]}

    def fake_init_sw(adev, smi_dev=False):
      adev.smi_dev, adev.is_err_state = smi_dev, False
      adev.soc = SimpleNamespace(
        init_hw=lambda: events.append(("init_hw", "soc")),
        set_clockgating_state=lambda: events.append(("cg", "soc")),
      )
      adev.gmc = SimpleNamespace(
        pf_status_reg=lambda ip: f"reg{ip}VM_L2_PROTECTION_FAULT_STATUS_LO32",
        clear_faults_and_semaphores=lambda: events.append(("gmc_clear_faults",)),
        init_hw=lambda: events.append(("init_hw", "gmc")),
      )
      adev.ih = SimpleNamespace(init_hw=lambda: events.append(("init_hw", "ih")))
      adev.psp = SimpleNamespace(
        is_sos_alive=lambda: True,
        init_hw=lambda: events.append(("BUG_PSP_INIT_HW",)),
      )
      adev.smu = SimpleNamespace(
        is_smu_alive=lambda: True,
        mode1_reset=lambda: events.append(("BUG_MODE1_RESET",)),
        init_hw=lambda: events.append(("BUG_SMU_INIT_HW",)),
        set_clocks=lambda level: events.append(("smu_set_clocks", level)),
        set_power_limit=lambda w: events.append(("smu_ppt", w)),
      )
      adev.gfx = SimpleNamespace(
        quiesce_for_recovery=lambda: events.append(("gfx_quiesce",)),
        init_hw=lambda: events.append(("init_hw", "gfx", adev._clean_partial_init)),
        set_clockgating_state=lambda: events.append(("cg", "gfx")),
      )
      adev.sdma = SimpleNamespace(
        quiesce_and_reset=lambda: events.append(("sdma_quiesce",)),
        init_hw=lambda: events.append(("init_hw", "sdma", adev._clean_partial_init)),
      )

    with (
      patch.object(AMDev, "_disable_aspm", lambda self: None),
      patch.object(AMDev, "_run_discovery", lambda self: setattr(self, "ip_ver", {am.GC_HWIP: (12, 0, 1)})),
      patch.object(AMDev, "_build_regs", lambda self: None),
      patch.object(AMDev, "init_sw", fake_init_sw),
      patch.object(AMDev, "reg", lambda self, name: reg_map[name]),
    ):
      adev = object.__new__(AMDev)
      adev.mmio = [0] * 4096
      AMDev.__init__(adev, remote_pci)

    self.assertTrue(adev.partial_boot)
    self.assertTrue(adev._dirty_recovered)
    self.assertNotIn(("BUG_MODE1_RESET",), events)
    self.assertNotIn(("BUG_PSP_INIT_HW",), events)
    self.assertNotIn(("BUG_SMU_INIT_HW",), events)
    self.assertTrue(cfg[pci.PCI_COMMAND] & pci.PCI_COMMAND_MASTER)

    # Verify exact recovery ordering: quiesce SDMA & GFX BEFORE touching GMC/IH, and use full 50ms MEC settle (False)
    expected_subseq = [
      ("sdma_quiesce",),
      ("gfx_quiesce",),
      ("gmc_clear_faults",),
      ("init_hw", "soc"),
      ("init_hw", "gmc"),
      ("init_hw", "ih"),
      ("init_hw", "gfx", False),
      ("init_hw", "sdma", False),
      ("smu_set_clocks", -1),
    ]
    filtered = [e for e in events if e in expected_subseq]
    self.assertEqual(filtered, expected_subseq)

  def test_sdma_gfx_gmc_quiesce_helpers_handle_wedged_state(self):
    regs = {}
    def get_reg(name):
      if name not in regs:
        m = Mock(name=name)
        # Simulate wedged HQD: CP_HQD_ACTIVE stays 1 forever
        m.read.return_value = 1 if name == "regCP_HQD_ACTIVE" else 0
        regs[name] = m
      return regs[name]

    adev = SimpleNamespace(
      devfmt="0000:01:00.0",
      is_vf=False,
      is_err_state=False,
      ip_ver={am.GC_HWIP: (12, 0, 1), am.SDMA0_HWIP: (7, 0, 1)},
      reg=get_reg,
      regGRBM_GFX_CNTL=get_reg("regGRBM_GFX_CNTL"),
      regCP_HQD_ACTIVE=get_reg("regCP_HQD_ACTIVE"),
      regCP_HQD_DEQUEUE_REQUEST=get_reg("regCP_HQD_DEQUEUE_REQUEST"),
      regSPI_COMPUTE_QUEUE_RESET=get_reg("regSPI_COMPUTE_QUEUE_RESET"),
      regCP_MEC_RS64_CNTL=get_reg("regCP_MEC_RS64_CNTL"),
      regGRBM_SOFT_RESET=get_reg("regGRBM_SOFT_RESET"),
      regMMVM_INVALIDATE_ENG17_SEM=get_reg("regMMVM_INVALIDATE_ENG17_SEM"),
    )
    sdma = AM_SDMA(adev)
    sdma.init_sw()  # sdma_reginst is [] in a fresh recovery process!
    with patch("tinygrad.runtime.support.am.ip.time.sleep"):
      sdma.quiesce_and_reset()
    regs["regSDMA0_QUEUE0_RB_CNTL"].update.assert_called_once_with(rb_enable=0, inst=0)
    regs["regSDMA0_QUEUE1_RB_CNTL"].update.assert_called_once_with(rb_enable=0, inst=0)
    regs["regGRBM_SOFT_RESET"].write.assert_any_call(soft_reset_sdma0=1)
    regs["regGRBM_SOFT_RESET"].write.assert_any_call(0x0)

    gfx = AM_GFX(adev)
    gfx.xccs = 1
    adev.gfx = gfx
    # Must NOT hang on wait_cond even though CP_HQD_ACTIVE stays 1 and adev.is_err_state starts False!
    gfx.quiesce_for_recovery()
    self.assertFalse(adev.is_err_state)
    regs["regCP_MEC_RS64_CNTL"].update.assert_called_once_with(mec_pipe0_reset=1, mec_pipe0_active=0, mec_halt=1, inst=0)

    gmc = AM_GMC(adev)
    gmc.mm_insts = [0]
    gmc.clear_faults_and_semaphores()
    regs["regMMVM_INVALIDATE_ENG17_SEM"].write.assert_called_once_with(0x0, inst=0)
    regs["regMMVM_L2_PROTECTION_FAULT_CNTL"].update.assert_called_once_with(clear_protection_fault_status_addr=1, inst=0)
    regs["regGCVM_L2_PROTECTION_FAULT_CNTL"].update.assert_called_once_with(clear_protection_fault_status_addr=1, inst=0)

  def test_device_fini_quarantines_dma_on_failed_fence(self):
    # Never unpin host DMA pages if synchronize() fails (prevents GPU DMA UAF);
    # next session's _soft_recover_dirty_session() halts SDMA/GFX before rebinding VM0.
    order = []
    iface = object.__new__(PCIIface)
    remote_pci = object.__new__(APLRemotePCIDevice)
    remote_pci.lock_fd = 7
    remote_pci.finish_after_gpu_idle = lambda: order.append("pci_finish")
    iface.pci_dev = remote_pci
    iface.dev = SimpleNamespace(synchronize=Mock(side_effect=RuntimeError("AMD: interrupt fault")))
    iface.dev_impl = SimpleNamespace(is_err_state=False, fini=lambda: order.append("dev_impl_fini"))
    iface.host_arena = SimpleNamespace(finish=lambda: order.append("arena_finish"))

    with self.assertRaisesRegex(RuntimeError, "interrupt fault"):
      iface.device_fini()
    self.assertEqual(order, [])

  def test_small_bar_256mib_visible_isolation_and_batch_unmap(self):
    vram_total = (32624 - 64) << 20  # 31.8 GiB like R9700
    bar0_size = 256 << 20            # 256 MiB Small BAR0
    flushes = []

    dev = SimpleNamespace(pages={}, is_booting=True, smi_dev=False, large_bar=False, is_err_state=False)
    dev.vram = ApertureView(bar0_size, dev)
    dev.ip_ver = {am.GC_HWIP: (12, 0, 1)}
    dev.soc = SimpleNamespace(module=SimpleNamespace(MTYPE_UC=1))
    dev.gmc = AM_GMC(dev)
    dev.gmc.address_space_mask = (1 << 44) - 1
    dev.gmc.flush_tlb = lambda ip, vmid: flushes.append((ip, vmid))
    dev.paddr2xgmi = lambda a: a
    dev.xgmi2paddr = lambda a: a

    palloc_ranges = [(1 << (i + 12), (2 << 20) if i >= 9 else 0x1000) for i in range(9 * (3 - am.AMDGPU_VM_PDB2), -1, -1)]
    mm = TinyGPUMemoryManager(
      dev,
      vram_total,
      boot_size=(32 << 20),
      va_shifts=[12, 21, 30, 39],
      va_bits=48,
      first_lv=am.AMDGPU_VM_PDB2,
      va_base=TinyGPUMemoryManager.va_allocator.base,
      reserve_ptable=True,
      palloc_ranges=palloc_ranges,
    )
    dev.mm = mm
    dev.is_booting = False

    self.assertIsNotNone(mm.visible_pa_allocator)
    self.assertEqual(mm.visible_pa_allocator.base, 96 << 20)
    self.assertEqual(mm.visible_pa_allocator.size, 160 << 20)
    self.assertEqual(mm.pa_allocator.base, bar0_size)

    # 1. Allocate 24 GiB (48 x 512 MiB slabs) of model weights (zero=False) -> ALL must go above 256 MiB BAR0!
    slabs = [mm.valloc(512 << 20, align=2 << 20, zero=False) for _ in range(48)]
    for vm in slabs:
      for paddr, _ in vm.paddrs:
        self.assertGreaterEqual(paddr, bar0_size)

    # 2. Now allocate 64 MiB contiguous (cpu_access=True) + 4 KiB zero=True -> MUST succeed inside 256 MiB BAR0!
    cpu_bar_buf = mm.valloc(64 << 20, contiguous=True, zero=False)
    zero_buf = mm.valloc(4096, zero=True)
    self.assertLess(cpu_bar_buf.paddrs[0][0] + (64 << 20), bar0_size + 1)
    self.assertEqual(cpu_bar_buf.paddrs[0][0] % (2 << 20), 0)
    self.assertLess(zero_buf.paddrs[0][0] + 4096, bar0_size + 1)

    mm.vfree(cpu_bar_buf)
    mm.vfree(zero_buf)

    # 3. Free all 48 slabs (24 GiB) inside mm.batch_edit() -> coalesces into ONLY 1 GC + 1 MM TLB flush!
    flushes.clear()
    with mm.batch_edit():
      for vm in slabs:
        mm.vfree(vm)
    self.assertEqual(flushes, [("GC", 0), ("MM", 0)])

  def test_mmhub_clockgating_and_smu14_clocks_and_telemetry(self):
    remote_pci = object.__new__(APLRemotePCIDevice)
    mm_cg = Mock()
    adev = SimpleNamespace(
      pci_dev=remote_pci,
      is_vf=False,
      partial_boot=True,
      _boot_cache=None,
      ip_ver={am.GC_HWIP: (12, 0, 1), am.MP0_HWIP: (14, 0, 3), am.MP1_HWIP: (14, 0, 3)},
      regMM_ATC_L2_MISC_CG=mm_cg,
      regRLC_SAFE_MODE=Mock(**{"read.return_value": 0}),
      regRLC_CGCG_CGLS_CTRL=Mock(),
      regCP_RB_WPTR_POLL_CNTL=Mock(),
      regCP_INT_CNTL=Mock(),
      regSDMA0_RLC_CGCG_CTRL=Mock(),
      regSDMA1_RLC_CGCG_CTRL=Mock(),
      regRLC_CGTT_MGCG_OVERRIDE=Mock(),
    )
    gfx = AM_GFX(adev)
    gfx.xccs = 1
    gfx.set_clockgating_state()
    mm_cg.write.assert_called_once_with(enable=0, mem_ls_enable=0)

    # Test SMU v14 compute profile, ATHUB_MMHUB_PG disable, Hard UCLK/FCLK lock, and binary telemetry
    ext = smu_14_0_2.SmuMetricsExternal_t()
    ext.SmuMetrics.CurrClock[smu_14_0_2.PPCLK_GFXCLK] = 2920
    ext.SmuMetrics.CurrClock[smu_14_0_2.PPCLK_UCLK] = 2518
    ext.SmuMetrics.CurrClock[smu_14_0_2.PPCLK_FCLK] = 2300
    ext.SmuMetrics.CurrClock[smu_14_0_2.PPCLK_SOCCLK] = 1350
    ext.SmuMetrics.AverageGfxclkFrequencyPreDs = 2915
    ext.SmuMetrics.AverageMemclkFrequencyPreDs = 2518
    ext.SmuMetrics.AverageFclkFrequencyPreDs = 2300
    ext.SmuMetrics.AverageGfxActivity = 96
    ext.SmuMetrics.AverageUclkActivity = 84
    ext.SmuMetrics.AverageSocketPower = 265
    ext.SmuMetrics.AverageTotalBoardPower = 298
    ext.SmuMetrics.dGPU_W_MAX = 300
    ext.SmuMetrics.AvgTemperature[smu_14_0_2.TEMP_EDGE] = 61
    ext.SmuMetrics.AvgTemperature[smu_14_0_2.TEMP_HOTSPOT] = 74
    ext.SmuMetrics.AvgTemperature[smu_14_0_2.TEMP_MEM] = 80
    ext.SmuMetrics.AvgFanRpm = 1850
    ext.SmuMetrics.AvgFanPwm = 52
    ext.SmuMetrics.PcieRate = 4
    ext.SmuMetrics.PcieWidth = 4
    ext.SmuMetrics.ThrottlingPercentage[smu_14_0_2.THROTTLER_PPT0_BIT] = 7
    raw_metrics = bytes(memoryview(ext).cast("B"))

    adev.vram = SimpleNamespace(view=lambda off, sz: raw_metrics[:sz])
    smu = AM_SMU(adev)
    smu.smu_mod = smu_14_0_2
    smu.driver_table_paddr = 0x4000
    sent = []
    dpm = {
      smu_14_0_2.PPCLK_UCLK: [97, 1250, 2518],
      smu_14_0_2.PPCLK_FCLK: [500, 1500, 2300],
      smu_14_0_2.PPCLK_SOCCLK: [400, 1350],
      smu_14_0_2.PPCLK_GFXCLK: [500, 2920],
    }
    def fake_send(msg, param=0, read_back_arg=False, **_):
      sent.append((msg, param))
      if msg == smu_14_0_2.PPSMC_MSG_GetSmuVersion:
        return 0x0E000300
      if msg == smu_14_0_2.PPSMC_MSG_GetDpmFreqByIndex:
        vals, idx = dpm[param >> 16], param & 0xFFFF
        return len(vals) if idx == 0xFF else vals[idx]
      if msg == smu_14_0_2.PPSMC_MSG_GetPptLimit:
        return 300
      return 1
    smu._send_msg = fake_send

    with patch.dict("os.environ", {
      "TINYGPU_SMU_DISABLE_MMHUB_PG": "1",
      "TINYGPU_DISALLOW_GFXOFF": "1",
      "TINYGPU_SMU_COMPUTE_PROFILE": "1",
      "TINYGPU_SMU_HARD_UCLK": "1",
    }):
      smu.set_clocks(-1)
      pg_bit = smu_14_0_2.FEATURE_ATHUB_MMHUB_PG_BIT - 32
      self.assertIn((smu_14_0_2.PPSMC_MSG_DisableSmuFeaturesHigh, 1 << pg_bit), sent)
      self.assertIn((smu_14_0_2.PPSMC_MSG_DisallowGfxOff, 0), sent)
      self.assertIn((smu_14_0_2.PPSMC_MSG_SetWorkloadMask, 1 << smu_14_0_2.WORKLOAD_PPLIB_COMPUTE_BIT), sent)
      self.assertIn((smu_14_0_2.PPSMC_MSG_SetHardMinByFreq, (smu_14_0_2.PPCLK_UCLK << 16) | 2518), sent)
      self.assertIn((smu_14_0_2.PPSMC_MSG_SetHardMinByFreq, (smu_14_0_2.PPCLK_FCLK << 16) | 2300), sent)

      sent.clear()
      smu.set_clocks(0)
      self.assertIn((smu_14_0_2.PPSMC_MSG_SetHardMinByFreq, smu_14_0_2.PPCLK_UCLK << 16), sent)
      self.assertIn((smu_14_0_2.PPSMC_MSG_SetWorkloadMask, 1 << smu_14_0_2.WORKLOAD_PPLIB_DEFAULT_BIT), sent)
      self.assertNotIn((smu_14_0_2.PPSMC_MSG_AllowGfxOff, 0), sent)

    sent.clear()
    tel = smu.read_telemetry()
    # Must query firmware TABLE_SMU_METRICS (5), NOT Linux software enum SMU_TABLE_SMU_METRICS (8)!
    self.assertIn((smu_14_0_2.PPSMC_MSG_TransferTableSmu2Dram, smu_14_0_2.TABLE_SMU_METRICS), sent)
    self.assertEqual(tel["gfxclk_mhz"], 2920)
    self.assertEqual(tel["uclk_mhz"], 2518)
    self.assertEqual(tel["fclk_mhz"], 2300)
    self.assertEqual(tel["board_power_w"], 298)
    self.assertEqual(tel["socket_power_w"], 265)
    self.assertEqual(tel["ppt_limit_w"], 300)
    self.assertEqual(tel["temp_edge_c"], 61)
    self.assertEqual(tel["temp_hotspot_c"], 74)
    self.assertEqual(tel["temp_mem_c"], 80)
    self.assertEqual(tel["fan_rpm"], 1850)
    self.assertEqual((tel["pcie_gen"], tel["pcie_width"]), (4, 4))
    self.assertEqual(tel["throttling_max_pct"], 7)

  def test_bar0_v1_bulk_write_pacing_and_smu_unknown_cmd_fast_reject(self):
    from tinygrad.runtime.support.system import RemoteCmd
    pci_dev = object.__new__(APLRemotePCIDevice)
    pci_dev._bars = {0: (0x10000000, 256 << 20), 5: (0x20000000, 512 << 10)}
    ops = []
    pci_dev.session = SimpleNamespace(
      ring=None,
      write=lambda bar, off, data: ops.append(("w", bar, off, len(data))),
      read=lambda bar, off, sz: (ops.append(("r", bar, off, sz)) or b"\x00" * sz),
    )
    # 160 KiB BAR0 write on v1 -> split into 64K + 4B read, 64K + 4B read, 32K + 4B read!
    pci_dev._bulk_write(RemoteCmd.MMIO_WRITE, 0, 0x1000, bytes(160 * 1024))
    self.assertEqual(
      ops,
      [
        ("w", 0, 0x1000, 65536),
        ("r", 0, 0x1000, 4),
        ("w", 0, 0x11000, 65536),
        ("r", 0, 0x11000, 4),
        ("w", 0, 0x21000, 32768),
        ("r", 0, 0x21000, 4),
      ],
    )
    # <= 64 KiB page-table write -> single write, zero readback overhead!
    ops.clear()
    pci_dev._bulk_write(RemoteCmd.MMIO_WRITE, 0, 0x2000, bytes(4096))
    self.assertEqual(ops, [("w", 0, 0x2000, 4096)])

    # SMU optional msg returning 0xFE (PPSMC_Result_UnknownCmd) rejects immediately and caches unsupported (msg, param >> 16)
    c2p90 = Mock(**{"read.return_value": 0xFE})
    adev = SimpleNamespace(
      mmMP1_SMN_C2PMSG_90=c2p90,
      mmMP1_SMN_C2PMSG_82=Mock(),
      mmMP1_SMN_C2PMSG_66=Mock(),
      write_regs_ordered=Mock(),
    )
    smu = AM_SMU(adev)
    self.assertFalse(smu._try_optional_msg(0x99, 1 << 16, timeout=50))
    self.assertIn((0x99, 1), smu._unsupported_smu_msgs)
    adev.write_regs_ordered.reset_mock()
    self.assertFalse(smu._try_optional_msg(0x99, 1 << 16, timeout=50))
    adev.write_regs_ordered.assert_not_called()
    # Different clock domain (2 << 16) must NOT be suppressed by (0x99, 1)!
    c2p90.read.return_value = 1
    self.assertTrue(smu._try_optional_msg(0x99, 2 << 16, timeout=50))


if __name__ == "__main__":
  unittest.main()
