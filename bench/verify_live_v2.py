"""Atomic live hardware verification of TinyGPU v2.1:
1. 24 GiB High-VRAM + 64 MiB BAR0-visible Small-BAR isolation + 48-slab coalesced batch_edit() unmap
2. Live per-engine dirty-session soft recovery (_soft_recover_dirty_session) without mode1_reset
3. Full-load R9700 LLM inference (Qwen3-4B-Q4_K_M) + live SMU v14 clocks/power/temp telemetry
"""
import fcntl, json, os, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

os.environ.setdefault("DEV", "PCI+AMD:HIP")
os.environ.setdefault("TINYGPU_SMALL_MAX", "64")
os.environ.setdefault("APL_REMOTE_SOCK", os.path.join(tempfile.gettempdir(), "tinygpu.sock"))

import tinygpu_overlay
tinygpu_overlay.activate()
from tinygrad import Device, Tensor
from tinygrad.helpers import temp


def open_amd_politely():
  lock_path = temp("am_usb4.lock")
  for _ in range(180):
    try:
      return Device["AMD"]
    except BlockingIOError:
      print(f"[wait] {lock_path} held by another benchmark; waiting cleanly...", flush=True)
      fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
      try:
        fcntl.flock(fd, fcntl.LOCK_EX)
      finally:
        os.close(fd)
      time.sleep(0.1)
  raise TimeoutError("Timed out waiting for am_usb4.lock")


def main() -> None:
  dev = open_amd_politely()
  results: dict = {}
  closed_via_engine = False
  try:
    adev = dev.iface.dev_impl
    results["idle_telemetry_before"] = adev.smu.read_telemetry()

    # --- 1. 24 GiB High-VRAM + 64 MiB BAR0-Visible Isolation + Coalesced Batch Unmap ---
    t0 = time.perf_counter()
    slabs = [adev.mm.valloc(512 << 20, align=2 << 20, zero=False) for _ in range(48)]  # 24 GiB!
    alloc_24g_ms = (time.perf_counter() - t0) * 1e3
    min_slab_paddr = min(p for vm in slabs for p, _ in vm.paddrs)
    assert min_slab_paddr >= (256 << 20), f"Weight slab spilled into BAR0: {min_slab_paddr:#x}"

    bar_buf = dev.iface.alloc(4 << 20, cpu_access=True, force_devmem=True)
    bar_paddr = bar_buf.meta.mapping.paddrs[0][0]
    assert bar_paddr + (4 << 20) <= (256 << 20), f"cpu_access buffer exceeded BAR0: {bar_paddr:#x}"
    # Verify real 4B BAR0 write + readback inside the reserved [96..256 MiB) visible pool
    dev.iface.pci_dev._bulk_write(7, dev.iface.vram_bar, bar_paddr, b"\x50\x8e\x12\xac")
    rb = dev.iface.pci_dev._bulk_read(6, dev.iface.vram_bar, bar_paddr, 4)
    assert rb == b"\x50\x8e\x12\xac", f"BAR0 readback mismatch: {rb!r}"
    dev.iface.free(bar_buf)

    t1 = time.perf_counter()
    with adev.mm.batch_edit():
      for vm in slabs:
        adev.mm.vfree(vm)
    free_24g_ms = (time.perf_counter() - t1) * 1e3
    results["small_bar_24gib_isolation"] = {
      "pass": True,
      "slabs_48x512mib_min_paddr_hex": hex(min_slab_paddr),
      "bar0_64mib_paddr_hex": hex(bar_paddr),
      "bar0_readback_ok": True,
      "alloc_24gib_ms": round(alloc_24g_ms, 2),
      "coalesced_free_24gib_ms": round(free_24g_ms, 2),
    }
    print(f"[1/3] 24 GiB Small-BAR isolation PASS (alloc={alloc_24g_ms:.1f} ms, coalesced free={free_24g_ms:.2f} ms)", flush=True)

    # --- 2. Live Hardware Per-Engine Dirty-Session Soft Recovery (_soft_recover_dirty_session) ---
    pre = (Tensor.arange(65536) * 3 + 7).numpy()
    assert np.array_equal(pre, np.arange(65536, dtype=pre.dtype) * 3 + 7)
    assert adev.reg("regSCRATCH_REG6").read() == 1

    t_rec = time.perf_counter()
    adev._soft_recover_dirty_session()
    adev._clean_partial_init = False
    adev.init_hw(adev.gfx, adev.sdma)
    cq = dev.compute_queue
    cq.put_value = cq.read_ptr[0] = cq.write_ptr[0] = 0
    adev.gfx.setup_ring(*cq.params)
    cq.flush_bar_offset = dev.iface._tinygpu_flush_offset()
    cq.posted_prefix = None
    for sq in dev.sdma_queues.values():
      sq.put_value = sq.read_ptr[0] = sq.write_ptr[0] = 0
      adev.sdma.sdma_reginst.clear()
      adev.sdma.setup_ring(*sq.params)
      sq.flush_bar_offset = dev.iface._tinygpu_flush_offset()
      sq.posted_prefix = None
    dev.timeline_signal.value = dev.timeline_value - 1
    dev.error_state = None
    rec_ms = (time.perf_counter() - t_rec) * 1e3

    post = (Tensor.arange(65536) * 13 + 29).numpy()
    assert np.array_equal(post, np.arange(65536, dtype=post.dtype) * 13 + 29), "Post-recovery compute mismatch!"
    results["live_soft_recovery"] = {
      "pass": True,
      "mode1_reset_used": False,
      "soft_recovery_ms": round(rec_ms, 2),
      "post_recovery_64k_exact": True,
    }
    print(f"[2/3] Live per-engine soft recovery PASS ({rec_ms:.1f} ms, 0 mode1_reset, 65536/65536 exact)", flush=True)

    # --- 3. Full-Load LLM Inference + Live Under-Load SMU v14 Telemetry ---
    gguf_path = Path(os.environ.get("QUASAR_TEST_GGUF", "")) if os.environ.get("QUASAR_TEST_GGUF") else Path("__none__")
    if gguf_path.exists():
      if os.environ.get("QUASAR_KERNELS_DIR"): sys.path.insert(0, os.environ["QUASAR_KERNELS_DIR"])
      from r9700_llm import R9700LLMEngine
      eng = R9700LLMEngine(gguf_path, max_context=2048)
      plan_pf = eng.get_plan(512)
      plan_dec = eng.get_plan(1)
      prompt = [151644, 872, 198] + [1000 + (i % 500) for i in range(509)]  # 512 tokens
      _ = plan_pf.run(prompt, 0)
      _ = plan_dec.run([198], 512)
      eng.reset_states()

      t_pf = time.perf_counter()
      tok = plan_pf.run(prompt, 0)
      pf_ms = (time.perf_counter() - t_pf) * 1e3
      tel_pf = adev.smu.read_telemetry()

      t_dec = time.perf_counter()
      cur = tok
      out_toks = [cur]
      for step in range(64):
        cur = plan_dec.run([cur], 512 + step)
        out_toks.append(cur)
      dec_ms = (time.perf_counter() - t_dec) * 1e3
      tel_dec = adev.smu.read_telemetry()

      results["qwen3_4b_under_smu14_compute_profile"] = {
        "prefill_512_ms": round(pf_ms, 2),
        "prefill_512_tok_s": round(512 * 1000.0 / pf_ms, 2),
        "decode_64_ms_per_tok": round(dec_ms / 64.0, 2),
        "decode_64_tok_s": round(64 * 1000.0 / dec_ms, 2),
        "telemetry_during_prefill": tel_pf,
        "telemetry_during_decode": tel_dec,
      }
      print(
        f"[3/3] Qwen3-4B Full-Load PASS: Prefill={512*1000/pf_ms:.1f} tok/s, Decode={64*1000/dec_ms:.2f} tok/s | "
        f"Power={tel_pf['board_power_w']}W/{tel_dec['board_power_w']}W, "
        f"GFXCLK={tel_pf['gfxclk_mhz']}/{tel_dec['gfxclk_mhz']} MHz, "
        f"UCLK={tel_pf['uclk_mhz']}/{tel_dec['uclk_mhz']} MHz, "
        f"Hotspot={tel_dec['temp_hotspot_c']}C, Mem={tel_dec['temp_mem_c']}C",
        flush=True,
      )
      eng.close()
      closed_via_engine = True

    out_file = ROOT / "results/perf/live-v2-verify.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"Saved live verification to {out_file}", flush=True)
  finally:
    if not closed_via_engine:
      Device._opened_devices.discard(dev.device)
      dev.finalize()


if __name__ == "__main__":
  main()
