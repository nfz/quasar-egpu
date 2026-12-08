"""Time MMIO through the installed protocol on VRAM allocated by the caller's GPU VM."""
import importlib.util
import os
from pathlib import Path
import statistics
import sys
import time


def _upstream_device(active):
    source = Path(os.environ.get("TINYGRAD_REFERENCE", str(Path(__file__).resolve().parents[2] / "tinygrad")))
    name = "tinygrad.runtime.support.upstream_system"
    spec = importlib.util.spec_from_file_location(name, source / "tinygrad/runtime/support/system.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    instance = object.__new__(mod.RemotePCIDevice)
    instance.sock, instance.dev_id = active.sock, active.dev_id
    return instance


def timed(action, n):
    values = []
    for _ in range(n):
        start = time.perf_counter_ns()
        action()
        values.append((time.perf_counter_ns() - start) / 1000)
    return {"p50_us": statistics.median(values), "p95_us": sorted(values)[(95*n-1)//100], "n": n}


def measure_mmio(dev, size, iterations, checkpoint=None):
    size = min(size, 64 << 20)
    live = dev.iface.pci_dev
    old = _upstream_device(live)
    vram = dev.iface.alloc(size, cpu_access=True, force_devmem=True)
    bar = dev.iface.vram_bar
    offset, span = vram.meta.mapping.paddrs[0]
    results = {}
    try:
        if span < size:
            raise RuntimeError("VRAM scratch must be one contiguous extent")
        live.bar_info(bar)
        for label, pci in (("original_client", old), ("optimized_client", live)):
            def write(data):
                pci._bulk_write(7, bar, offset, data)
            def read(n):
                return pci._bulk_read(6, bar, offset, n)
            tiny = bytes.fromhex("ac128e50")
            write(tiny)
            if read(4) != tiny:
                raise ValueError(f"{label} initial VRAM readback mismatch at {offset:#x}")
            samples = max(20, iterations)
            small = {
                "read4": timed(lambda: read(4), samples),
                "write4_call": timed(lambda: write(tiny), samples),
                "write4_read4": timed(lambda: (write(tiny), read(4)), samples),
            }
            large = {}
            results[label] = {"scratch_BAR":bar,"scratch_physical_offset":offset,"allocation_bytes":size,
                              **small,"bulk_bytes":large}
            if checkpoint: checkpoint(results)
            for nbytes in sorted({min(size, n) for n in (65536, 1 << 20, size)}):
                pattern = bytes(range(256)) * (nbytes // 256) + bytes(range(nbytes % 256))
                samples = max(3, min(iterations, 12, (32 << 20) // nbytes))
                write(pattern)
                if read(nbytes) != pattern:
                    raise ValueError(f"{label} BAR scratch failed {nbytes}-byte verification")
                wr = timed(lambda: (write(pattern), read(4)), samples)
                rd = timed(lambda: read(nbytes), samples)
                for stat in (wr, rd):
                    stat["median_MB_s"] = nbytes / stat["p50_us"]
                large[str(nbytes)] = {"write_with_4byte_readback": wr, "read": rd}
                if checkpoint: checkpoint(results)
    finally:
        dev.synchronize()
        dev.iface.free(vram)
    return results
