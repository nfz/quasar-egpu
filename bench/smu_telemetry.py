"""Live R9700 SMU v14 telemetry & soft-recovery inspector."""
import json, os, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PCI+AMD:HIP")
os.environ.setdefault("APL_REMOTE_SOCK", os.path.join(tempfile.gettempdir(), "tinygpu.sock"))

import tinygpu_overlay
tinygpu_overlay.activate()
from tinygrad import Device


def main() -> None:
  dev = Device["AMD"]
  try:
    adev = dev.iface.dev_impl
    tel = adev.smu.read_telemetry()
    out = {
      "device": dev.device,
      "arch": dev.arch,
      "partial_boot": bool(adev.partial_boot),
      "dirty_soft_recovered": bool(getattr(adev, "_dirty_recovered", False)),
      "vram_MiB": adev.vram_size >> 20,
      "bar0_MiB": adev.vram.nbytes >> 20,
      "visible_pa_MiB": (adev.mm.visible_pa_allocator.size >> 20) if getattr(adev.mm, "visible_pa_allocator", None) else 0,
      "telemetry": tel,
    }
    print(json.dumps(out, indent=2))
  finally:
    Device._opened_devices.discard(dev.device)
    dev.finalize()


if __name__ == "__main__":
  main()
