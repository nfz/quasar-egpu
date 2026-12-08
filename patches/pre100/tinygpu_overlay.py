"""Select the workspace's TinyGPU client before first importing the AMD device."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def activate():
    sys.dont_write_bytecode = True
    ref = Path(os.getenv("TINYGRAD_REFERENCE", str(ROOT.parent / "tinygrad"))).resolve()
    if not (ref / "tinygrad/__init__.py").is_file():
        raise FileNotFoundError(f"Set TINYGRAD_REFERENCE to the reference tinygrad checkout: {ref}")
    sys.path.insert(0, str(ref))
    import tinygrad.runtime as runtime
    import tinygrad.runtime.support as support
    import tinygrad.runtime.support.am as am
    for package, rel in [(runtime, "runtime"), (support, "runtime/support"), (am, "runtime/support/am")]:
        path = str(ROOT / "src/tinygrad" / rel)
        if path not in package.__path__:
            package.__path__.insert(0, path)
    for name in ("tinygrad.runtime.ops_amd", "tinygrad.runtime.support.system", "tinygrad.runtime.support.am.ip"):
        if name in sys.modules and not Path(sys.modules[name].__file__).resolve().is_relative_to(ROOT / "src"):
            raise RuntimeError(f"Call tinygpu_overlay.activate() before importing {name}")
    bridge = str(ROOT / "src/bridge")
    if bridge not in sys.path:
        sys.path.insert(0, bridge)
