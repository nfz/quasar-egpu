"""Select the workspace's TinyGPU client before first importing the AMD device."""
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def activate():
    sys.dont_write_bytecode = True
    env_ref = os.getenv("TINYGRAD_REFERENCE")
    if env_ref:
        ref = Path(env_ref).resolve()
        if not (ref / "tinygrad/__init__.py").is_file():
            raise FileNotFoundError(f"TINYGRAD_REFERENCE does not contain tinygrad/__init__.py: {ref}")
        if str(ref) not in sys.path:
            sys.path.insert(0, str(ref))
    else:
        sibling = (ROOT.parent / "tinygrad").resolve()
        if (sibling / "tinygrad/__init__.py").is_file():
            if str(sibling) not in sys.path:
                sys.path.insert(0, str(sibling))
        elif importlib.util.find_spec("tinygrad") is None:
            raise FileNotFoundError(
                "tinygrad not found. Set TINYGRAD_REFERENCE=/path/to/tinygrad or install tinygrad."
            )
    if os.environ.get("DEV") == "PCI+AMD":
        os.environ.setdefault("JIT_BATCH_SIZE", "128")
    import tinygrad.runtime as runtime
    import tinygrad.runtime.support as support
    import tinygrad.runtime.support.am as am
    for package, rel in [(runtime, "runtime"), (support, "runtime/support"), (am, "runtime/support/am")]:
        path = str(ROOT / "src/tinygrad" / rel)
        if path not in package.__path__:
            package.__path__.insert(0, path)
    for name in (
        "tinygrad.runtime.ops_amd",
        "tinygrad.runtime.support.system",
        "tinygrad.runtime.support.am.ip",
        "tinygrad.runtime.support.am.amdev",
    ):
        if name in sys.modules and not Path(sys.modules[name].__file__).resolve().is_relative_to(ROOT / "src"):
            raise RuntimeError(f"Call tinygpu_overlay.activate() before importing {name}")
    bridge = str(ROOT / "src/bridge")
    if bridge not in sys.path:
        sys.path.insert(0, bridge)
