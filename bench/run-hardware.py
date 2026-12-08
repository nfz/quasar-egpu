"""Acquire idle-sleep protection and check the live Unix socket and eGPU locks."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INSTALLED = "/Applications/TinyGPU.app/Contents/MacOS/TinyGPU"


def capture(*args):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def guarded_run(mode, socket, forwarded):
    proc = capture("/bin/ps", "-axo", "pid=,command=")
    proc.check_returncode()
    server_pid = None
    for line in proc.stdout.splitlines():
        fields = line.lstrip().split(None, 1)
        if len(fields) != 2:
            continue
        pid, command = fields
        if command.startswith("/Library/SystemExtensions/") and "tinygpu" in command.lower():
            print(f"[preflight] pid={pid} {command}", flush=True)
        # Match actual server command lines, including a separately signed build in this workspace.
        if " server " in command:
            executable, path = command.split(" server ", 1)
            qualified = executable == INSTALLED or (executable.startswith(str(ROOT)+"/") and
                                                    Path(executable).name in ("TinyGPU", "TinyGPU-host"))
        else:
            executable = str(ROOT / "build/tinygpu-server")
            qualified = command.startswith(executable+" /")
            path = command[len(executable)+1:]
        if not qualified:
            continue
        fds = capture("/usr/sbin/lsof", "-nP", "-a", "-U", "-p", pid, "-Ffn")
        fds.check_returncode()
        names = [entry[1:] for entry in fds.stdout.splitlines() if entry.startswith("n")]
        if names != [path]:
            raise SystemExit(f"TinyGPU pid={pid} already has a client, or unexpected socket inventory: {names!r}")
        print(f"[preflight] pid={pid} {command}", flush=True)
        if path == socket:
            server_pid = pid
    if not server_pid:
        raise SystemExit(f"No existing TinyGPU daemon at {socket}")
    darwin_tmp = capture("/usr/bin/getconf", "DARWIN_USER_TEMP_DIR")
    darwin_tmp.check_returncode()
    paths = {Path("/tmp/am_usb4.lock"), Path(darwin_tmp.stdout.strip()) / "am_usb4.lock",
             Path(tempfile.gettempdir()) / "am_usb4.lock"}
    locks = []
    for path in sorted(paths):
        try:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
        except FileNotFoundError:
            print(f"[preflight] {path} absent", flush=True)
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"eGPU lock is held: {path}")
        print(f"[preflight] {path} free", flush=True)
        locks.append((path, fd))
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TINYGPU_HARDWARE_GUARDED": "1", "TINYGPU_BENCH_GUARDED": "1",
           "APL_REMOTE_SOCK": socket, "CACHEDB": str(ROOT / "build/cache.db")}
    profile = capture("/usr/sbin/system_profiler", "-json", "SPPCIDataType")
    profile.check_returncode()
    target = next((d for d in json.loads(profile.stdout).get("SPPCIDataType", [])
                   if d.get("sppci_vendor-id") == "0x1002" and d.get("sppci_device-id") == "0x7551"), {})
    state = target.get("sppci_link-status", "unknown")
    print(f"[preflight] R9700 1002:7551 PCIe {state}", flush=True)
    env["TINYGPU_PCI_LINK"] = state
    if (mode == "perf" or (mode == "hardware" and "--shared-only" not in forwarded)) and state != "Link up":
        raise SystemExit("Full AMD benchmark needs an operational R9700 PCIe link")
    if mode == "mach":
        argv = [str(ROOT / "build/mach-entry"), "--bar2-readonly"]
        if forwarded:
            raise SystemExit("mach accepts no benchmark options")
    else:
        # APLRemotePCIDevice acquires this same advisory lock before connecting.
        # Retain the additional /tmp lock, if it exists, throughout the benchmark.
        for path, fd in locks:
            if path.resolve() == (Path(tempfile.gettempdir()) / "am_usb4.lock").resolve():
                os.close(fd)
        argv = [sys.executable, "-B", str(ROOT / "bench" / ("perf_round.py" if mode == "perf" else "hardware.py")), "--socket", socket, *forwarded]
    return subprocess.call(argv, env=env, cwd=ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("mode", choices=["mach", "hardware", "perf"])
    parser.add_argument("--socket", default=os.environ.get("APL_REMOTE_SOCK", str(Path(tempfile.gettempdir()) / "tinygpu.sock")))
    parser.add_argument("--under-caffeinate", action="store_true", help=argparse.SUPPRESS)
    args, extra = parser.parse_known_args()
    if args.under_caffeinate:
        sys.exit(guarded_run(args.mode, args.socket, extra))
    os.execv("/usr/bin/caffeinate", ["caffeinate", "-i", "-s", sys.executable, "-B", __file__,
                                     "--under-caffeinate", "--socket", args.socket, args.mode, *extra])
