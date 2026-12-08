"""Same RAM endpoint, two wire protocols, one producer, verified payloads."""
import argparse
import array
import ctypes as C
import errno
import json
import mmap
import os
from pathlib import Path
import socket
import statistics
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
REQUEST = struct.Struct("<BIIQQQ")
REPLY = struct.Struct("<BQQ")


class Op(C.Structure):
    _fields_ = [(k, C.c_uint32) for k in ("opcode", "bar")] + [
        (k, C.c_uint64) for k in ("offset", "value", "mask", "window_offset")] + [
        ("width", C.c_uint32), ("limit", C.c_uint32), ("status", C.c_int32), ("reserved", C.c_uint32)]


def exact(sock, n):
    first = sock.recv(n)
    if len(first) == n:
        return first
    out = bytearray(first)
    while len(out) < n:
        part = sock.recv(n-len(out))
        if not part:
            raise EOFError("short response")
        out.extend(part)
    return bytes(out)


def rpc(sock, cmd, bar=0, a=0, n=0, need_fd=False):
    sock.sendall(REQUEST.pack(cmd, 0, bar, a, n, 0))
    fd = None
    if need_fd:
        part, ancillary, flags, _ = sock.recvmsg(REPLY.size, socket.CMSG_SPACE(4))
        if flags & socket.MSG_CTRUNC:
            raise ValueError("truncated control record")
        for level, typ, raw in ancillary:
            if (level, typ) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                fd, = array.array("i", raw)
        data = part + (exact(sock, REPLY.size - len(part)) if len(part) < REPLY.size else b"")
    else:
        data = exact(sock, REPLY.size)
    status, r0, r1 = REPLY.unpack(data)
    if status:
        raise RuntimeError(f"command {cmd} failed")
    return r0, r1, fd


def samples(fn, count, byte_count=0):
    fn()
    us = []
    for _ in range(count):
        start = time.perf_counter_ns()
        fn()
        us.append((time.perf_counter_ns()-start)/1000)
    median = statistics.median(us)
    return {"n": count, "p50_us": median, "p95_us": sorted(us)[(95*count-1)//100],
            **({"p50_MB_s": byte_count/median} if byte_count else {})}


def run(sock):
    abi, flags, _ = rpc(sock, 15)
    if abi != 1 or flags & 5 != 5:
        raise RuntimeError("RAM backend required")
    for bar in (0, 2):
        rpc(sock, 1, bar)
    size, window, fd = rpc(sock, 12, a=1, need_fd=True)
    assert fd is not None and size - window == 64 << 20
    try:
        mem = mmap.mmap(fd, size)
    finally:
        os.close(fd)
    base = C.addressof(C.c_char.from_buffer(mem))
    lib = C.CDLL(str(ROOT / "build/libtinygpu_ring.dylib"))
    submit = lib.tg_ring_submit
    submit.argtypes = [C.c_void_p, C.POINTER(Op), C.c_uint32]
    submit.restype = C.c_int

    def issue(ops):
        result = submit(base, ops, len(ops))
        if result or ops[-1].status:
            raise OSError(result or ops[-1].status, "ring")
    def read(bar, n):
        got, _, _ = rpc(sock, 6, bar, n=n)
        if got != n:
            raise ValueError(f"expected {n} bytes, received {got}")
        return exact(sock, n)
    def write(bar, data):
        sock.sendall(REQUEST.pack(7, 0, bar, 0, len(data), 0) + data)

    results = {"backend": "two processes, RAM-backed BARs", "clock": "perf_counter_ns"}
    try:
        key = 0x12345678
        tiny = struct.pack("<I", key)
        write(2, tiny)
        if read(2, 4) != tiny:
            raise ValueError("v1 ordering")
        n = 2000
        rd = (Op*1)(Op(1, 2, width=4))
        wr = (Op*1)(Op(2, 2, value=key, width=4))
        pair = (Op*2)(wr[0], rd[0])
        batch = (Op*33)(*([wr[0]]*32 + [rd[0]]))
        reg = {
            "v1_socket_read4": samples(lambda: read(2, 4), n),
            "ring_read4": samples(lambda: issue(rd), n),
            "v1_post4_enqueue": samples(lambda: write(2, tiny), n),
            "ring_write4_completion": samples(lambda: issue(wr), n),
            "v1_post4_read4": samples(lambda: (write(2, tiny), read(2, 4)), n),
            "ring_write4_read4_batch": samples(lambda: issue(pair), n),
        }
        wire_batch = (REQUEST.pack(7, 0, 2, 0, 4, 0) + tiny) * 32
        reg["v1_packed32_writes_readback"] = samples(lambda: (sock.sendall(wire_batch), read(2, 4)), 500)
        reg["ring32_writes_readback"] = samples(lambda: issue(batch), 500)
        assert rd[0].value == pair[1].value == batch[32].value == key and all(x.status == 0 for x in batch)
        poll = (Op*1)(Op(3, 2, value=key, mask=0xffffffff, width=4, limit=16))
        issue(poll)
        poll[0].value = 1
        if submit(base, poll, 1) or poll[0].status != errno.ETIMEDOUT or poll[0].value != key:
            raise RuntimeError("poll limit or final value incorrect")
        results["scalar"] = reg
        large = {}
        for size in (65536, 1 << 20, 8 << 20, 64 << 20):
            payload = bytes(range(256)) * (size//256)
            zero = bytes(size)
            upload = (Op*1)(Op(4, 0, width=size))
            download = (Op*1)(Op(5, 0, width=size))
            def upload_full():
                mem[window:window+size] = payload
                issue(upload)
            def download_full():
                issue(download)
                return mem[window:window+size]
            times = 5 if size >= 8 << 20 else 15
            # V1's posted write requires a subsequent ordered read for fair completion.
            write(0, payload)
            if read(0, size) != payload:
                raise ValueError("socket payload mismatch")
            r = {"v1_write_read4": samples(lambda: (write(0, payload), read(0, 4)), times, size),
                 "v1_read_bytes": samples(lambda: read(0, size), times, size)}
            write(0, zero)
            if read(0, 4) != bytes(4):
                raise ValueError("clear mismatch")
            upload_full()
            mem[window:window+size] = zero
            if download_full() != payload:
                raise ValueError("window payload mismatch")
            r["ring_staged_write"] = samples(lambda: issue(upload), times, size)
            r["ring_staged_read"] = samples(lambda: issue(download), times, size)
            r["ring_bytes_write"] = samples(upload_full, times, size)
            r["ring_bytes_read"] = samples(download_full, times, size)
            large[str(size)] = r
        results["bulk"] = large
        return results
    finally:
        mem.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--server", type=Path, default=ROOT / "build/tinygpu-server")
    args = p.parse_args()
    # A private directory avoids a collision with tinygrad's real tinygpu.sock.
    with tempfile.TemporaryDirectory(dir=ROOT/"build", prefix="t-") as tmp:
        path = str(Path(tmp) / "s")
        proc = subprocess.Popen([args.server, "--simulate", path], stdout=subprocess.DEVNULL)
        try:
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(15)
                for _ in range(200):
                    if proc.poll() is not None:
                        raise RuntimeError("simulation failed to start")
                    try:
                        sock.connect(path)
                        break
                    except FileNotFoundError:
                        time.sleep(.01)
                else:
                    raise TimeoutError("simulation socket")
                report = run(sock)
            print(json.dumps(report, indent=2))
        finally:
            proc.terminate()
            proc.wait()
