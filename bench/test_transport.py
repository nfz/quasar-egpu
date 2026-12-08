"""Socket framing, ring progress and bounds regression tests using the RAM backend only."""
import array
import ctypes as C
import errno
import mmap
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
REQ = struct.Struct('<BIIQQQ')
RESP = struct.Struct('<BQQ')


class Op(C.Structure):
  _fields_ = [
    ('op', C.c_uint32), ('bar', C.c_uint32), ('offset', C.c_uint64), ('value', C.c_uint64),
    ('mask', C.c_uint64), ('window_offset', C.c_uint64), ('width', C.c_uint32),
    ('limit', C.c_uint32), ('status', C.c_int32), ('reserved', C.c_uint32)]


def recvn(sock, n):
  data = bytearray()
  while len(data) < n:
    part = sock.recv(n - len(data))
    if not part:
      raise EOFError()
    data.extend(part)
  return bytes(data)


def main(server):
  lib = C.CDLL(str(ROOT / 'build/libtinygpu_ring.dylib'))
  submit = lib.tg_ring_submit
  submit.argtypes = [C.c_void_p, C.POINTER(Op), C.c_uint32]
  submit.restype = C.c_int
  with tempfile.TemporaryDirectory(dir=ROOT / 'build', prefix='t') as tmp:
    path = str(Path(tmp) / 's')
    proc = subprocess.Popen([server, '--simulate', path])
    try:
      for _ in range(200):
        if Path(path).is_socket(): break
        if proc.poll() is not None: raise RuntimeError('simulator exited')
        time.sleep(0.005)
      with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(5)
        sock.connect(path)
        # Fragment a 33-byte request across writes.
        req = REQ.pack(15, 0, 0, 0, 0, 0)
        for byte in req: sock.sendall(bytes([byte]))
        assert RESP.unpack(recvn(sock, RESP.size)) == (0, 1, 5)
        for b in (0, 2, 5):
          sock.sendall(REQ.pack(1, 0, b, 0, 0, 0))
          assert RESP.unpack(recvn(sock, RESP.size))[0] == 0
        sock.sendall(REQ.pack(12, 0, 0, 1, 0, 0))
        data, anc, flags, _ = sock.recvmsg(RESP.size, socket.CMSG_SPACE(4))
        assert not flags & socket.MSG_CTRUNC and len(anc) == 1
        status, size, window = RESP.unpack(data + recvn(sock, RESP.size - len(data)))
        assert status == 0 and window == 65536
        fds = array.array('i', anc[0][2])
        with mmap.mmap(fds[0], size) as mapping:
          os.close(fds[0])
          ptr = C.addressof(C.c_char.from_buffer(mapping))

          def run(*items):
            buf = (Op * len(items))(*items)
            assert submit(ptr, buf, len(buf)) == 0
            return list(buf)

          # Published batches cross the 256-slot boundary repeatedly.
          for k in range(14):
            writes = [Op(op=2, bar=5, offset=i*4, value=k+i, width=4) for i in range(129)]
            assert all(item.status == 0 for item in run(*writes))
            reads = run(*(Op(op=1, bar=5, offset=i*4, width=4) for i in range(129)))
            assert all(item.value == k+i and item.status == 0 for i, item in enumerate(reads))
          w, r = run(Op(op=2, bar=2, offset=8, value=0x9876543210abcdef, width=8),
                     Op(op=1, bar=2, offset=8, width=8))
          assert not w.status and not r.status and r.value == 0x9876543210abcdef
          matched, expired = run(Op(op=3, bar=2, offset=8, value=0xef, mask=255, width=8, limit=3),
                                 Op(op=3, bar=2, offset=8, value=0xab, mask=255, width=8, limit=3))
          assert matched.status == 0 and expired.status == errno.ETIMEDOUT and expired.value == r.value
          for bar, off, size, window_off, expected in [
            (5, 2, 4, 0, errno.EINVAL), (2, 4, 8, 0, errno.EINVAL), (6, 0, 4, 0, errno.EINVAL),
            (0, 2**64-1, 1, 0, errno.ERANGE), (0, 0, 1, 2**64-1, errno.ERANGE)
          ]:
            assert run(Op(op=4, bar=bar, offset=off, width=size, window_offset=window_off))[0].status == expected
          sample = bytes(range(251)) * 83
          mapping[window+7:window+7+len(sample)] = sample
          sent, got = run(Op(op=4, bar=0, offset=3, width=len(sample), window_offset=7),
                          Op(op=5, bar=0, offset=3, width=len(sample), window_offset=32771))
          assert not sent.status and not got.status
          assert mapping[window+32771:window+32771+len(sample)] == sample
          sock.sendall(REQ.pack(6, 0, 0, 3, len(sample), 0))
          assert RESP.unpack(recvn(sock, RESP.size)) == (0, len(sample), 0)
          assert recvn(sock, len(sample)) == sample
          # Check waking a sleeping consumer, then a partial v1 write and disconnect.
          def server_cpu():
            ts = subprocess.check_output(['ps', '-p', str(proc.pid), '-o', 'time='], text=True).strip()
            seconds = 0.0
            for part in ts.split(':'): seconds = seconds * 60 + float(part)
            return seconds
          t0, cpu0 = time.monotonic(), server_cpu()
          time.sleep(1.25)
          cpu_ms, elapsed = (server_cpu() - cpu0) * 1000, time.monotonic() - t0
          print(f'Idle connected RAM server: {cpu_ms:.0f} ms CPU / {elapsed:.3f} s wall (ps resolution 10 ms)')
          assert run(Op(op=1, bar=5, width=4))[0].status == 0
          sock.sendall(REQ.pack(7, 0, 5, 0, 4, 0) + b'xx')
      with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(5)
        sock.connect(path)
        sock.sendall(REQ.pack(15, 0, 0, 0, 0, 0))
        assert RESP.unpack(recvn(sock, 17)) == (0, 1, 5)
        # Oversized legacy posted write is rejected before reading the payload.
        sock.sendall(REQ.pack(7, 0, 0, 0, 2**64-1, 0))
        assert sock.recv(1) == b''
      print('PASS: fragmented v1 framing, v1/v2 ordering, wrap, batch, poll, 64-bit doorbell, VRAM boundaries, wake, disconnect')
    finally:
      proc.terminate()
      proc.wait(timeout=5)


if __name__ == '__main__':
  main(sys.argv[1] if len(sys.argv) == 2 else ROOT / 'build/tinygpu-server')
