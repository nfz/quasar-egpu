"""TinyGPU's local AF_UNIX transport. A Session owns one producer and one control stream."""
import array
import contextlib
import ctypes as C
import mmap
import os
from pathlib import Path
import socket
import struct
import threading

REQ = struct.Struct("<BIIQQQ")
RESP = struct.Struct("<BQQ")
PAIR = struct.Struct("<QQ")
BULK = 64 << 20
GPU_PAGE = 4096
CAP_RING, CAP_DMA = 1, 2

class RPCError(RuntimeError): pass

class RingCommandError(OSError):
  """The server completed this command and reported its status and final read value."""
  def __init__(self, index, status, value):
    super().__init__(status, f"Ring command {index}: {os.strerror(status)}")
    self.value = value

def exact(sock, length):
  if not length: return b''
  part = sock.recv(length)
  if len(part) == length: return part
  chunks, remaining = [part], length-len(part)
  while remaining and chunks[-1]:
    chunks.append(sock.recv(remaining))
    remaining -= len(chunks[-1])
  if remaining: raise EOFError("Truncated TinyGPU response")
  return b''.join(chunks)

def send_parts(sock, *parts):
  parts = [memoryview(p).cast('B') for p in parts if len(p)]
  while parts:
    sent = sock.sendmsg(parts)
    if not sent: raise EOFError("TinyGPU socket closed during send")
    while parts and sent >= len(parts[0]): sent -= len(parts.pop(0))
    if parts and sent: parts[0] = parts[0][sent:]

class Op(C.Structure):
  _fields_ = [('op', C.c_uint32), ('bar', C.c_uint32), ('offset', C.c_uint64), ('value', C.c_uint64),
              ('mask', C.c_uint64), ('window_offset', C.c_uint64), ('width', C.c_uint32), ('limit', C.c_uint32),
              ('status', C.c_int32), ('reserved', C.c_uint32)]

class Session:
  def __init__(self, sock):
    self.sock, self.lock = sock, threading.RLock()
    self.flags, self.ring, self.lib, self.closed = 0, None, None, False
    # v1 reports unknown commands with an empty error. A driver/service error has a message.
    try: abi, self.flags, _, _ = self.rpc(15)
    except RPCError as e:
      if e.args != ('',): raise
      return
    if abi != 1: raise ValueError(f"Unsupported TinyGPU server ABI {abi}")
    if self.flags & CAP_RING and not os.getenv("TINYGPU_DISABLE_RING"):
      default = Path(__file__).resolve().parents[4] / 'build/libtinygpu_ring.dylib'
      self.lib = C.CDLL(os.environ.get('TINYGPU_RING_LIB', str(default)))
      self.lib.tg_ring_submit.argtypes = [C.c_void_p, C.POINTER(Op), C.c_uint32]
      self.lib.tg_ring_submit.restype = C.c_int
      size, self.window, _, fd = self.rpc(12, 1, fd_expected=True)
      try:
        if self.window != 65536 or size != self.window + BULK: raise ValueError("Invalid TinyGPU ring layout")
        self.ring = mmap.mmap(fd, size)
      finally: os.close(fd)
      self.base = C.addressof(C.c_ubyte.from_buffer(self.ring))

  def require_hardware_rw_dma(self):
    if self.flags & 4: raise RuntimeError("A simulated TinyGPU cannot issue hardware DMA")
    if self.flags & CAP_DMA or getattr(self,"verified_legacy_r9700",False): return
    # This specific installed v1 R9700 has completed bidirectional byte-for-byte validation.
    # A generic legacy input descriptor still carries no universal D2H guarantee.
    sock = getattr(self,"sock",None)
    if sock is None or sock.family != socket.AF_UNIX or mmap.PAGESIZE != 16384 or os.uname().sysname != 'Darwin':
      raise RuntimeError("Unverified legacy DMA transport")
    get_peer = C.CDLL(None).getpeereid
    get_peer.argtypes = [C.c_int,C.POINTER(C.c_uint),C.POINTER(C.c_uint)]
    uid, gid = C.c_uint(), C.c_uint()
    if get_peer(sock.fileno(),C.byref(uid),C.byref(gid)) or uid.value != os.geteuid():
      raise RuntimeError("Legacy TinyGPU peer ownership could not be verified")
    if os.getenv("TINYGPU_PCI_LINK") == "Link down" or self.rpc(3,0,4)[0] != 0x75511002:
      raise RuntimeError("Legacy bidirectional DMA is verified only on the connected 1002:7551 R9700")
    self.verified_legacy_r9700 = True

  def abort(self):
    # A partial request, partial segment table, or indeterminate ring completion cannot be replayed.
    self.closed = True
    with contextlib.suppress(OSError): self.sock.shutdown(socket.SHUT_RDWR)
    self.sock.close()

  def rpc(self, cmd, a=0, b=0, c=0, *, bar=0, out=0, fd_expected=False):
    with self.lock:
      fds = []
      try:
        self.sock.sendall(REQ.pack(cmd, 0, bar, a, b, c))
        if fd_expected:
          raw, cmsgs, flags, _ = self.sock.recvmsg(RESP.size, socket.CMSG_SPACE(4 * 4))
          for lvl, typ, buf in cmsgs:
            if (lvl, typ) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
              items = array.array("i")
              items.frombytes(buf[:len(buf)//items.itemsize*items.itemsize])
              fds.extend(items)
          if flags & socket.MSG_CTRUNC: raise ValueError("Truncated TinyGPU SCM_RIGHTS")
          raw += exact(self.sock, RESP.size-len(raw))
        else: raw = exact(self.sock, RESP.size)
        status, r0, r1 = RESP.unpack(raw)
        if status:
          if r0 > 65536: raise ValueError("Oversized TinyGPU error")
          raise RPCError(exact(self.sock, r0).decode(errors='replace'))
        if len(fds) != int(fd_expected): raise ValueError("Missing or unexpected TinyGPU file descriptor")
        if fds: os.set_inheritable(fds[0], False)
        if out and cmd == 6 and r0 != out: raise ValueError("Unexpected MMIO response length")
        data = exact(self.sock, out) if out else None
        return r0, r1, data, (fds.pop() if fds else None)
      except RPCError: raise
      except BaseException:
        self.abort()
        raise
      finally:
        for fd in fds: os.close(fd)

  def submit(self, operations):
    """Submit dependent commands in order. Errors never cause the batch to be replayed."""
    if self.ring is None: raise RuntimeError("This server has no negotiated ring")
    if not 1 <= len(operations) <= 256: raise ValueError("Expected 1 to 256 ring operations")
    with self.lock:
      if self.closed: raise ConnectionError("TinyGPU session is closed")
      ops = (Op*len(operations))(*operations)
      if err := self.lib.tg_ring_submit(self.base, ops, len(ops)):
        self.abort()
        raise OSError(err, "Ring transport failed; the connection is closed")
      for i, op in enumerate(ops):
        if op.status: raise RingCommandError(i, op.status, op.value)
      return [op.value for op in ops]

  def read(self, bar, offset, size):
    if offset < 0 or size < 0: raise ValueError("Negative BAR span")
    with self.lock:
      if self.ring is not None and size in (4, 8) and offset % size == 0:
        return self.submit([Op(1, bar, offset, width=size)])[0].to_bytes(size, 'little')
      chunks = []
      for i in range(0, size, BULK):
        length = min(BULK, size-i)
        if self.ring is not None:
          self.submit([Op(5, bar, offset+i, width=length)])
          chunks.append(self.ring[self.window:self.window+length])
        else: chunks.append(self.rpc(6, offset+i, length, bar=bar, out=length)[2])
      return b''.join(chunks)

  def write(self, bar, offset, data):
    if offset < 0: raise ValueError("Negative BAR offset")
    with self.lock:
      data = memoryview(data).cast('B')
      if self.ring is not None and len(data) in (4, 8) and offset % len(data) == 0:
        self.submit([Op(2, bar, offset, int.from_bytes(data,'little'), width=len(data))])
        return
      for i in range(0, len(data), BULK):
        part = data[i:i+BULK]
        if self.ring is not None:
          self.ring[self.window:self.window+len(part)] = part
          self.submit([Op(4, bar, offset+i, width=len(part))])
        else:
          try: send_parts(self.sock, REQ.pack(7, 0, bar, offset+i, len(part), 0), part)
          except BaseException:
            self.abort()
            raise

  @contextlib.contextmanager
  def shared_window(self):
    """Keep exclusive use through the transfer. Submit op 4/5 inside the context."""
    with self.lock:
      if self.ring is None: raise RuntimeError("No shared transfer window")
      with memoryview(self.ring)[self.window:] as view: yield view

  def allocate(self, length, contiguous):
    if length <= 0: raise ValueError("Empty DMA allocation")
    page = mmap.PAGESIZE
    rounded = (length+page-1)//page*page
    with self.lock:
      v2 = bool(self.flags & CAP_DMA)
      size, handle, _, fd = self.rpc(13 if v2 else 2, rounded, int(contiguous), fd_expected=True)
      mm, framed = None, not v2
      try:
        if v2:
          count, = struct.unpack('<I', exact(self.sock, 4))
          if not 0 < count <= 65536: raise ValueError("Invalid DMA segment count")
          table = exact(self.sock, count*PAIR.size)
          framed = True
          segments = list(PAIR.iter_unpack(table))
        if size != rounded: raise ValueError("DMA allocation size differs from request")
        mm = mmap.mmap(fd, size)
        if not v2:
          # v1 puts at most 8192 bytes of descriptors in the payload. Avoid scanning/slicing all VRAM.
          segments = []
          for off in range(0, min(size, 8192), PAIR.size):
            addr, nbytes = PAIR.unpack_from(mm, off)
            if nbytes == 0:
              if addr: raise ValueError("Malformed v1 DMA terminator")
              mm[:off+PAIR.size] = bytes(off+PAIR.size)
              break
            segments.append((addr, nbytes))
          else: raise ValueError("Unterminated v1 DMA table")
        if any(n <= 0 or n % GPU_PAGE or a % GPU_PAGE or a+n > 1 << 64 for a,n in segments) or sum(n for _,n in segments) != size:
          raise ValueError("DMA segments do not exactly cover whole GPU pages")
        if contiguous and any(a+n != next_a for (a,n),(next_a,_) in zip(segments,segments[1:])):
          raise RuntimeError("Server could not supply contiguous device addresses")
        return mm, segments, handle
      except BaseException:
        # A local mmap/validation failure occurred before the address reached any DMA engine.
        # A v2 handle can be rolled back individually once the complete wire reply has been consumed.
        if mm is not None: mm.close()
        if framed: self.release(handle)
        else: self.abort()
        raise
      finally: os.close(fd)

  def release(self, handle):
    if self.flags & CAP_DMA: self.rpc(14, handle)
