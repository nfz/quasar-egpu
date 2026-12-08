"""Device-scoped storage for page-aligned shared allocations. The caller fences before returning a lease."""
import bisect
import ctypes
import mmap
import threading
from tinygrad.helpers import round_up
from tinygrad.runtime.support.hcq import HCQBuffer
from tinygrad.runtime.support.memory import VirtMapping

class _Shard:
  def __init__(self, backing):
    self.backing = backing
    self.holes = [(0, backing.size)]
    self.last = None
    self.metal_owner = None
    self.metal_lib = None

  def reserve(self, size):
    for idx, (start, length) in enumerate(self.holes):
      if length < size: continue
      if length == size: self.holes.pop(idx)
      else: self.holes[idx] = (start+size, length-size)
      return start
    return None

  def put(self, offset, size):
    idx = bisect.bisect_left(self.holes, (offset, 0))
    if idx < len(self.holes) and offset+size == self.holes[idx][0]:
      size += self.holes.pop(idx)[1]
    if idx and sum(self.holes[idx-1]) == offset:
      start, prev = self.holes[idx-1]
      self.holes[idx-1] = (start, prev+size)
    else: self.holes.insert(idx, (offset,size))

  def template(self, offset, size):
    if self.last is not None and self.last[:2] == (offset,size): return self.last[2:]
    parent = self.backing.meta.mapping
    runs, left, skip = [], size, offset
    for address, length in parent.paddrs:
      if skip >= length:
        skip -= length
        continue
      take = min(length-skip, left)
      runs.append((address+skip, take))
      left -= take
      if not left: break
      skip = 0
    if left: raise ValueError("DART mapping does not span the requested arena slice")
    mapping = VirtMapping(parent.va_addr+offset,size,runs,aspace=parent.aspace,snooped=parent.snooped,uncached=parent.uncached)
    meta = type(self.backing.meta)(mapping,True,runs[0][0])
    meta.arena_shard = self
    view = self.backing.view.view(offset,size,'B')
    self.last = (offset,size,meta,view)
    return meta,view

class HostArena:
  def __init__(self, iface, shard_bytes, max_shards=4):
    self.iface, self.shard_bytes, self.max_shards = iface, shard_bytes, max_shards
    self.shards, self.active = [], {}
    self.lock = threading.RLock()

  def allocate(self, size, zero=False):
    """Return a fresh lease on already mapped storage, or None if a dedicated mapping is needed."""
    size = round_up(size, mmap.PAGESIZE)
    if size <= 0: raise ValueError("Empty arena allocation")
    if size > self.shard_bytes: return None
    with self.lock:
      for shard in self.shards:
        if (offset := shard.reserve(size)) is not None: break
      else:
        if len(self.shards) >= self.max_shards: return None
        from tinygrad.runtime.support.tinygpu_transport import RPCError
        try: backing = self.iface.alloc(self.shard_bytes, host=True, arena=False)
        except (RPCError,MemoryError):
          # A fragmented v1 machine may support the smaller caller allocation but not a whole slab.
          self.max_shards = len(self.shards)
          return None
        shard = _Shard(backing)
        self.shards.append(shard)
        offset = shard.reserve(size)
      try:
        meta, view = shard.template(offset,size)
        buf = HCQBuffer(meta.mapping.va_addr,size,meta=meta,view=view,owner=self.iface.dev)
        if zero: ctypes.memset(view.addr,0,size)
        self.active[buf.va_addr] = buf
        return buf
      except BaseException:
        shard.put(offset,size)
        raise

  def release(self, buf):
    with self.lock:
      if self.active.get(buf.va_addr) is not buf: raise ValueError("Foreign, offset, or stale arena lease")
      self.active.pop(buf.va_addr)
      shard = buf.meta.arena_shard
      shard.put(buf.va_addr-shard.backing.va_addr,buf.size)

  def location(self, buf):
    shard = buf.meta.arena_shard
    if self.active.get(buf.base.va_addr) is not buf.base: raise ValueError("Arena lease has expired")
    return shard.backing, buf.va_addr-shard.backing.va_addr

  def metal(self, buf, lib):
    with self.lock:
      backing, offset = self.location(buf)
      shard = buf.meta.arena_shard
      if not shard.metal_owner:
        owner = lib.tg_metal_wrap(backing.view.addr, backing.size)
        if not owner: raise MemoryError("Metal could not wrap the DART arena")
        shard.metal_owner, shard.metal_lib = owner, lib
      return shard.metal_owner, offset

  def finish(self):
    """AMD queues are stopped, Metal users have completed their commands, and the session is ending."""
    for shard in self.shards:
      if shard.metal_owner:
        shard.metal_lib.tg_metal_destroy(shard.metal_owner)
        shard.metal_owner = None
    # The session owns the backing mmap handles. Its normal finish retires DART once for all slabs.
