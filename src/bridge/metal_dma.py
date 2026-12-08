"""A zero-copy AMD allocation with a borrowed MTLBuffer and byte offset into its persistent backing."""
import ctypes as C
import functools
import os
from pathlib import Path

@functools.lru_cache(maxsize=1)
def library():
  lib = C.CDLL(os.getenv('TINYGPU_METAL_LIB', str(Path(__file__).resolve().parents[2]/'build/libtinygpu_metal.dylib')))
  for name, args, ret in [
      ("wait",[C.c_void_p],C.c_int), ("private",[C.c_void_p,C.c_size_t],C.c_void_p),
      ("private_destroy",[C.c_void_p],None),
      ("peer_blit",[C.c_void_p,C.c_void_p,C.c_int,C.c_size_t,C.c_size_t,C.c_size_t,C.POINTER(C.c_void_p)],C.c_int),
      ("wrap", [C.c_void_p, C.c_size_t], C.c_void_p), ("destroy", [C.c_void_p], None),
      ("buffer", [C.c_void_p], C.c_void_p), ("copy", [C.c_void_p, C.c_int], C.c_int),
      ("fill_private", [C.c_void_p, C.c_ubyte], C.c_int),
      ("copy_range", [C.c_void_p,C.c_int,C.c_size_t,C.c_size_t], C.c_int),
      ("fill_private_range", [C.c_void_p,C.c_ubyte,C.c_size_t,C.c_size_t], C.c_int)]:
    fn = getattr(lib, 'tg_metal_'+name)
    fn.argtypes, fn.restype = args, ret
  return lib

class MetalDMA:
  """External Metal work on this range must complete before close(). Use (mtlbuffer, offset, size) as a binding."""
  def __init__(self, dev, size):
    dev.iface.pci_dev.session.require_hardware_rw_dma()
    self.dev, self.lib = dev, library()
    self.buf = dev.iface.alloc(size, host=True)
    self.shared_owner = hasattr(self.buf.meta,'arena_shard')
    try:
      if self.shared_owner:
        self.owner,self.offset = dev.iface.host_arena.metal(self.buf,self.lib)
      else:
        self.owner,self.offset = self.lib.tg_metal_wrap(self.buf.cpu_view().addr,self.buf.size),0
        if not self.owner: raise MemoryError("Metal could not wrap the AMD shared allocation")
      self.size = size
    except BaseException:
      dev.iface.free(self.buf)
      raise
  @property
  def mtlbuffer(self): return self.lib.tg_metal_buffer(self.owner)
  def blit(self, to_shared):
    if rc := self.lib.tg_metal_copy_range(self.owner,int(to_shared),self.offset,self.size): raise OSError(rc,"Metal blit failed")
  def fill_private(self, value):
    if rc := self.lib.tg_metal_fill_private_range(self.owner,value,self.offset,self.size): raise OSError(rc,"Metal fill failed")
  def close(self):
    if self.owner:
      self.dev.allocator.host_access_sync(self.buf)
      if not self.shared_owner: self.lib.tg_metal_destroy(self.owner)
      self.owner = None
      self.dev.iface.free(self.buf)
  def __enter__(self): return self
  def __exit__(self, *exc): self.close()
