"""Correctness checks for a guarded, already-open R9700. All operations use session-owned storage."""
def verify(dev):
  from tinygrad import Tensor, dtypes
  from tinygrad.helpers import GlobalCounters
  from tinygrad.runtime.support.memory import AddrSpace
  allocator = dev.allocator
  result = {}
  for n in (4,4096,65536):
    src = Tensor.empty(n, dtype=dtypes.uint8, device=dev.device).realize()
    raw = src.uop.buffer.ensure_allocated()._buf
    pattern = bytearray(((13*i+7) & 255) for i in range(n))
    allocator._copyin(raw,memoryview(pattern))
    # Exercise offset views, including an unaligned byte slice that shares its base GPU timeline.
    offset, count = n//4-1 if n>4 else 1, n//2
    patch = bytes([0x9d])*count
    allocator._copyin(raw.offset(offset,count),memoryview(patch))
    pattern[offset:offset+count] = patch
    before = GlobalCounters.kernel_count
    out = ((src ^ 0x5a) + 3).contiguous().realize()
    launches = GlobalCounters.kernel_count-before
    if launches < 1: raise AssertionError("Expected an AMD compute kernel")
    output = out.uop.buffer.ensure_allocated()._buf
    data = bytearray(n)
    # Omit a manual synchronize so the allocator has to honor the kernel's own completion timeline.
    allocator._copyout(memoryview(data),output)
    expected = bytes((((value^0x5a)+3)&255) for value in pattern)
    if data != expected: raise AssertionError(f"CPU/AMD byte mismatch at {n} bytes")
    subset = bytearray(count)
    allocator._copyout(memoryview(subset),output.offset(offset,count))
    if subset != expected[offset:offset+count]: raise AssertionError("Offset readback mismatch")
    result[str(n)] = {"verified_bytes":n,"view_bytes":count,"compute_kernels":launches,
                      "input_space":raw.meta.mapping.aspace.name,"output_space":output.meta.mapping.aspace.name}
  vram = dev.iface.alloc(4096, force_devmem=True)
  try:
    if vram.meta.mapping.aspace is not AddrSpace.PHYS: raise AssertionError("Expected VRAM fallback")
    pattern = memoryview(bytearray((i*7%251 for i in range(4096))))
    data = memoryview(bytearray(4096))
    allocator._copyin(vram,pattern)
    allocator._copyout(data,vram)
    if data != pattern: raise AssertionError("VRAM SDMA fallback mismatch")
    result['forced_vram'] = {"space":vram.meta.mapping.aspace.name,"verified_bytes":len(data)}
  finally:
    dev.synchronize()
    dev.iface.free(vram)
  arena = getattr(dev.iface,'host_arena',None)
  if arena:
    first = dev.iface.alloc(16384,host=True)
    backing,off = arena.location(first)
    dev.iface.free(first)
    second = dev.iface.alloc(16384,host=True,zero=True)
    try:
      if arena.location(second) != (backing,off) or any(second.view.mv): raise AssertionError("Arena reuse or zeroing failed")
      result['reuse'] = {"same_gpu_va":first.va_addr==second.va_addr,"same_offset":True,"zeroed":True}
    finally: dev.iface.free(second)
  return result
