"""One completed 64 MiB SDMA transfer per sample, using an already-open, guarded device."""
import ctypes as C
import math
import random
import statistics
import time


def _measure(dev, size, warmups, samples):
  from tinygrad.runtime.support.memory import AddrSpace
  # Complementing every byte separates successive samples. The deterministic random base
  # also detects misordered pages and wrong offsets anywhere in the allocation.
  first = random.Random(14791).randbytes(size)
  patterns = (first,first.translate(bytes(range(255,-1,-1))))
  memcmp = C.CDLL(None).memcmp
  memcmp.argtypes,memcmp.restype = [C.c_void_p,C.c_char_p,C.c_size_t],C.c_int
  host = gpu = None

  def transfer(dst,src):
    # Construct the packet before the timer. The wall time covers ring publication, SDMA,
    # the timeline fence and its observation by the CPU, including the runtime's sync work.
    queue = dev.hw_copy_queue_t().wait(dev.timeline_signal,dev.timeline_value-1).copy(dst,src,size)
    queue.signal(dev.timeline_signal,dev.next_timeline())
    start = time.perf_counter_ns()
    queue.submit(dev)
    dev.synchronize()
    return time.perf_counter_ns()-start

  result = {"bytes_per_transfer":size, "warmups_per_direction":warmups, "samples_per_direction":samples,
            "timing":"submit() through synchronize() return, one fenced SDMA transfer; encode, seed and verification outside timer",
            "units":"GB/s uses decimal GB"}
  try:
    host = dev.iface.alloc(size,host=True)
    gpu = dev.iface.alloc(size,force_devmem=True)
    if host.meta.mapping.aspace is not AddrSpace.SYS or gpu.meta.mapping.aspace is not AddrSpace.PHYS:
      raise AssertionError("Expected a DART host buffer and a distinct VRAM buffer")
    addr = host.cpu_view().addr
    dev.synchronize()
    for direction in ('H2D','D2H'):
      durations = []
      for i in range(warmups+samples):
        expected, poison = patterns[i%2],patterns[1-i%2]
        if direction == 'H2D':
          C.memmove(addr,poison,size)
          transfer(gpu,host)
          C.memmove(addr,expected,size)
          elapsed = transfer(gpu,host)
          C.memmove(addr,poison,size)
          transfer(host,gpu)
        else:
          C.memmove(addr,expected,size)
          transfer(gpu,host)
          C.memmove(addr,poison,size)
          elapsed = transfer(host,gpu)
        if memcmp(addr,expected,size): raise AssertionError(f"{direction} sample {i}: full-payload verification failed")
        if i >= warmups: durations.append(elapsed)
      ordered = sorted(durations)
      median = statistics.median(durations)
      result[direction] = dict(median_GB_s=size/median,peak_GB_s=size/ordered[0],completion_us_p50=median/1000,
                               completion_us_p95=ordered[math.ceil(.95*samples)-1]/1000,completion_us_min=ordered[0]/1000,
                               samples_us=[d/1000 for d in durations],verified_bytes=size*(warmups+samples))
  finally:
    # A failed completion must not return a possibly in-use allocation to the arena.
    dev.synchronize()
    if gpu is not None: dev.iface.free(gpu)
    if host is not None: dev.iface.free(host)
  return result


def measure(dev):
  import os
  if os.getenv('TINYGPU_BENCH_GUARDED') != '1' or os.getenv('TINYGPU_PCI_LINK') != 'Link up':
    raise RuntimeError("Use the guarded hardware benchmark launcher")
  if dev.arch != 'gfx1201' or not dev.has_sdma_queue or dev.iface.pci_dev.session.flags & 4 or dev.iface.pci_dev.read_config(0,4) != 0x75511002:
    raise RuntimeError("This benchmark requires the actual R9700 1002:7551 with SDMA")
  return _measure(dev,64<<20,2,9)
