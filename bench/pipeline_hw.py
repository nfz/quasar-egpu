"""Verify every byte across both GPUs, outside the timed interval."""
import ctypes as C
from contextlib import ExitStack
import statistics
import time

def benchmark(dev):
  from metal_pipeline import MetalRoundTrip,peer_blit
  size,blocks = 64<<20,8
  metrics = {"block_bytes":size,"blocks":blocks,"timing":"run entry AMD synchronization, Metal ingress through final Metal egress completion; initialization/verification excluded"}
  for label,depth,compute in (("serial_sdma",1,False),("double_sdma",2,False),("serial_sdma_compute",1,True),("double_sdma_compute",2,True)):
    with ExitStack() as peers, MetalRoundTrip(dev,size,depth,compute) as pipe:
      scratch = pipe.slots[0].ingress
      def private():
        ptr = scratch.lib.tg_metal_private(scratch.owner,size*blocks)
        if not ptr: raise MemoryError("Metal private buffer")
        peers.callback(scratch.lib.tg_metal_private_destroy,ptr)
        return ptr
      source,dest = private(),private()
      addr = scratch.buf.cpu_view().addr
      def pattern(i,trial):
        tag = (19 + i*17 + trial*23) % 251
        return bytes(((j*37 + tag)%256) for j in range(256))*(size//256)
      samples = []
      for trial in range(4):
        for i in range(blocks):
          C.memmove(addr,pattern(i,trial),size)
          peer_blit(scratch,source,False,i*size).wait()
          C.memset(addr,0,size)
          peer_blit(scratch,dest,False,i*size).wait()
        t = time.perf_counter_ns()
        pipe.run(source,dest,blocks)
        elapsed = time.perf_counter_ns()-t
        if trial: samples.append(elapsed)
        for i in range(blocks):
          C.memset(addr,0,size)
          peer_blit(scratch,dest,True,i*size).wait()
          if C.string_at(addr,size) != pattern(i,trial): raise ValueError(f"{label} round={trial} block={i} byte mismatch")
      useful = blocks*size/statistics.median(samples)
      metrics[label] = {"samples_ms":[v/1e6 for v in samples],"useful_GB_s":useful,"both_directions_GB_s":2*useful,
                        "verified_bytes":size*blocks*4}
  return metrics
