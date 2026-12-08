#!/usr/bin/env python3
"""Run via the project's guarded hardware launcher. Never chooses a server or installs an app."""
import argparse
import contextlib
import ctypes as C
import json
import mmap
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
from tinygpu_overlay import activate as load_overlay

def stats(ns, n):
  ns = sorted(ns)
  median = statistics.median(ns)
  return dict(bytes=n, n=len(ns), us_p50=median/1e3, us_p95=ns[(95*len(ns)-1)//100]/1e3,
              GB_s_median=n/median, GB_s_peak=n/ns[0], samples_us=[x/1e3 for x in ns])

def sdma(dev, dst, src, n):
  queue = dev.hw_copy_queue_t().wait(dev.timeline_signal, dev.timeline_value-1)
  queue.copy(dst, src, n).signal(dev.timeline_signal, dev.next_timeline()).submit(dev)
  dev.synchronize()

def transfers(dev, n, iterations):
  from metal_dma import MetalDMA
  pci = dev.iface.pci_dev
  # Measure the wire protocol and DART prepare, separately from GPU page table construction.
  start = time.perf_counter_ns()
  mm, segments, handle = pci.session.allocate(n, False)
  map_us = (time.perf_counter_ns()-start)/1e3
  try: pci.session.release(handle)
  finally: mm.close()
  result = {'cold_shm_map_us':map_us, 'dma_segments':len(segments)}
  with contextlib.ExitStack() as stack:
    start = time.perf_counter_ns()
    alias = stack.enter_context(MetalDMA(dev,n))
    result['host_gpu_ptes_and_mtlbuffer_us'] = (time.perf_counter_ns()-start)/1e3
    host = alias.buf
    gpu = dev.iface.alloc(n, force_devmem=True)
    stack.callback(dev.iface.free, gpu)
    scratch = stack.enter_context(mmap.mmap(-1, host.size))
    scratch_addr = C.addressof(C.c_ubyte.from_buffer(scratch))
    stage = alias.lib.tg_metal_wrap(scratch_addr, host.size)
    if not stage: raise RuntimeError("Failed to create the baseline staging MTLBuffer")
    stack.callback(alias.lib.tg_metal_destroy, stage)
    stack.callback(dev.synchronize)

    def metal_fill(owner, value):
      if rc := alias.lib.tg_metal_fill_private_range(owner,value,alias.offset if owner == alias.owner else 0,n): raise OSError(rc, "Metal fill")
    def metal_copy(owner, to_shared):
      if rc := alias.lib.tg_metal_copy_range(owner,to_shared,alias.offset if owner == alias.owner else 0,n): raise OSError(rc, "Metal blit")
    addr = host.cpu_view().addr
    for name in ('sdma_h2d','sdma_d2h','metal_to_amd_staged','metal_to_amd_shared','amd_to_metal_staged','amd_to_metal_shared'):
      samples = []
      staged = name.endswith('staged')
      owner = stage if staged else alias.owner
      metal_addr = scratch_addr if staged else addr
      h2d = name in ('sdma_h2d','metal_to_amd_staged','metal_to_amd_shared')
      metal = not name.startswith('sdma')
      for i in range(iterations+1):
        value = (37+i*53) % 253 + 1
        if h2d and metal:
          metal_fill(owner, value)
          C.memset(addr, 0, n)
        else: C.memset(addr, value, n)
        if not h2d:
          sdma(dev, gpu, host, n)
          C.memset(addr, 0, n)
          if metal: metal_fill(owner, 0)
        start = time.perf_counter_ns()
        if h2d:
          if metal:
            metal_copy(owner, True)
            if staged: C.memmove(addr, metal_addr, n)
          sdma(dev, gpu, host, n)
        else:
          sdma(dev, host, gpu, n)
          if metal:
            if staged: C.memmove(metal_addr, addr, n)
            metal_copy(owner, False)
        elapsed = time.perf_counter_ns()-start
        if h2d:
          C.memset(addr, 0, n)
          sdma(dev, host, gpu, n)
        if not h2d and metal:
          C.memset(metal_addr, 0, n)
          metal_copy(owner, True)
        check = metal_addr if not h2d and metal else addr
        if C.string_at(check,n) != bytes([value])*n: raise ValueError(f"{name}: payload mismatch at sample {i}")
        if i: samples.append(elapsed)
      result[name] = stats(samples,n)
  return result

def shared_only(n, iterations):
  from tinygrad.runtime.support.system import APLRemotePCIDevice
  from tinygrad.runtime.support.hcq import FileIOInterface
  from metal_dma import library
  from mmio import _upstream_device, timed

  pci = APLRemotePCIDevice('AM','usb4')
  try:
    old = _upstream_device(pci)
    original_cls = sys.modules[old.__class__.__module__].APLRemotePCIDevice
    result = {'endpoint':'installed server, no AMD queues', 'host_page':mmap.PAGESIZE, 'caps':pci.session.flags}
    # Configuration-space vendor/device IDs and the known VF identifier are read-only diagnostics.
    vdid = pci.read_config(0,4)
    result['config_vendor_device'] = hex(vdid)
    result['link'] = os.environ.get('TINYGPU_PCI_LINK', 'unknown')
    if result['link'] != 'Link up': result['mmio_read_status'] = 'PCIe link is not up'
    elif vdid & 0xffff != 0x1002 or vdid >> 16 != 0x7551: result['mmio_read_status'] = 'Expected AMD R9700 PCI identity unavailable'
    else:
      from tinygrad.runtime.autogen.am import am
      offset = 4 * am.mmRCC_IOV_FUNC_IDENTIFIER
      pci.bar_info(5)
      word = pci._bulk_read(6,5,offset,4)
      result['vf_identifier'] = hex(int.from_bytes(word,'little'))
      if word != bytes.fromhex('ffffffff'):
        result['bar5_identifier_read4'] = {label:timed(lambda: d._bulk_read(6,5,offset,4),max(50,iterations))
                                           for label,d in [('original',old),('optimized',pci)]}
      else: result['mmio_read_status'] = 'all-ones register; RTT omitted'
    lib = library()
    for size in (mmap.PAGESIZE,n):
      timings = {}
      samples_us = {'original':[], 'optimized':[]}
      # Both timed APIs return an MMIOInterface and a materialized 4KiB AMD-page list.
      # Keep all mappings live until the sequence ends so v1 whole-allocation reuse cannot enter.
      with contextlib.ExitStack() as held:
        for i in range(5):
          for label in (('original','optimized') if i%2 == 0 else ('optimized','original')):
            start = time.perf_counter_ns()
            if label == 'original': view,pages = original_cls.alloc_sysmem(old,size)
            else: view,pages = pci.alloc_sysmem(size)
            samples_us[label].append((time.perf_counter_ns()-start)/1e3)
            if label == 'original': held.callback(FileIOInterface.munmap,view.addr,size)
            else: held.callback(pci.release_sysmem,view)
            if len(pages) != size//4096: raise ValueError("Unexpected AMD GPU page count")
      for label, times in samples_us.items():
        timings[label+'_cold_map'] = dict(n=len(times), us_p50=statistics.median(times), samples_us=times)
      mm, segments, handle = pci.session.allocate(size,False)
      try:
        addr = C.addressof(C.c_ubyte.from_buffer(mm))
        metal = lib.tg_metal_wrap(addr, size)
        if not metal: raise MemoryError("Metal refused TinyGPU shared pages")
        try:
          timings['segments'] = len(segments)
          for direction in ('private_to_shared','shared_to_private'):
            samples = []
            for i in range(iterations+1):
              value = (41+i*41)%253+1
              forward = direction=='private_to_shared'
              if lib.tg_metal_fill_private(metal,value if forward else 0): raise IOError("Metal fill failed")
              C.memset(addr,0 if forward else value,size)
              start = time.perf_counter_ns()
              if lib.tg_metal_copy(metal,forward): raise IOError("Metal blit failed")
              elapsed = time.perf_counter_ns()-start
              if not forward:
                C.memset(addr,0,size)
                if lib.tg_metal_copy(metal,True): raise IOError("Metal verification readback failed")
              if mm[:] != bytes([value])*size: raise ValueError(f"{direction}: Metal blit payload mismatch")
              if i: samples.append(elapsed)
            timings[direction] = stats(samples,size)
        finally: lib.tg_metal_destroy(metal)
      finally:
        try: pci.session.release(handle)
        finally: mm.close()
      result[str(size)] = timings
    return result
  finally: pci.close()

def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--socket', required=True)
  p.add_argument('--size-mib', type=int, default=8)
  p.add_argument('--iterations', type=int, default=9)
  p.add_argument('--mmio-size-mib',type=int,default=1,choices=range(1,65),metavar='1..64')
  p.add_argument('--skip-mmio', action='store_true')
  p.add_argument('--shared-only', action='store_true',help='Measure DART shared allocation + Metal without starting AMD queues or writing BARs')
  p.add_argument('--output', type=Path)
  args = p.parse_args()
  if not 1 <= args.iterations <= 1000 or not 1 <= args.size_mib <= 64: p.error("iterations must be 1..1000 and size-mib 1..64")
  if os.getenv('TINYGPU_BENCH_GUARDED') != '1': p.error("Use the guarded caffeinate hardware launcher")
  if not Path(args.socket).is_absolute() or not Path(args.socket).is_socket(): p.error("Pass the live server's absolute Unix socket")
  if args.output and not args.output.resolve().is_relative_to(ROOT): p.error("Output must be inside the project")
  os.environ.update(APL_REMOTE_SOCK=args.socket, DEV='PCI+AMD')
  if os.getenv('REMOTE'): p.error("REMOTE selects a different device path")
  if args.shared_only: os.environ.pop('TINYGPU_REQUIRE_RW_DMA',None)
  else: os.environ['TINYGPU_REQUIRE_RW_DMA'] = '1'
  load_overlay()
  if args.shared_only:
    result = shared_only(args.size_mib << 20,args.iterations)
    payload = json.dumps(result,indent=2)
    if args.output: args.output.write_text(payload+'\n')
    else: print(payload)
    return
  from tinygrad import Device
  dev = Device['AMD']
  if dev.arch != 'gfx1201' or not dev.has_sdma_queue: raise RuntimeError(f"Expected gfx1201 and an SDMA queue, got {dev.arch}")
  pci = dev.iface.pci_dev
  result = dict(arch=dev.arch, host_page=mmap.PAGESIZE, protocol_caps=pci.session.flags, ring=bool(pci.session.ring), iterations=args.iterations)
  def save():
    payload = json.dumps(result, indent=2)
    if args.output:
      tmp = args.output.with_suffix('.tmp')
      tmp.write_text(payload+'\n')
      tmp.replace(args.output)
    else: print(payload, flush=True)
  n = args.size_mib << 20
  if not args.skip_mmio:
    from mmio import measure_mmio
    def checkpoint(rows):
      result['mmio_verified_rows'] = rows
      save()
    result['mmio'] = measure_mmio(dev, min(n,args.mmio_size_mib<<20), args.iterations,checkpoint)
    result.pop('mmio_verified_rows',None)
    save()
  for nbytes in (mmap.PAGESIZE, n):
    result[f'transfer_{nbytes}'] = transfers(dev,nbytes,args.iterations)
    save()

if __name__ == '__main__': main()
