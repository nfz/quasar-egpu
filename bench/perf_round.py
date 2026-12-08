"""Real gfx1201 experiments. The parent launcher checks exclusivity and keeps the machine awake."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ns = time.perf_counter_ns


def summary(values):
    ordered = sorted(values)
    return {"p50_us": statistics.median(ordered), "p95_us": ordered[(95*len(ordered)-1)//100],
            "samples_us": values}


def measure(fn, rounds=31, per_round=1):
    for _ in range(min(3, rounds)):
        fn()
    values = []
    for _ in range(rounds):
        start = ns()
        for _ in range(per_round):
            fn()
        values.append((ns()-start)/1e3/per_round)
    return summary(values)


def micro(dev):
    from tinygrad.device import BufferSpec
    dev.synchronize()
    queue = dev.hw_compute_queue_t()
    ih = dev.iface.dev_impl.ih
    r = {"ih_drain": measure(ih.drain, per_round=10),
         "empty_submit": measure(lambda: queue.submit(dev), per_round=10),
         "empty_submit_sync": measure(lambda: (queue.submit(dev), dev.synchronize()))}
    # A separate signal on the same compute ring covers all preceding PM4 NOPs.
    noop = dev.hw_compute_queue_t()
    noop.pkt3(dev.pm4.PACKET3_NOP, 0)
    r["real_nop_publish"] = measure(lambda: noop.submit(dev),per_round=10)
    def burst(cmd):
        for _ in range(1000): cmd.submit(dev)
        dev.hw_compute_queue_t().signal(dev.timeline_signal, dev.next_timeline()).submit(dev)
        dev.synchronize()
    r["empty1000_completed"] = measure(lambda: burst(queue), 5)
    r["nop1000_completed"] = measure(lambda: burst(noop), 5)
    if hasattr(dev.iface,"submit_pm4_batch"):
        def batched():
            fence = dev.hw_compute_queue_t().signal(dev.timeline_signal,dev.next_timeline())
            dev.iface.submit_pm4_batch([noop]*1000 + [fence])
            dev.synchronize()
        r["nop1000_batched_completed"] = measure(batched, 5)
    for size in (4, 4096, 65536):
        opts = BufferSpec(nolru=True)
        b = dev.allocator.alloc(size, opts)
        pattern = memoryview(bytes((19+71*i)%251 for i in range(size)))
        out = memoryview(bytearray(size))
        try:
            dev.synchronize()
            r[f"copyin_{size}"] = measure(lambda: dev.allocator._copyin(b,pattern), per_round=4)
            dev.synchronize()
            r[f"copyout_{size}"] = measure(lambda: dev.allocator._copyout(out,b), per_round=4)
            assert out == pattern, f"copyback mismatch {size}"
        finally:
            dev.synchronize()
            dev.allocator.free(b,size,opts)
    for size,kwargs,name in [(4096,dict(force_devmem=True),"vram4k"), (64<<20,dict(host=True),"host64m")]:
        def allocate():
            b = dev.iface.alloc(size,**kwargs)
            dev.iface.free(b)
        r[name] = measure(allocate, 31, 1)
    return r


def graph(dev):
    from tinygrad import Tensor, TinyJit, dtypes
    from tinygrad.engine.realize import graph_cache
    from tinygrad.helpers import GlobalCounters
    inp = Tensor(list(range(64)), device="AMD", dtype=dtypes.int32).realize()
    def task(x):
        for _ in range(100):
            x = (x + 1).realize()
        return x
    task(inp)
    dev.synchronize()
    count = GlobalCounters.kernel_count
    out = task(inp)
    dev.synchronize()
    eager_kernels = GlobalCounters.kernel_count - count
    expected = [x+100 for x in range(64)]
    assert out.tolist() == expected and eager_kernels == 100, eager_kernels
    def eager():
        task(inp)
        dev.synchronize()
    eager_result = measure(eager, 7)
    replay = TinyJit(task)
    for _ in range(3): out = replay(inp); dev.synchronize()
    assert out.tolist() == expected
    runners = [graph_cache[c.src[0]] for c in replay.captured.linear.src if c.src[0] in graph_cache]
    kinds = [type(g).__name__ for g in runners]
    def hot():
        replay(inp)
        dev.synchronize()
    jit_result = measure(hot, 31)
    swapped = Tensor(list(reversed(range(64))),device="AMD",dtype=dtypes.int32).realize()
    assert replay(swapped).tolist() == list(reversed(expected))
    from transport_diag import count_socket
    with count_socket(dev.iface.pci_dev) as calls:
        replay(inp)
    dev.synchronize()
    return {"replay_only_socket_calls":dict(calls),"eager":eager_result,"replay":jit_result,"eager_kernel_count":eager_kernels,
            "runner_types":kinds,"captured_dispatch_counts":[len(g.calls) for g in runners],
            "changed_input_correct":True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--socket",required=True)
    p.add_argument("--variant",choices=["before","after"],required=True)
    p.add_argument("--suite",choices=["boot","micro","graph","pipeline","diagnostic","verify","sdma-ib","state","boot-profile","dma","mmio"],required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if os.getenv("TINYGPU_BENCH_GUARDED") != "1" or os.getenv("TINYGPU_PCI_LINK") != "Link up": p.error("Run through bench/run-hardware.py perf")
    if not args.output.resolve().is_relative_to(ROOT): p.error("Output must be inside the project")
    os.environ.update(DEV="PCI+AMD",APL_REMOTE_SOCK=args.socket)
    os.environ.setdefault("COMGR_PATH","/opt/homebrew/lib/libamd_comgr.dylib")
    os.environ.setdefault("COMGR_3_PATH",os.environ["COMGR_PATH"])
    root = ROOT / "build/pre100" if args.variant == "before" else ROOT
    sys.path.insert(0,str(root))
    from tinygpu_overlay import activate
    activate()
    from tinygrad import Device
    from tinygrad.runtime import ops_amd
    if args.suite == "state":
        from tinygrad.runtime.support.system import APLRemotePCIDevice
        from tinygrad.runtime.support.am.amdev import AMDev
        from tinygrad.runtime.autogen.am import am
        pci = APLRemotePCIDevice("AM","usb4")
        try:
            a = AMDev.__new__(AMDev)
            a.pci_dev,a.devfmt,a.mmio,a.vram = pci,"probe",pci.map_bar(5,fmt="I"),pci.map_bar(0)
            a.vf_rlc_gated,a.is_vf,a._tinygpu_optim = [],False,False
            header = {"pci_id":hex(pci.read_config(0,4)),"vf_identifier":hex(a.mmio[am.mmRCC_IOV_FUNC_IDENTIFIER]),
                      "BAR0_bytes":a.vram.nbytes,"reported_MiB":a.mmio[0xde3],"BAR5_bytes":a.mmio.nbytes}
            args.output.write_text(json.dumps(header,indent=2)+"\n")
            if header["vf_identifier"] == "0xffffffff" or int(header["vf_identifier"],16) & 1: return
            cap = pci.read_config(0x34,1)
            visited = set()
            while 0x40 <= cap <= 0xfc and cap not in visited:
                visited.add(cap)
                if pci.read_config(cap,1) == 0x10:
                    header["pcie_flr_supported"] = bool(pci.read_config(cap+4,4) & (1<<28))
                    break
                cap = pci.read_config(cap+1,1)
            if a.vram.nbytes < (header["reported_MiB"]<<20):
                from tinygrad.runtime.support.am.tinygpu_boot import BootCache,attachment
                import base64,hashlib
                cache = BootCache(attachment())
                raw = base64.b64decode(cache.data.get("discovery",""),validate=True)
                if not cache.valid_blob(raw) or cache.data.get("signature") != [a.Version, header["reported_MiB"]<<20] or hashlib.sha256(raw).hexdigest()!=cache.data.get("digest"): return
                header["live_discovery_prefix"] = a._read_vram((header["reported_MiB"]<<20)-(64<<10),60).hex()
                header["attached_discovery_prefix"] = raw[:60].hex()
                a._read_vram = lambda off,n: raw if n==len(raw) and off==(header["reported_MiB"]<<20)-(64<<10) else None
            a._run_discovery()
            a._build_regs()
            registers = {}
            for name in ["regSCRATCH_REG6","regSCRATCH_REG7","regGCVM_INVALIDATE_ENG17_ACK","regMMVM_INVALIDATE_ENG17_ACK",
                         "regGCVM_L2_PROTECTION_FAULT_STATUS_LO32","regMMVM_L2_PROTECTION_FAULT_STATUS_LO32"]:
                r = a.reg(name)
                if not 0 <= r.addr[0] < len(a.mmio): raise ValueError(f"Indirect probe {name}")
                registers[name] = a.mmio[r.addr[0]]
            args.output.write_text(json.dumps({**header,"registers":registers,"boot_version":a.Version},indent=2)+"\n")
        finally: pci.close()
        return
    phases = []
    if args.suite == "boot-profile":
        import cProfile
        profile = cProfile.Profile()
        from tinygrad.runtime.support.am import amdev,ip
        import functools
        def instrument(cls,name):
            original = getattr(cls,name)
            @functools.wraps(original)
            def timed(self,*a,**kw):
                start = ns()
                try: return original(self,*a,**kw)
                finally: phases.append([cls.__name__+"."+name,(ns()-start)/1e6])
            setattr(cls,name,timed)
        for cls,names in [(amdev.AMDev,("_run_discovery","_build_regs","init_sw")), (ip.AM_GFX,("_enable_mec","init_hw")),
                          (ip.AM_SDMA,("init_hw",)), (ip.AM_SMU,("set_clocks",))]:
            for name in names: instrument(cls,name)
    if args.suite == "boot-profile": profile.enable()
    start = ns()
    dev = Device["AMD"]
    elapsed = (ns()-start)/1e6
    if args.suite == "boot-profile": profile.disable()
    if dev.arch != "gfx1201" or dev.iface.pci_dev.read_config(0,4) != 0x75511002: raise RuntimeError("Expected R9700")
    result = {"variant":args.variant, "suite":args.suite, "arch":dev.arch,"boot_ms":elapsed,
              "partial_boot":bool(dev.iface.dev_impl.partial_boot),"protocol_caps":dev.iface.pci_dev.session.flags,
              "staging_ms":getattr(dev.allocator,"staging_setup_ns",0)/1e6 if hasattr(dev.allocator,"staging_setup_ns") else None,
              "module":str(ops_amd.__file__), "runtime_settings":{k:v for k,v in os.environ.items() if k.startswith("TINYGPU_")}}
    if args.suite in ("boot","boot-profile"):
        result["short_mec_delay_used"] = bool(getattr(dev.iface.dev_impl.gfx,"fast_mec_delay_used",False))
        backing = getattr(dev.allocator,"copy_backing",None)
        if backing is not None:
            buffers = dev.allocator.b
            result["staging_layout"] = {"backing_bytes":backing.size,"slices":len(buffers),"slice_bytes":buffers[0].size,
                "one_backing":all(b.base is backing and b.va_addr == backing.va_addr+i*(2<<20) for i,b in enumerate(buffers))}
            if not result["staging_layout"]["one_backing"]: raise RuntimeError("Inconsistent staging layout")
        goal = dev.next_timeline()
        q = dev.hw_compute_queue_t()
        q.pkt3(dev.pm4.PACKET3_NOP,0)
        q.signal(dev.timeline_signal,goal).submit(dev)
        dev.synchronize()
        result["first_pm4_fence"] = {"requested":goal,"observed":dev.timeline_signal.value,"ready_ms":(ns()-start)/1e6}
        if dev.timeline_signal.value < goal: raise RuntimeError("MEC completion fence mismatch")
    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2)+"\n")
        tmp.replace(args.output)
    save()
    if phases:
        import pstats
        result["phases_ms_inclusive"] = phases
        stats = sorted(pstats.Stats(profile).stats.items(),key=lambda kv:-kv[1][3])
        result["profile_cumulative_ms"] = [[name[2],name[0].rsplit("/",1)[-1],name[1],v[1],v[3]*1000,v[2]*1000]
                                           for name,v in stats[:60]]
    if args.suite == "micro": result["metrics"] = micro(dev)
    elif args.suite == "graph": result["metrics"] = graph(dev)
    elif args.suite == "dma":
        from dma_bw_hw import measure as dma_bandwidth
        result["metrics"] = dma_bandwidth(dev)
    elif args.suite == "mmio":
        from mmio import measure_mmio
        def checkpoint(rows):
            result["verified_rows"] = rows
            save()
        result["metrics"] = measure_mmio(dev,1<<20,3,checkpoint)
        result.pop("verified_rows",None)
    elif args.suite == "pipeline":
        from pipeline_hw import benchmark
        result["metrics"] = benchmark(dev)
    elif args.suite == "verify":
        from allocator_verify import verify
        result["metrics"] = verify(dev)
    elif args.suite == "sdma-ib":
        from sdma_ib_hw import verify_bound_copy
        result["metrics"] = verify_bound_copy(dev)
    elif args.suite == "diagnostic":
        from transport_diag import run
        result["metrics"] = run(dev)
    dev.synchronize()
    save()


if __name__ == "__main__": main()
