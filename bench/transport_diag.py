"""Count Python socket calls made by installed/v2 TinyGPU paths. The guarded runner owns the device."""
import collections
import contextlib
import os
import statistics
import time


class CountingSocket:
    """Forward the original socket unchanged, incrementing counters only for completed I/O calls."""
    def __init__(self, sock):
        self.sock = sock
        self.calls = collections.Counter()

    def __getattr__(self, name):
        func = getattr(self.sock, name)
        if name not in {'send', 'sendall', 'sendmsg', 'recv', 'recvmsg', 'recv_into', 'recvmsg_into'}:
            return func
        def count(*args, **kwargs):
            result = func(*args, **kwargs)
            self.calls[name] += 1
            return result
        return count


@contextlib.contextmanager
def count_socket(pci):
    # The v1 fallback and session helpers can hold two aliases to one stream.
    session = pci.session
    with session.lock:
        original, original_pci = session.sock, pci.sock
        if original is not original_pci:
            raise RuntimeError("Unexpected TinyGPU socket ownership")
        counted = CountingSocket(original)
        session.sock = pci.sock = counted
    try:
        yield counted.calls
    finally:
        with session.lock:
            session.sock, pci.sock = original, original_pci


def _calls(pci, fn):
    with count_socket(pci) as counts:
        fn()
    return {"send_calls": sum(v for k, v in counts.items() if k.startswith("send")),
            "receive_calls": sum(v for k, v in counts.items() if k.startswith("recv")),
            "methods": dict(counts)}


def _timing(fn, iterations=127):
    samples = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1000)
    samples.sort()
    return {"p50_us": statistics.median(samples), "p95_us": samples[(95*iterations-1)//100],
            "iterations": iterations}


def _graph(dev, pci):
    from tinygrad import Tensor, TinyJit, dtypes
    from tinygrad.engine.realize import graph_cache

    def four_dispatches(x):
        for _ in range(4):
            x = (x+1).realize()
        return x

    x = Tensor(list(range(64)), device=dev.device, dtype=dtypes.int32).realize()
    replay = TinyJit(four_dispatches)
    for _ in range(3): replay(x)
    dev.synchronize()
    runners = [graph_cache[c.src[0]] for c in replay.captured.linear.src if c.src[0] in graph_cache]
    with count_socket(pci) as counts:
        result = replay(x)
    sends = sum(v for k, v in counts.items() if k.startswith("send"))
    sync = _calls(pci, dev.synchronize)
    if result.tolist() != [v+4 for v in range(64)]:
        raise RuntimeError("Incorrect graph replay result")
    return {"runner_types": [type(r).__name__ for r in runners],
            "graph_dispatch_counts": [len(r.calls) for r in runners],
            "replay_only": {"send_calls": sends, "methods": dict(counts)},
            "subsequent_synchronize": sync, "verified": True}


def run(dev):
    if os.getenv('TINYGPU_HARDWARE_GUARDED') != '1': raise RuntimeError("Run through the guarded hardware launcher")
    from tinygrad.runtime.autogen.am import am
    pci = dev.iface.pci_dev
    ih = dev.iface.dev_impl.ih
    impl = dev.iface.dev_impl
    if dev.arch != 'gfx1201' or not hasattr(pci, 'session'): raise ValueError("TinyGPU gfx1201 required")
    dev.synchronize()
    ih.interrupt_handler()
    if impl.is_err_state: raise RuntimeError("Device reported an interrupt fault")
    report = {
        "arch": dev.arch, "compute_queue": "AQL" if dev.is_aql else "PM4",
        "ip_versions": {"gc": impl.ip_ver[am.GC_HWIP], "sdma": impl.ip_ver[am.SDMA0_HWIP], "osssys": impl.ip_ver[am.OSSSYS_HWIP]},
        "protocol_flags": pci.session.flags, "shared_ring": pci.session.ring is not None,
        "ih_fast_path": ih.local_ih, "ih_host_wptr_programmed": ih.host_wptr is not None,
        "ih_writeback_observed": ih.host_wptr is not None and ih.host_wptr[0] != 0xffffffff,
        "health_interval_us": ih.health_ns // 1000, "hdp_flush_bar_offset": dev.compute_queue.flush_bar_offset,
        "compute_hardware_notification": "HDP flush followed by BAR2 doorbell",
        "measurement": "Python socket method calls; elapsed samples taken separately with the proxy removed",
    }
    report["ih_drain_no_epoch"] = {"socket": _calls(pci, ih.drain), "timing": _timing(ih.drain)}
    dev.synchronize()
    # No queue submissions change the timeline between these calls.
    report["same_epoch_synchronize"] = {"epoch": dev.timeline_value,
        "socket": _calls(pci, dev.synchronize), "timing": _timing(dev.synchronize)}
    report["forced_ih_and_ras_check"] = _calls(pci, ih.interrupt_handler)
    if not dev.is_aql:
        nop = dev.hw_compute_queue_t()
        nop.pkt3(dev.pm4.PACKET3_NOP, 0)
        report["one_real_pm4_nop_publish"] = _calls(pci, lambda: nop.submit(dev))
        # Empty submit has no new PM4 packets to notify. Count and label independently.
        empty = dev.hw_compute_queue_t()
        report["zero_packet_submit"] = _calls(pci, lambda: empty.submit(dev))
        final = dev.hw_compute_queue_t().signal(dev.timeline_signal, dev.next_timeline())
        report["fence_publication_after_nop"] = _calls(pci, lambda: final.submit(dev))
        report["new_epoch_synchronize"] = _calls(pci, dev.synchronize)
    report["graph"] = _graph(dev, pci)
    return report
