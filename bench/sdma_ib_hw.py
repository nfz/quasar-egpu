"""Verify real SDMA indirect execution, source and destination VA rebinding, and completion."""
def verify_bound_copy(dev):
  from tinygrad import dtypes
  from tinygrad.uop.ops import UOp
  from tinygrad.runtime.support.hcq import HCQBuffer
  from tinygrad.runtime.support.memory import AddrSpace
  n, allocations, q = 65536, [], None
  try:
    for _ in range(4): allocations.append(dev.iface.alloc(n,host=True))
    allocations.append(dev.iface.alloc(n,force_devmem=True))
    a,b,out_a,out_b,vram = allocations
    if vram.meta.mapping.aspace is not AddrSpace.PHYS: raise RuntimeError("Expected a private VRAM test allocation")
    x = UOp.variable('ib_source_addr',0,(1<<64)-1,dtypes.uint64)
    y = UOp.variable('ib_dest_addr',0,(1<<64)-1,dtypes.uint64)
    t = UOp.variable('ib_timeline_value',1,(1<<31)-1,dtypes.uint32)
    q = dev.hw_copy_queue_t()
    q.wait(dev.timeline_signal,t-1).copy(vram,HCQBuffer(x,n),n).copy(HCQBuffer(y,n),vram,n).signal(dev.timeline_signal,t)
    q.bind(dev)
    if q.binded_device is not dev or q._ib_done is None: raise AssertionError("This suite requires AMD_SDMA_BIND=1 on gfx1201")
    before = dev.sdma_queue(0).put_value
    targets = [bytes(((j*29+i*17)&255) for j in range(n)) for i in (1,2)]
    for src,dst,data in zip((a,b),(out_a,out_b),targets):
      src.view.mv[:n] = data
      dst.view.mv[:n] = bytes([0xa9])*n
      q.submit(dev,{x.expr:src.va_addr,y.expr:dst.va_addr,t.expr:dev.next_timeline()})
    # No manual host wait between submissions: the second argument patch must wait for the first IB.
    dev.synchronize()
    for dst,wanted in zip((out_a,out_b),targets):
      if dst.view.mv[:n] != wanted: raise AssertionError("SDMA IB rebinding/round-trip mismatch")
    return {"mode":"SDMA INDIRECT","bytes_per_direction_per_replay":n,"replays":2,"separate_source_and_destinations":True,
            "immutable_ib_va":True,"indirect_packet_dw":len(q.indirect_cmd),"ib_dwords":len(q._q),
            "bound_arg_word_count":len(q.q_sints),"total_ring_bytes":dev.sdma_queue(0).put_value-before,
            "completed_private_fence":q._ib_done.value, "full_byte_comparison":True}
  finally:
    if q is not None: q.close()
    dev.synchronize()
    for buf in reversed(allocations): dev.iface.free(buf)
