"""Move distinct Metal private regions through AMD VRAM using owned shared staging slots."""
import ctypes as C
from contextlib import ExitStack
from dataclasses import dataclass
from metal_dma import MetalDMA, library

class Ticket:
  def __init__(self, ticket): self.ticket = ticket
  def wait(self):
    if self.ticket:
      owned,self.ticket = self.ticket,None
      if rc := library().tg_metal_wait(owned): raise OSError(rc,"Metal command buffer failed")

def peer_blit(alias, peer, to_shared, peer_offset):
  ticket = C.c_void_p()
  rc = alias.lib.tg_metal_peer_blit(alias.owner, peer, int(to_shared), alias.offset, peer_offset, alias.size, C.byref(ticket))
  if rc: raise OSError(rc,"Metal peer blit")
  return Ticket(ticket)

@dataclass
class Slot:
  ingress: MetalDMA
  egress: MetalDMA
  vram: object
  args: object = None
  seq: int = 0
  index: int = 0
  input_ticket: Ticket | None = None
  output_ticket: Ticket | None = None

class MetalRoundTrip:
  """Exclusive AMD submission scope. Call run with disjoint, sufficiently large Metal buffers on the same device."""
  def __init__(self, dev, size, depth=2, compute_return=False):
    if depth < 1 or size <= 0: raise ValueError("Positive depth and block size required")
    if compute_return and size % 4096: raise ValueError("Compute return requires 4 KiB-aligned block size")
    self.dev,self.size,self.slots,self.stack = dev,size,[],ExitStack()
    self.compute_return,self.seq,self.program = compute_return,0,None
    self.upload_pending = 0
    self.closed = self.failed = False
    dev.synchronize()
    self.upload,self.complete = dev.new_signal(),dev.new_signal()
    try:
      if compute_return:
        from tinygrad.device import TinyELF
        from tinygrad.runtime.support.compiler_amd import compile_hip
        source = """typedef unsigned int u4 __attribute__((ext_vector_type(4)));
        extern "C" __attribute__((global)) void stream_return(u4 *out, const u4 *in) {
          unsigned int i = __builtin_amdgcn_workgroup_id_x()*256 + __builtin_amdgcn_workitem_id_x();
          out[i] = in[i];
        }"""
        self.program = dev.runtime(TinyELF(lib=compile_hip(source,dev.arch),name="stream_return",target=dev.renderer.target,signature=()))
      for _ in range(depth):
        src = self.stack.enter_context(MetalDMA(dev,size))
        dst = self.stack.enter_context(MetalDMA(dev,size))
        buf = dev.iface.alloc(size,force_devmem=True)
        self.stack.callback(dev.iface.free,buf)
        slot = Slot(src,dst,buf)
        if self.program:
          args = dev.iface.alloc(self.program.kernargs_alloc_size,host=True)
          self.stack.callback(dev.iface.free,args)
          slot.args = self.program.fill_kernargs((dst.buf,buf),kernargs=args)
        self.slots.append(slot)
    except BaseException:
      self.stack.close()
      raise

  def _output(self, slot, dst):
    if slot.seq:
      self.complete.wait(slot.seq)
      slot.output_ticket = peer_blit(slot.egress,dst,False,slot.index*self.size)
      slot.seq = 0

  def run(self, source, dest, blocks):
    if self.closed or self.failed: raise RuntimeError("Pipeline closed or failed; retire it before reuse")
    src = source.value if isinstance(source, C.c_void_p) else source
    dst = dest.value if isinstance(dest, C.c_void_p) else dest
    if not src or not dst or src == dst: raise ValueError("Pass distinct, non-null private Metal buffers")
    if type(blocks) is not int or not 0 < blocks < (1 << 31) or blocks*self.size >= 1 << (8*C.sizeof(C.c_size_t)):
      raise ValueError("Block count or byte range exceeds the fence/address range")
    self.dev.synchronize()
    # The SDMA/PM4 fences write 32-bit values. Rotate only at a clean run boundary
    # after all previous Metal tickets and AMD completions have been consumed.
    if self.seq + blocks >= 1 << 31:
      self.upload,self.complete = self.dev.new_signal(),self.dev.new_signal()
      self.seq = self.upload_pending = 0
    try: self._run(source,dest,blocks)
    except BaseException:
      self.failed = True
      self._retain()
      raise

  def _run(self, source, dest, blocks):
    for index in range(blocks):
      slot = self.slots[index % len(self.slots)]
      self._output(slot,dest)
      slot.input_ticket = peer_blit(slot.ingress,source,True,index*self.size)
      slot.input_ticket.wait()
      if slot.output_ticket: slot.output_ticket.wait()
      self.seq += 1
      slot.index = index
      q = self.dev.hw_copy_queue_t().copy(slot.vram,slot.ingress.buf,self.size)
      if self.compute_return:
        q.signal(self.upload,self.seq)
        self.upload_pending = self.seq
        q.submit(self.dev)
        cq = self.dev.hw_compute_queue_t().wait(self.upload,self.seq).memory_barrier()
        final = cq.exec(self.program,slot.args,(self.size//4096,1,1),(256,1,1)).signal(self.complete,self.seq)
      else:
        final = q.copy(slot.egress.buf,slot.vram,self.size).signal(self.complete,self.seq)
      # A transport exception can occur after the device observed a doorbell.
      # Reserve the exact fence before publication; a never-published fence fails closed.
      slot.seq = self.seq
      final.submit(self.dev)
      if len(self.slots) == 1:
        self._output(slot,dest)
        slot.output_ticket.wait()
    for slot in self.slots: self._output(slot,dest)
    for slot in self.slots:
      if slot.output_ticket: slot.output_ticket.wait()

  def _retain(self):
    # In particular, keep signal objects out of tinygrad's signal pool while DMA completion is ambiguous.
    if not hasattr(self.dev,'_unretired_metal_pipelines'): self.dev._unretired_metal_pipelines = set()
    self.dev._unretired_metal_pipelines.add(self)

  def close(self):
    if self.closed: return
    gpu_error = None
    try:
      if self.upload_pending: self.upload.wait(self.upload_pending)
      # All values of complete are written by one FIFO (compute OR SDMA).
      if pending := max((s.seq for s in self.slots), default=0): self.complete.wait(pending)
    except BaseException as exc:
      gpu_error = exc

    metal_errors = []
    for slot in self.slots:
      for ticket in (slot.input_ticket,slot.output_ticket):
        if ticket:
          try: ticket.wait()
          except OSError as exc: metal_errors.append(exc)  # Metal command has reached a terminal state.
    if gpu_error is not None:
      self.failed = True
      self._retain()
      if self.dev.error_state is None: self.dev.error_state = gpu_error
      raise gpu_error
    self.closed = True
    try: self.stack.close()
    finally:
      if hasattr(self.dev,'_unretired_metal_pipelines'): self.dev._unretired_metal_pipelines.discard(self)
    if metal_errors: raise metal_errors[0]
  def __enter__(self): return self
  def __exit__(self,*exc): self.close()
