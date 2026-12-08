"""Deterministic CPU model for slot hazards, fence ownership and failures; no GPU device is opened."""
import ctypes
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/bridge'))
import metal_pipeline as mp


class Signal:
  def __init__(self): self.value = 0
  def wait(self, value):
    if self.value < value: raise RuntimeError('unconfirmed fence')


class DeferredMetal:
  def __init__(self, run): self.run = run
  def wait(self):
    if self.run:
      fn, self.run = self.run, None
      fn()


class Queue:
  def __init__(self, dev, engine): self.steps, self.dev, self.engine = [], dev, engine
  def copy(self, dst, src, size):
    def action(): dst[:] = src[:size]
    self.steps.append(action)
    return self
  def wait(self, sig, seq):
    self.steps.append(lambda:sig.wait(seq))
    return self
  def memory_barrier(self): return self
  def exec(self, prog, args, groups, local): return self.copy(*args, len(args[1]))
  def signal(self, sig, seq):
    self.steps.append(lambda:setattr(sig, 'value', seq))
    return self
  def submit(self, dev):
    if dev.fail == (self.engine, 'before'): raise OSError('before doorbell')
    for f in self.steps: f()
    if dev.fail == (self.engine, 'after'): raise OSError('after doorbell')


def build(compute=False, depth=2):
  dev = NS(new_signal=Signal,synchronize=Mock(),fail=None,error_state=None)
  dev.hw_copy_queue_t = lambda: Queue(dev,'sdma')
  dev.hw_compute_queue_t = lambda: Queue(dev,'mec')
  p = object.__new__(mp.MetalRoundTrip)
  p.dev, p.size, p.stack = dev, 4, ExitStack()
  p.compute_return, p.program, p.seq, p.upload_pending, p.closed, p.failed = compute, True, 0, 0, False, False
  p.upload, p.complete = Signal(), Signal()
  released = Mock()
  p.stack.callback(released)
  def host(): return NS(buf=bytearray(4))
  p.slots = []
  for _ in range(depth):
    ingress, egress, vram = host(),host(),bytearray(4)
    p.slots.append(mp.Slot(ingress,egress,vram,args=(egress.buf,vram)))
  return p,released


def main():
  for compute in (False,True):
    for depth in (1,2,3):
      src,dst = bytearray(range(28)), bytearray(28)
      peers = {1:src,2:dst}
      def blit(slot, peer, upload, off):
        def action():
          if upload: slot.buf[:] = peers[peer][off:off+4]
          else: peers[peer][off:off+4] = slot.buf
        return DeferredMetal(action)
      with patch.object(mp,'peer_blit',blit):
        pipe, released = build(compute,depth)
        old = pipe.complete
        pipe.seq = (1<<31)-3
        pipe.run(1,2,7)
        assert dst == src and pipe.seq == 7 and pipe.complete is not old
        try: pipe.run(ctypes.c_void_p(1),ctypes.c_void_p(1),1)
        except ValueError: pass
        else: raise AssertionError('aliased peers accepted')
        for i in range(28): src[i] ^= 0xa5
        pipe.run(1,2,7)
        assert dst == src and pipe.seq == 14
        pipe.close(); pipe.close()
        released.assert_called_once()
        try: pipe.run(1,2,1)
        except RuntimeError: pass
        else: raise AssertionError('closed pipe reused')

    for engine in (('sdma','mec') if compute else ('sdma',)):
      for stage in ('before','after'):
        with patch.object(mp,'peer_blit',lambda *args:DeferredMetal(lambda:None)):
          p,released = build(compute)
          p.dev.fail = (engine,stage)
          try: p.run(1,2,2)
          except OSError: pass
          else: raise AssertionError('missing publication error')
          assert p in p.dev._unretired_metal_pipelines
          try: p.run(1,2,1)
          except RuntimeError: pass
          else: raise AssertionError('failed pipe reused')
          if stage == 'before':
            try: p.close()
            except RuntimeError: pass
            else: raise AssertionError('unconfirmed DMA was released')
            assert not released.called and p.dev.error_state and p in p.dev._unretired_metal_pipelines
          else:
            p.close()
            released.assert_called_once()
            assert p not in p.dev._unretired_metal_pipelines

  p,released = build()
  p.slots[0].output_ticket = DeferredMetal(lambda: (_ for _ in ()).throw(OSError('terminal Metal failure')))
  drained = Mock()
  p.slots[1].input_ticket = DeferredMetal(drained)
  try: p.close()
  except OSError: pass
  else: raise AssertionError('terminal Metal error lost')
  drained.assert_called_once()
  released.assert_called_once()
  print('PASS serial/2/3-slot content and repeated runs on both return engines, epoch rotation, alias and post-close checks,')
  print('     SDMA/MEC pre- and post-doorbell failures, unresolved-fence retention and terminal Metal ticket cleanup.')


if __name__ == '__main__': main()
