"""Exercise the private/shared range and ticket bridge on Metal without opening a TinyGPU session."""
import ctypes as C
import mmap
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/bridge"))
from metal_dma import library
from metal_pipeline import peer_blit

class MetalBlitTest(unittest.TestCase):
  def test_offset_and_ticket(self):
    n = mmap.PAGESIZE
    with mmap.mmap(-1,4*n) as mm:
      addr = C.addressof(C.c_ubyte.from_buffer(mm))
      lib = library()
      owner = lib.tg_metal_wrap(addr,4*n)
      self.assertTrue(owner)
      try:
        private = lib.tg_metal_private(owner,2*n)
        self.assertTrue(private)
        try:
          alias = SimpleNamespace(lib=lib,owner=owner,offset=n,size=n)
          out = SimpleNamespace(lib=lib,owner=owner,offset=2*n,size=n)
          for value in (3,97,150):
            pattern = bytes((k+value)%256 for k in range(256))*(n//256)
            mm[:] = bytes([0xa5])*len(mm)
            mm[n:2*n] = pattern
            first = peer_blit(alias,private,False,n)
            first.wait()
            first.wait()
            mm[n:2*n] = bytes(n)
            peer_blit(out,private,True,n).wait()
            self.assertEqual(mm[2*n:3*n],pattern)
            self.assertEqual(mm[:n]+mm[3*n:],bytes([0xa5])*(2*n))
          with self.assertRaises(OSError): peer_blit(alias,private,False,2*n)
        finally: lib.tg_metal_private_destroy(private)
      finally: lib.tg_metal_destroy(owner)

if __name__ == "__main__": unittest.main()
