"""Bounded, attachment-scoped cache of read-only firmware data."""
import base64, contextlib, ctypes, hashlib, json, os, struct, tempfile
from pathlib import Path

def attachment():
  # A registry entry ID is unique across tasks within one boot. Multiple matching
  # services cannot establish which endpoint owns the already-opened connection.
  io = ctypes.CDLL('/System/Library/Frameworks/IOKit.framework/IOKit')
  name = io.IOServiceNameMatching
  name.argtypes, name.restype = [ctypes.c_char_p], ctypes.c_void_p
  io.IOServiceGetMatchingServices.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
  iterator, rid = ctypes.c_uint(), ctypes.c_uint64()
  if io.IOServiceGetMatchingServices(0, name(b'tinygpu'), ctypes.byref(iterator)): return None
  first, second = io.IOIteratorNext(iterator), io.IOIteratorNext(iterator)
  try:
    if not first or second or io.IORegistryEntryGetRegistryEntryID(first, ctypes.byref(rid)): return None
  finally:
    if first: io.IOObjectRelease(first)
    if second: io.IOObjectRelease(second)
    io.IOObjectRelease(iterator)
  raw = ctypes.create_string_buffer(128)
  n = ctypes.c_size_t(len(raw))
  if ctypes.CDLL(None).sysctlbyname(b'kern.bootsessionuuid', raw, ctypes.byref(n), None, 0): return None
  return [raw.value.decode('ascii'), rid.value]

class BootCache:
  def __init__(self, tag, path=None):
    self.tag = tag
    self.path = path or Path(__file__).resolve().parents[5] / 'build/hardware-cache/boot.json'
    self.data = {}
    with contextlib.suppress(OSError, ValueError, AttributeError):
      with self.path.open('rb') as f: candidate = json.loads(f.read(65537))
      if candidate.get('tag') == tag: self.data = candidate
    self.data['tag'] = tag

  def save(self):
    try:
      self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
      with tempfile.NamedTemporaryFile(mode='w', dir=self.path.parent, delete=False) as f:
        try:
          json.dump(self.data, f)
          f.flush()
          os.replace(f.name, self.path)
        finally:
          with contextlib.suppress(FileNotFoundError): os.unlink(f.name)
    except OSError: pass # Cache persistence is optional.

  @staticmethod
  def valid_blob(blob):
    if len(blob) != 10240: return False
    checksum, size = struct.unpack_from('<HH', blob, 8)
    return 60 <= size <= len(blob) and sum(blob[10:size]) & 0xffff == checksum

  def discovery(self, read, signature, size):
    saved = self.data.get('discovery','')
    if isinstance(saved,str) and saved and len(saved) <= 14000:
      with contextlib.suppress(ValueError):
        blob = base64.b64decode(saved, validate=True)
        if (self.valid_blob(blob) and blob[:60] == read(60) and self.data.get('signature') == signature and
            self.data.get('digest') == hashlib.sha256(blob).hexdigest()): return blob
    blob = bytes(read(size))
    if len(blob) != size: raise IOError("Incomplete IP Discovery table")
    self.data = {'tag':self.tag}
    if self.valid_blob(blob):
      self.data.update(signature=signature, digest=hashlib.sha256(blob).hexdigest(), discovery=base64.b64encode(blob).decode())
      self.save()
    return blob
