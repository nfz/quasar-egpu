"""Session-owned gfx page tables and mapped 4 KiB VRAM slots for the Apple PCI bridge."""
from __future__ import annotations
import collections, contextlib, dataclasses, threading
from tinygrad.helpers import getenv, round_up
from tinygrad.runtime.support.am.amdev import AMMemoryManager, AMPageTableEntry
from tinygrad.runtime.support.memory import PageTableTraverseContext, TLSFAllocator

PAGE = 4096

class VMFenceTimeout(TimeoutError): pass

def alloc_visible(allocator, size, align, limit):
  # Small BAR: GPU VRAM is larger than the CPU aperture. A forced CPU view or
  # zero-fill must fit in a free extent fully inside BAR0. Preserve TLSF's
  # linked-list and bucket bookkeeping while choosing a bounded extent.
  for start, (length, _, _, free) in allocator.blocks.items():
    addr = round_up(allocator.base + start, align)
    if not free or addr + size > min(allocator.base + start + length, limit): continue
    prefix = addr - allocator.base - start
    if prefix:
      allocator._split_block(start,length,prefix)
      start, length = start + prefix, length - prefix
    if length > size: allocator._split_block(start,length,size)
    allocator._remove_block(start,size)
    return addr
  raise MemoryError(f"No {size:#x}-byte aligned VRAM extent fits the {limit:#x}-byte BAR0 aperture")

class ShadowTable(AMPageTableEntry):
  def __init__(self, manager, paddr, lv, known_zero, owned):
    if paddr < 0 or paddr+PAGE > manager.aperture: raise ValueError("Page table lies outside BAR0")
    super().__init__(manager.dev, paddr, lv)
    self.manager, self.bar, self.owned = manager, self.entries, owned
    # Import an inherited table exactly once. Only successful zero-fills from
    # this allocator permit constructing a zero mirror without a PCIe read.
    self.entries = [0] * (PAGE//8) if known_zero else list(self.bar[:])
    if len(self.entries) != PAGE//8: raise IOError("Truncated VRAM page-table import")

  def supports_huge_page(self, paddr):
    return super().supports_huge_page(paddr) and not (paddr & (self.manager.pte_covers[self.lv]-1))

  def set_entry(self, entry_id, paddr, **flags):
    if self.manager._journal is None:
      with self.manager._edit(): return self.set_entry(entry_id, paddr, **flags)
    old = self.entries[entry_id]
    super().set_entry(entry_id, paddr, **flags)
    self.manager._journal.setdefault(self, {}).setdefault(entry_id, old)

class UnmapWalker(PageTableTraverseContext):
  def _try_free_pt(self):
    return self.pt_stack[-1][0].owned and super()._try_free_pt()

class TinyGPUMemoryManager(AMMemoryManager):
  unmap_flushes_tlb = True

  def __init__(self, dev, *args, pt_t=AMPageTableEntry, **kwargs):
    self.aperture = dev.vram.nbytes
    self._lock, self._tables, self._owned = threading.RLock(), {}, {}
    self._journal, self._poisoned, self._creating_root = None, False, True
    self._pool, self._live, self._slots, self._held = collections.defaultdict(list), {}, set(), 0
    self._pool_limit = max(0, getenv("TINYGPU_VRAM_POOL_PAGES", 256))
    self._capture = None
    super().__init__(dev, *args, pt_t=self._table, **kwargs)
    # Small-BAR isolation (nvdriver-style): keep [boot+ptable .. aperture) strictly reserved for
    # BAR0-visible (zero=True / cpu_access=True) allocations while placing ordinary GPU slabs
    # (zero=False) above BAR0 first, so 20+ GiB model weights never starve BAR0 mappings.
    self.visible_pa_allocator: TLSFAllocator|None = None
    pa_base = self.pa_allocator.base
    pa_end = pa_base + self.pa_allocator.size
    if pa_base < self.aperture < pa_end and getenv("TINYGPU_SPLIT_BAR_PA", 1):
      self.visible_pa_allocator = TLSFAllocator(self.aperture - pa_base, base=pa_base)
      self.pa_allocator = TLSFAllocator(pa_end - self.aperture, base=self.aperture)
    self._creating_root = False

  def _usable(self):
    if self._poisoned: raise RuntimeError("Page-table rollback failed; the current GPU VM cannot be reused")

  def _table(self, dev, paddr, lv):
    if paddr not in self._tables:
      owner = self._owned.get(paddr)
      self._tables[paddr] = ShadowTable(self, paddr, lv, known_zero=owner is not None and owner[1], owned=owner is not None)
    table = self._tables[paddr]
    if table.lv != lv: raise RuntimeError("Page-table address reused at a different level")
    return table

  def palloc(self, size, align=PAGE, zero=True, boot=False, ptable=False):
    with self._lock:
      self._usable()
      return self._palloc(size, align, zero, boot, ptable)

  def _free_pa(self, paddr):
    if self.visible_pa_allocator is not None and paddr < self.aperture: self.visible_pa_allocator.free(paddr)
    else: self.pa_allocator.free(paddr)

  def _palloc(self, size, align, zero, boot, ptable):
    # Track ownership before publication, including errors during a zero-fill.
    n = round_up(size, PAGE)
    if boot: allocator = self.boot_allocator
    elif self.reserve_ptable and ptable: allocator = self.ptable_allocator
    elif self.visible_pa_allocator is not None and not ptable:
      if self.dev.is_booting != boot: raise RuntimeError("Invalid boot allocator use")
      if zero:
        allocator = self.visible_pa_allocator
        if self._capture is not None and n >= 2<<20 and not n % (2<<20) and align < 2<<20:
          try: paddr = allocator.alloc(n, 2<<20)
          except MemoryError: paddr = allocator.alloc(n, align)
        else: paddr = allocator.alloc(n, align)
      else:
        try:
          allocator = self.pa_allocator
          paddr = allocator.alloc(n, align)
        except MemoryError:
          allocator = self.visible_pa_allocator
          paddr = allocator.alloc(n, align)
      try:
        if zero: self.dev.vram[paddr:paddr+size] = bytes(size)
      except BaseException:
        allocator.free(paddr)
        raise
      if self._creating_root:
        self._owned[paddr] = (allocator, zero)
        if self._journal is not None: self._new_pages.append(paddr)
      elif self._capture is not None: self._capture[1].add(paddr)
      return paddr
    else: allocator = self.pa_allocator

    if (zero or ptable) and allocator.base+allocator.size > self.aperture:
      if self.dev.is_booting != boot: raise RuntimeError("Invalid boot allocator use")
      if self._capture is not None and n >= 2<<20 and not n % (2<<20) and align < 2<<20:
        try: paddr = alloc_visible(allocator,n,2<<20,self.aperture)
        except MemoryError: paddr = alloc_visible(allocator,n,align,self.aperture)
      else: paddr = alloc_visible(allocator,n,align,self.aperture)
    else: paddr = super().palloc(size, align, zero=False, boot=boot, ptable=ptable)
    try:
      if zero: self.dev.vram[paddr:paddr+size] = bytes(size)
    except BaseException:
      allocator.free(paddr)
      raise
    if ptable or self._creating_root:
      self._owned[paddr] = (allocator, zero)
      if self._journal is not None: self._new_pages.append(paddr)
    elif self._capture is not None: self._capture[1].add(paddr)
    return paddr

  def pfree(self, paddr, ptable=False):
    with self._lock:
      self._usable()
      self._pfree(paddr, ptable)

  def _pfree(self, paddr, ptable):
    if ptable:
      if paddr not in self._owned or self._journal is None: raise RuntimeError("Cannot recycle an unowned page table")
      self._retired.add(paddr)
    else:
      self._free_pa(paddr)
      if self._capture is not None: self._capture[1].discard(paddr)

  def _drop_table(self, paddr):
    self._tables.pop(paddr, None)
    self._owned.pop(paddr)[0].free(paddr)

  def _publish(self):
    # Break removed parent links before touching their children. Publish valid
    # links only after their descendants. The same rules restore old contents.
    tables = sorted(self._journal, key=lambda table:table.lv)
    for valid in (False, True):
      for table in (reversed(tables) if valid else tables):
        positions = sorted(i for i in self._journal[table] if table.valid(i) == valid)
        i = 0
        while i < len(positions):
          start = positions[i]
          i += 1
          while i < len(positions) and positions[i] == positions[i-1]+1: i += 1
          stop = positions[i-1]+1
          table.bar[start:stop] = table.entries[start:stop]
    if self._journal:
      try: super().on_range_mapped()
      except TimeoutError as exc:
        raise VMFenceTimeout("GPU VM invalidation did not acknowledge; pinning the current mappings") from exc

  @contextlib.contextmanager
  def _edit(self):
    with self._lock:
      self._usable()
      if self._journal is not None:
        yield
        return
      self._journal, self._new_pages, self._retired = {}, [], set()
      publishing = False
      try:
        yield
        publishing = True
        self._publish()
      except VMFenceTimeout:
        # The engine may still be processing its request. Replaying or reusing
        # pages after an ambiguous acknowledgement would break VM ordering.
        self._poisoned = self.dev.is_err_state = True
        raise
      except BaseException:
        for table, edits in self._journal.items():
          for index, old in edits.items(): table.entries[index] = old
        if publishing:
          try: self._publish()
          except BaseException:
            self._poisoned = True
            raise RuntimeError("Could not restore GPU page tables; keeping potentially referenced pages pinned")
        for page in self._new_pages: self._drop_table(page)
        raise
      else:
        for page in self._retired: self._drop_table(page)
      finally:
        self._journal = None

  def batch_edit(self):
    """Coalesce multiple map/unmap/vfree calls into a single page-table publish + single GC/MM TLB flush."""
    return self._edit()

  def map_range(self, *args, **kwargs):
    with self._edit(): return super().map_range(*args, **kwargs)
  def unmap_range(self, vaddr, size):
    with self._edit():
      walker = UnmapWalker(self.dev, self.root_page_table, vaddr, free_pts=True)
      for _, table, first, count, _ in walker.next(size):
        for index in range(first, first+count):
          if not table.valid(index): raise ValueError(f"Cannot unmap missing PTE at {index}")
          table.set_entry(index, paddr=0, valid=False)
  def page_tables(self, *args, **kwargs):
    with self._edit(): return super().page_tables(*args, **kwargs)
  def on_range_mapped(self):
    if self._journal is None: super().on_range_mapped()

  def alloc_vaddr(self, size, align=PAGE):
    with self._lock:
      self._usable()
      va = super().alloc_vaddr(size, align)
      if self._capture is not None: self._capture[0].append(va)
      return va

  def valloc(self, size, align=PAGE, uncached=False, contiguous=False, zero=False):
    with self._lock:
      self._usable()
      eligible = self._pool_limit and 0 < size <= PAGE and align <= PAGE and not self.dev.is_booting and getenv("GMMU", 1)
      key = (uncached, contiguous, zero)
      if eligible and self._pool[key]:
        vm = dataclasses.replace(self._pool[key][-1])
        if zero or contiguous:
          paddr = vm.paddrs[0][0]
          self.dev.vram[paddr:paddr+PAGE] = bytes(PAGE)
        self._pool[key].pop()
        self._held -= 1
      else:
        self._capture = ([], set())
        try: vm = super().valloc(size, align, uncached, contiguous, zero)
        except BaseException:
          if not self._poisoned:
            for paddr in self._capture[1]: self._free_pa(paddr)
            for va in self._capture[0]: self.va_allocator.free(va)
          raise
        finally: self._capture = None
      if eligible:
        self._live[id(vm)] = key
        self._slots.add(vm.va_addr)
      return vm

  def vfree(self, vm):
    with self._lock:
      self._usable()
      key = self._live.pop(id(vm), None)
      if key is None and vm.va_addr in self._slots: raise ValueError("Stale or already released VRAM mapping")
      if key is not None and self._held < self._pool_limit:
        self._pool[key].append(vm)
        self._held += 1
        return
      try: super().vfree(vm)
      except BaseException:
        if key is not None: self._live[id(vm)] = key
        raise
      self._slots.discard(vm.va_addr)

  def drain_vram_pool(self):
    with self._lock:
      if not self._held: return
      with self._edit():
        for leases in self._pool.values():
          for vm in leases: self.unmap_range(vm.va_addr, vm.size)
      for leases in self._pool.values():
        for vm in leases:
          self._slots.remove(vm.va_addr)
          self.va_allocator.free(vm.va_addr)
          self.pfree(vm.paddrs[0][0])
      self._pool.clear()
      self._held = 0
