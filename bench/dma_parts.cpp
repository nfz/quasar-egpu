// Exercise the production chunk/aggregation/rollback algorithm with fragmented
// synthetic IOVAs. No Mach connection or PCI device is opened by this program.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "../src/extra/usbgpu/tbgpu/installer/Shared/tinygpu_dma_abi.h"

using kern_return_t = int;
constexpr int kIOReturnSuccess=0, kIOReturnNoSpace=1, kIOReturnMessageTooLarge=2, kIOReturnIOError=3;
constexpr int kIOReturnNoMemory=4, kIOReturnNotReady=5, kIODMACommandCompleteDMANoOptions=0;
constexpr uint64_t IOVMPageSize = 16384;
using IOAddressSegment = tg_dma_segment;
static int created, released, completed, prepared, failOnCall, failComplete;
struct IOMemoryDescriptor {
  uint64_t offset;
  static int CreateSubMemoryDescriptor(uint64_t, uint64_t off, uint64_t, IOMemoryDescriptor *, IOMemoryDescriptor **out) {
    *out = new IOMemoryDescriptor{off};
    return 0;
  }
  void release() { delete this; }
};
struct IOBufferMemoryDescriptor { void release() { delete this; } };
struct IODMACommand {
  int CompleteDMA(int) { if (failComplete) { failComplete--; return kIOReturnIOError; } completed++; return 0; }
  void release() { released++; delete this; }
};
struct IOUserClient {};
struct TinyGPUDriver {
  int SetupDMA(IOMemoryDescriptor *m, uint64_t length, IODMACommand **cmd, IOAddressSegment *segs, uint32_t *count, uint64_t) {
    if (++prepared == failOnCall) return kIOReturnIOError;
    assert(*count == 32);
    *count = std::min<uint64_t>(*count, length / IOVMPageSize);
    for (uint32_t i = 0; i < *count; i++) segs[i] = {0x10000000 + 2*(m->offset + i*IOVMPageSize), IOVMPageSize};
    *cmd = new IODMACommand{};
    created++;
    return 0; // Even if the returned list is a partial prefix.
  }
};
#include "../src/extra/usbgpu/tbgpu/installer/TinyGPUDriverExtension/TinyGPUDMAParts.hpp"

int main() {
  constexpr uint32_t n = 4097;
  std::vector<tg_dma_segment> table(n + 1, {UINT64_MAX, UINT64_MAX});
  TinyGPUDriver driver;
  IOMemoryDescriptor source{};
  Allocation *entry = new Allocation{};
  uint32_t count = 0;
  assert(!prepareParts(&driver, &source, n*IOVMPageSize, entry, table.data(), n, &count, 0));
  assert(count == n && table[n].address == UINT64_MAX);
  for (uint32_t i = 0; i < n; i++) {
    assert(table[i].address == 0x10000000 + 2 * i * IOVMPageSize && table[i].length == IOVMPageSize);
  }
  failComplete = 1;
  assert(finishParts(entry, false) == kIOReturnIOError && entry->parts);
  assert(!finishParts(entry, false) && !entry->parts);
  destroyEntry(entry);
  assert(created == completed && completed == released);
  entry = new Allocation{};
  assert(prepareParts(&driver, &source, 65*IOVMPageSize, entry, table.data(), 10, &count, 0) == kIOReturnNoSpace);
  destroyEntry(entry);
  entry = new Allocation{};
  failOnCall = prepared + 4;
  assert(prepareParts(&driver, &source, 65*IOVMPageSize, entry, table.data(), n, &count, 0) == kIOReturnIOError);
  destroyEntry(entry);
  assert(created == completed && completed == released);
  TinyGPUSessions sessions;
  IOUserClient first, second;
  assert(sessions.claim(&first) && !sessions.claim(&second));
  entry = new Allocation{};
  assert(!prepareParts(&driver, &source, IOVMPageSize, entry, table.data(), n, &count, 0));
  sessions.end(&first, entry);
  assert(sessions.retired && created > released && sessions.claim(&second));
  sessions.end(&second, nullptr);
  assert(sessions.retired == entry); // Recovery disconnect cannot forget the old mapping.
  clearList(sessions.retired); // Successful explicit device reset or final provider teardown.
  assert(!sessions.retired && created == completed && completed == released);
  assert(sessions.claim(&first));
  sessions.end(&first, nullptr);
  assert(!sessions.retired && sessions.claim(&second));
  printf("PASS: single owner, abnormal disconnect quarantine, clean reconnect; 4097 noncontiguous 16 KiB IOVAs, 32/RPC, partial-prefix retry, injected prepare/complete failure, %d/%d commands completed/released\n", completed, released);
}
