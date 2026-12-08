#pragma once

struct DMAPart {
  IODMACommand *cmd;
  DMAPart *next;
};

struct TinyGPUDMAAllocation {
  uint64_t handle, legacyType;
  IOBufferMemoryDescriptor *legacyBuffer;
  DMAPart *parts;
  TinyGPUDMAAllocation *next;
};

using Allocation = TinyGPUDMAAllocation;

// Leave a failed completion owned and retryable until the user client stops.
static inline kern_return_t finishParts(Allocation *entry, bool terminating) {
  kern_return_t result = kIOReturnSuccess;
  DMAPart **link = &entry->parts;
  while (*link) {
    DMAPart *part = *link;
    kern_return_t err = part->cmd->CompleteDMA(kIODMACommandCompleteDMANoOptions);
    if (err && !terminating && err != kIOReturnNotReady) {
      result = err;
      link = &part->next;
      continue;
    }
    part->cmd->release();
    *link = part->next;
    delete part;
  }
  return result;
}

static inline void destroyEntry(Allocation *entry) {
  finishParts(entry, true);
  if (entry->legacyBuffer) entry->legacyBuffer->release();
  delete entry;
}

// The DriverKit RPC transports at most 32 segments per command. Its success
// status does not guarantee they cover the entire range. First try the whole
// mapping for a contiguous IOVA. On incomplete coverage retry smaller,
// host-page-aligned subdescriptors, each with its own retained DMA command.
static inline kern_return_t prepareParts(TinyGPUDriver *driver, IOMemoryDescriptor *source,
    uint64_t size, Allocation *entry, tg_dma_segment *output, uint32_t capacity,
    uint32_t *outCount, uint64_t direction) {
  uint64_t offset = 0, chunk = size;
  uint32_t count = 0;
  tg_dma_segment last = {};
  while (offset < size) {
    uint64_t length = size - offset < chunk ? size - offset : chunk;
    IOMemoryDescriptor *slice = nullptr;
    kern_return_t err = IOMemoryDescriptor::CreateSubMemoryDescriptor(direction, offset, length, source, &slice);
    if (err || !slice) return err ? err : kIOReturnNoMemory;
    DMAPart *part = new DMAPart{};
    if (!part) { slice->release(); return kIOReturnNoMemory; }
    constexpr uint32_t rpcLimit = 32;
    IOAddressSegment local[rpcLimit];
    uint32_t localCount = rpcLimit;
    err = driver->SetupDMA(slice, length, &part->cmd, local, &localCount, direction);
    slice->release();
    if (!err) {
      part->next = entry->parts;
      entry->parts = part;
      uint64_t covered = 0;
      if (!localCount || localCount > rpcLimit) return kIOReturnIOError;
      for (uint32_t i = 0; i < localCount; i++) {
        if (!local[i].length || local[i].length > length - covered ||
            local[i].address > UINT64_MAX - local[i].length) return kIOReturnIOError;
        covered += local[i].length;
      }
      if (covered == length) {
        for (uint32_t i = 0; i < localCount; i++) {
          const auto &seg = local[i];
          if (count && last.address + last.length == seg.address) {
            last.length += seg.length;
            output[count - 1] = last;
          } else {
            if (count >= capacity) return kIOReturnNoSpace;
            last = {seg.address, seg.length};
            output[count++] = last;
          }
        }
        offset += length;
        continue;
      }
      // Do not publish/use this partial command. If completion fails the
      // outer rollback still owns it.
      err = part->cmd->CompleteDMA(kIODMACommandCompleteDMANoOptions);
      if (err) return err;
      part->cmd->release();
      entry->parts = part->next;
    } else if (err != kIOReturnNoSpace && err != kIOReturnMessageTooLarge) {
      delete part;
      return err;
    }
    delete part;
    if (length <= IOVMPageSize) return kIOReturnNoSpace;
    chunk = (length / 2 / IOVMPageSize) * IOVMPageSize;
    if (!chunk) chunk = IOVMPageSize;
  }
  *outCount = count;
  return kIOReturnSuccess;
}

static inline void clearList(Allocation *&head) {
  while (head) {
    Allocation *entry = head;
    head = entry->next;
    destroyEntry(entry);
  }
}

// Mutated only under the provider's PCI lock. A recovery session can open
// while old mappings are retained, but PCI access stays blocked until reset.
struct TinyGPUSessions {
  IOUserClient *owner = nullptr;
  Allocation *retired = nullptr;

  bool claim(IOUserClient *client) {
    if (owner) return false;
    owner = client;
    return true;
  }

  void end(IOUserClient *client, Allocation *outstanding) {
    if (outstanding) {
      Allocation *last = outstanding;
      while (last->next) last = last->next;
      last->next = retired;
      retired = outstanding;
    }
    if (owner == client) owner = nullptr;
  }
};
