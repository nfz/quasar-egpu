#include "TinyGPUDriverUserClient.h"
#include "TinyGPUDriver.h"
#include <DriverKit/DriverKit.h>
#include <DriverKit/OSSharedPtr.h>
#include "../Shared/tinygpu_dma_abi.h"

static_assert((int)TinyGPURPC::PrepareDMAV2 == (int)TG_PREPARE_V2);
static_assert((int)TinyGPURPC::ReleaseDMA == (int)TG_RELEASE_DMA);
static_assert((int)TinyGPURPC::DMAVersion == (int)TG_DMA_VERSION);

#include "TinyGPUDMAParts.hpp"

// Following ExternalMethod and CopyClientMemoryForType on the unmodified,
// serial default user-client dispatch queue also serializes Stop.
struct TinyGPUDriverUserClient_IVars {
  OSSharedPtr<TinyGPUDriver> provider;
  Allocation *head = nullptr;
  uint64_t nextHandle = 1;
};

static void endSession(TinyGPUDriverUserClient *client, TinyGPUDriverUserClient_IVars *state) {
  if (state->provider.get()) {
    state->provider->EndSession(client, state->head);
    state->head = nullptr;
    state->provider.reset();
  }
}

bool TinyGPUDriverUserClient::init() {
  if (!super::init()) return false;
  ivars = new TinyGPUDriverUserClient_IVars();
  return ivars != nullptr;
}

void TinyGPUDriverUserClient::free() {
  if (ivars) {
    endSession(this, ivars);
    delete ivars;
    ivars = nullptr;
  }
  super::free();
}

kern_return_t TinyGPUDriverUserClient::Start_Impl(IOService *provider) {
  TinyGPUDriver *driver = OSDynamicCast(TinyGPUDriver, provider);
  if (!driver) return kIOReturnBadArgument;
  kern_return_t err = Start(provider, SUPERDISPATCH);
  if (!err) err = driver->BeginSession(this);
  if (!err) ivars->provider = OSSharedPtr(driver, OSRetain);
  return err;
}

kern_return_t TinyGPUDriverUserClient::Stop_Impl(IOService *provider) {
  if (ivars) endSession(this, ivars);
  return Stop(provider, SUPERDISPATCH);
}

static kern_return_t registerAllocation(TinyGPUDriverUserClient_IVars *state,
    IOMemoryDescriptor *source, uint64_t size, IOMemoryDescriptor *destination,
    uint64_t destOffset, uint64_t destLength, bool legacy, uint64_t direction,
    Allocation **outEntry, uint32_t *outCount) {
  if (!size || size > TG_MAX_DMA_BYTES || destLength < 2 * sizeof(tg_dma_segment) ||
      !state->nextHandle) return kIOReturnBadArgument;
  const uint64_t maxTableBytes = (TG_MAX_DMA_SEGMENTS + (legacy ? 1ULL : 0ULL)) * sizeof(tg_dma_segment);
  if (destLength > maxTableBytes) destLength = maxTableBytes;
  IOMemoryMap *map = nullptr;
  kern_return_t err = destination->CreateMapping(0, 0, destOffset, destLength, 0, &map);
  if (err || !map) return err ? err : kIOReturnNoMemory;
  uint64_t slots = destLength / sizeof(tg_dma_segment) - (legacy ? 1 : 0);
  uint32_t capacity = slots > TG_MAX_DMA_SEGMENTS ? TG_MAX_DMA_SEGMENTS : (uint32_t)slots;
  auto *table = reinterpret_cast<tg_dma_segment *>(map->GetAddress());
  Allocation *entry = new Allocation{};
  if (!table || !entry) err = kIOReturnNoMemory;
  if (!err) err = prepareParts(state->provider.get(), source, size, entry, table, capacity, outCount, direction);
  if (!err && legacy) table[*outCount] = {};
  map->release();
  if (err) {
    if (entry) destroyEntry(entry);
    return err;
  }
  entry->handle = state->nextHandle++;
  entry->next = state->head;
  state->head = entry;
  *outEntry = entry;
  return kIOReturnSuccess;
}

kern_return_t TinyGPUDriverUserClient::ReleaseAllocation(uint64_t handle) {
  Allocation **link = &ivars->head;
  while (*link && (*link)->handle != handle) link = &(*link)->next;
  if (!*link || (*link)->legacyType) return kIOReturnNotFound;
  Allocation *entry = *link;
  kern_return_t err = finishParts(entry, false);
  if (err) return err;
  *link = entry->next;
  destroyEntry(entry);
  return kIOReturnSuccess;
}

kern_return_t TinyGPUDriverUserClient::ExternalMethod(uint64_t selector, IOUserClientMethodArguments *args,
    const IOUserClientMethodDispatch *, OSObject *, void *) {
  if (!ivars || !ivars->provider.get()) return kIOReturnNotAttached;
  if (!args) return kIOReturnBadArgument;
  switch (selector) {
    case TinyGPURPC::ReadCfg: {
      if (args->scalarInputCount != 2 || args->scalarOutputCount < 1 ||
          args->scalarInput[0] > UINT32_MAX || args->scalarInput[1] > UINT32_MAX) return kIOReturnBadArgument;
      uint32_t value = 0;
      kern_return_t err = ivars->provider->CfgRead((uint32_t)args->scalarInput[0], (uint32_t)args->scalarInput[1], &value);
      args->scalarOutput[0] = value;
      args->scalarOutputCount = 1;
      return err;
    }
    case TinyGPURPC::WriteCfg:
      if (args->scalarInputCount != 3 || args->scalarInput[0] > UINT32_MAX ||
          args->scalarInput[1] > UINT32_MAX || args->scalarInput[2] > UINT32_MAX) return kIOReturnBadArgument;
      return ivars->provider->CfgWrite((uint32_t)args->scalarInput[0], (uint32_t)args->scalarInput[1], (uint32_t)args->scalarInput[2]);
    case TinyGPURPC::Reset:
      if (args->scalarInputCount) return kIOReturnBadArgument;
      return ivars->provider->ResetDevice();
    case TinyGPURPC::DMAVersion:
      if (args->scalarInputCount || args->scalarOutputCount < 1) return kIOReturnBadArgument;
      args->scalarOutput[0] = TG_DMA_ABI;
      args->scalarOutputCount = 1;
      return kIOReturnSuccess;
    case TinyGPURPC::FinishDMASession:
      if (args->scalarInputCount) return kIOReturnBadArgument;
      // Explicit all-queue-fenced acknowledgement; never invoked on peer EOF.
      for (Allocation *e = ivars->head; e; e = e->next) {
        kern_return_t result = finishParts(e, false);
        if (result) return result;
      }
      clearList(ivars->head);
      return kIOReturnSuccess;
    case TinyGPURPC::ReleaseDMA:
      if (args->scalarInputCount != 1) return kIOReturnBadArgument;
      return ReleaseAllocation(args->scalarInput[0]);
    case TinyGPURPC::PrepareDMA:
    case TinyGPURPC::PrepareDMAV2:
      break;
    default:
      return kIOReturnUnsupported;
  }

  const bool legacy = selector == TinyGPURPC::PrepareDMA;
  auto *dest = args->structureOutputDescriptor;
  uint64_t destLength = 0, size = 0;
  if (!dest || dest->GetLength(&destLength)) return kIOReturnBadArgument;
  IOMemoryDescriptor *source = nullptr;
  uint64_t direction = kIOMemoryDirectionInOut;
  if (legacy) {
    source = args->structureInputDescriptor;
    if (!source || args->scalarInputCount || source->GetLength(&size)) return kIOReturnBadArgument;
    // XNU creates the legacy out-of-line input with kIODirectionOut and COW.
    // Device-to-host sharing requires the explicit read/write v2 descriptor.
    direction = kIOMemoryDirectionOut;
  } else {
    if (args->scalarInputCount != 2 || args->scalarOutputCount < 2) return kIOReturnBadArgument;
    uint64_t base = args->scalarInput[0];
    size = args->scalarInput[1];
    if (!base || !size || base % IOVMPageSize || size % IOVMPageSize ||
        size > TG_MAX_DMA_BYTES || base > UINT64_MAX - size) return kIOReturnBadArgument;
    IOAddressSegment range = {base, size}; // VA in this IOUserClient owner's task only
    kern_return_t err = CreateMemoryDescriptorFromClient(direction | kIOMemoryDisableCopyOnWrite, 1, &range, &source);
    if (err || !source) return err ? err : kIOReturnNoMemory;
  }
  Allocation *entry = nullptr;
  uint32_t count = 0;
  kern_return_t err = registerAllocation(ivars, source, size, dest, 0, destLength,
                                         legacy, direction, &entry, &count);
  if (!legacy) {
    source->release();
    if (!err) {
      args->scalarOutput[0] = entry->handle;
      args->scalarOutput[1] = count;
      args->scalarOutputCount = 2;
    }
  }
  return err;
}

kern_return_t IMPL(TinyGPUDriverUserClient, CopyClientMemoryForType) {
  if (!memory || !options) return kIOReturnBadArgument;
  *options = 0;
  *memory = nullptr;
  if (!ivars || !ivars->provider.get()) return kIOReturnNotAttached;
  if (type < 6) return ivars->provider->MapBar((uint32_t)type, memory);

  // Original map-by-size ABI reserves the second host page for metadata.
  if (type < 2 * IOVMPageSize || type % IOVMPageSize || type > TG_MAX_DMA_BYTES) return kIOReturnBadArgument;
  for (auto *e = ivars->head; e; e = e->next) {
    if (e->legacyType == type) {
      e->legacyBuffer->retain();
      *memory = e->legacyBuffer;
      return kIOReturnSuccess;
    }
  }
  IOBufferMemoryDescriptor *buffer = nullptr;
  kern_return_t err = IOBufferMemoryDescriptor::Create(kIOMemoryDirectionInOut, type, IOVMPageSize, &buffer);
  if (err || !buffer) return err ? err : kIOReturnNoMemory;
  err = buffer->SetLength(type);
  Allocation *entry = nullptr;
  uint32_t count = 0;
  if (!err) err = registerAllocation(ivars, buffer, type, buffer, IOVMPageSize, IOVMPageSize, true,
                                      kIOMemoryDirectionInOut, &entry, &count);
  if (err) { buffer->release(); return err; }
  entry->legacyType = type;
  entry->legacyBuffer = buffer;
  buffer->retain(); // CopyClientMemoryForType transfers this reference to the caller.
  *memory = buffer;
  return kIOReturnSuccess;
}
