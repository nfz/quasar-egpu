#include "TinyGPUDriver.h"
#include "TinyGPUDriverUserClient.h"
#include <DriverKit/DriverKit.h>
#include "../Shared/tinygpu_dma_abi.h"
#include "TinyGPUDMAParts.hpp"
#include <PCIDriverKit/PCIDriverKit.h>

struct TinyGPUDriver_IVars
{
	IOPCIDevice *pci = nullptr; // Borrowed while the provider is open.
	IOLock *lock = nullptr;
  TinyGPUSessions sessions;
};

// Direct calls from a user client's queue can race provider termination.
class PCIGuard {
  IOLock *lock;
public:
  explicit PCIGuard(IOLock *l) : lock(l) { IOLockLock(lock); }
  ~PCIGuard() { IOLockUnlock(lock); }
};

bool TinyGPUDriver::init()
{
	os_log(OS_LOG_DEFAULT, "tinygpu: init");

	auto answer = super::init();
	if (!answer) {
		return false;
	}

	ivars = new TinyGPUDriver_IVars();
	if (ivars == nullptr) {
		return false;
	}

	ivars->lock = IOLockAlloc();
	return ivars->lock != nullptr;
}

void TinyGPUDriver::free()
{
	if (ivars) {
    // Driver and children have stopped; PCI was closed before dropping residual mappings.
    clearList(ivars->sessions.retired);
    IOLockFreeZero(ivars->lock);
  }
	delete ivars;
	ivars = nullptr;
	super::free();
}

kern_return_t TinyGPUDriver::Start_Impl(IOService* in_provider)
{
	IOServiceName service_name;
	os_log(OS_LOG_DEFAULT, "tinygpu: on gpu detected");

	kern_return_t err = Start(in_provider, SUPERDISPATCH);
	if (err) return err;

	PCIGuard guard(ivars->lock);
	ivars->pci = OSDynamicCast(IOPCIDevice, in_provider);
	if (!ivars->pci) return kIOReturnNoDevice;

	err = ivars->pci->Open(this, 0);
	if (err) {
		os_log(OS_LOG_DEFAULT, "tinygpu: Open() failed 0x%08x", err);
		ivars->pci = nullptr;
		return err;
	}

	uint16_t ven = 0, dev = 0;
	ivars->pci->ConfigurationRead16(kIOPCIConfigurationOffsetVendorID, &ven);
	ivars->pci->ConfigurationRead16(kIOPCIConfigurationOffsetDeviceID, &dev);
	os_log(OS_LOG_DEFAULT, "tinygpu: opened device ven=0x%04x dev=0x%04x", ven, dev);

	uint16_t commandRegister = 0;
	ivars->pci->ConfigurationRead16(kIOPCIConfigurationOffsetCommand, &commandRegister);
	commandRegister |= (kIOPCICommandIOSpace | kIOPCICommandBusMaster | kIOPCICommandMemorySpace);
	ivars->pci->ConfigurationWrite16(kIOPCIConfigurationOffsetCommand, commandRegister);

	memcpy((void*)service_name, (void*)"tinygpu\0", 8);
	SetName(service_name);

	os_log(OS_LOG_DEFAULT, "tinygpu: will register service %s", service_name);
	err = RegisterService();
	if (err) { ivars->pci->Close(this, 0); ivars->pci = nullptr; return err; }

	os_log(OS_LOG_DEFAULT, "tinygpu: service started %s", service_name);
	return 0;
}

kern_return_t TinyGPUDriver::Stop_Impl(IOService* in_provider)
{
	if (ivars && ivars->lock) {
    PCIGuard guard(ivars->lock);
    if (ivars->pci) {
      uint16_t command = UINT16_MAX;
      ivars->pci->ConfigurationRead16(kIOPCIConfigurationOffsetCommand, &command);
      if (command != UINT16_MAX && (command & kIOPCICommandBusMaster)) {
        ivars->pci->ConfigurationWrite16(kIOPCIConfigurationOffsetCommand, command & ~kIOPCICommandBusMaster);
        ivars->pci->ConfigurationRead16(kIOPCIConfigurationOffsetCommand, &command);
      }
      ivars->pci->Close(this, 0);
      ivars->pci = nullptr;
    }
  }
  return Stop(in_provider, SUPERDISPATCH);
}

kern_return_t TinyGPUDriver::NewUserClient_Impl(uint32_t in_type, IOUserClient** out_user_client)
{
  if (!out_user_client || in_type != 0) return kIOReturnBadArgument;
  *out_user_client = nullptr;
  IOService *service = nullptr;
  kern_return_t err = Create(this, "TinyGPUDriverUserClientProperties", &service);
  if (err) return err;
  *out_user_client = OSDynamicCast(IOUserClient, service);
  if (!*out_user_client) { if (service) service->release(); return kIOReturnError; }
  return kIOReturnSuccess;
}

kern_return_t TinyGPUDriver::BeginSession(IOUserClient *client) {
  PCIGuard guard(ivars->lock);
  if (!ivars->pci) return kIOReturnNotAttached;
  return ivars->sessions.claim(client) ? kIOReturnSuccess : kIOReturnExclusiveAccess;
}

void TinyGPUDriver::EndSession(IOUserClient *client, TinyGPUDMAAllocation *outstanding) {
  PCIGuard guard(ivars->lock);
  // Keep unsignaled DMA live until explicit reset or terminal PCI detach.
  if (outstanding) os_log(OS_LOG_DEFAULT, "tinygpu: retaining unfenced DMA after client disconnect");
  ivars->sessions.end(client, outstanding);
}

kern_return_t TinyGPUDriver::MapBar(uint32_t bar, IOMemoryDescriptor** memory)
{
	PCIGuard guard(ivars->lock);
	if (!ivars->pci || ivars->sessions.retired || !memory || bar >= 6) return kIOReturnNotReady;
	uint8_t barMemoryIndex, barMemoryType;
	uint64_t barMemorySize;
	kern_return_t err = ivars->pci->GetBARInfo((uint8_t)bar, &barMemoryIndex, &barMemorySize, &barMemoryType);
	if (err) return err;
	os_log(OS_LOG_DEFAULT, "tinygpu: bar mapping %d idx=%d", bar, barMemoryIndex);
	return ivars->pci->_CopyDeviceMemoryWithIndex(barMemoryIndex, memory, this);
}

kern_return_t TinyGPUDriver::SetupDMA(IOMemoryDescriptor* memory, uint64_t size, IODMACommand** outCmd,
                                       IOAddressSegment* segments, uint32_t* segCount, uint64_t direction)
{
	PCIGuard guard(ivars->lock);
  if (!ivars->pci || ivars->sessions.retired) return kIOReturnNotReady;
  // Device-address limit, independent of the CPU's RAM size (1 TiB aperture).
  IODMACommandSpecification dmaSpec = {.options = 0, .maxAddressBits = 40};
	IODMACommand* dmaCmd = nullptr;

	kern_return_t err = IODMACommand::Create(ivars->pci, kIODMACommandCreateNoOptions, &dmaSpec, &dmaCmd);
	if (err) { os_log(OS_LOG_DEFAULT, "tinygpu: DMA create failed err=%d", err); return err; }

	uint64_t flags = 0; // PrepareForDMA returns the actual descriptor direction.
	err = dmaCmd->PrepareForDMA(kIODMACommandPrepareForDMANoOptions, memory, 0, size, &flags, segCount, segments);
	if (err) { os_log(OS_LOG_DEFAULT, "tinygpu: PrepareForDMA failed err=%d", err); dmaCmd->release(); return err; }

  if ((flags & direction) != direction) {
    dmaCmd->CompleteDMA(kIODMACommandCompleteDMANoOptions);
    dmaCmd->release();
    return kIOReturnNotPermitted;
  }

	*outCmd = dmaCmd;
	return 0;
}

kern_return_t TinyGPUDriver::CfgRead(uint32_t off, uint32_t size, uint32_t* outVal)
{
  PCIGuard guard(ivars->lock);
  if (!ivars->pci || ivars->sessions.retired || !outVal) return kIOReturnNotReady;

  if ((size != 1 && size != 2 && size != 4) || off > 4096-size || off % size) return kIOReturnBadArgument;
  if (size == 1) {
	uint8_t v8 = 0;
	ivars->pci->ConfigurationRead8(off, &v8);
	*outVal = v8;
  } else if (size == 2) {
	uint16_t v16 = 0;
	ivars->pci->ConfigurationRead16(off, &v16);
	*outVal = v16;
  } else if (size == 4) {
	uint32_t v32 = 0;
	ivars->pci->ConfigurationRead32(off, &v32);
	*outVal = v32;
  }
  return 0;
}

kern_return_t TinyGPUDriver::CfgWrite(uint32_t off, uint32_t size, uint32_t val)
{
  PCIGuard guard(ivars->lock);
  if (!ivars->pci || ivars->sessions.retired) return kIOReturnNotReady;
  if ((size != 1 && size != 2 && size != 4) || off > 4096-size || off % size) return kIOReturnBadArgument;
  if (size == 1) ivars->pci->ConfigurationWrite8 (off, (uint8_t)val);
  else if (size == 2) ivars->pci->ConfigurationWrite16(off, (uint16_t)val);
  else if (size == 4) ivars->pci->ConfigurationWrite32(off, (uint32_t)val);
  return 0;
}

kern_return_t TinyGPUDriver::ResetDevice()
{
	PCIGuard guard(ivars->lock);
	if (!ivars->pci) return kIOReturnNotReady;
	kern_return_t ret = ivars->pci->Reset(kIOPCIDeviceResetTypeFunctionReset);
	if (ret != kIOReturnSuccess) ret = ivars->pci->Reset(kIOPCIDeviceResetTypeHotReset);
  if (ret == kIOReturnSuccess) clearList(ivars->sessions.retired);
  return ret;
}

