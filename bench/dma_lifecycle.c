// The IOKit calls are fixtures. The server uses real shm_open, mmap and close.
#include <IOKit/IOKitLib.h>
#include <assert.h>
#include <sys/stat.h>
#include <string.h>

static int version = 2, fragmented, truncated, release_error, live_dmas;
static uint64_t next_id = 1;
static kern_return_t fake_scalar(mach_port_t, uint32_t, const uint64_t*, uint32_t, uint64_t*, uint32_t*);
static kern_return_t fake_method(mach_port_t, uint32_t, const uint64_t*, uint32_t, const void*, size_t,
                                 uint64_t*, uint32_t*, void*, size_t*);
static kern_return_t fake_struct(mach_port_t, uint32_t, const void*, size_t, void*, size_t*);
#define IOConnectCallScalarMethod fake_scalar
#define IOConnectCallStructMethod fake_struct
#define IOConnectCallMethod fake_method
#include "../src/extra/usbgpu/tbgpu/installer/Shared/tinygpu_dma_server.h"

static kern_return_t fake_scalar(mach_port_t port, uint32_t op, const uint64_t *in,
    uint32_t ni, uint64_t *out, uint32_t *no) {
  assert(port == 1);
  if (op == TG_DMA_VERSION && version == TG_DMA_ABI) {
    assert(ni == 0 && *no == 1);
    *out = version;
    return KERN_SUCCESS;
  }
  if (op == TG_FINISH_DMA_SESSION && version == TG_DMA_ABI && !release_error) {
    assert(!ni);
    live_dmas = 0;
    return KERN_SUCCESS;
  }
  if (op == TG_RELEASE_DMA && !release_error && version == TG_DMA_ABI) {
    assert(ni == 1 && in[0] && live_dmas > 0);
    live_dmas--;
    return KERN_SUCCESS;
  }
  return KERN_FAILURE;
}

static kern_return_t fake_method(mach_port_t port, uint32_t op, const uint64_t *in, uint32_t ni,
    const void *unused_input, size_t nis, uint64_t *out, uint32_t *no, void *table, size_t *bytes) {
  assert(port == 1 && op == TG_PREPARE_V2 && ni == 2 && !unused_input && !nis && *no == 2);
  size_t page = getpagesize(), count = fragmented ? in[1] / page : 1;
  assert(*bytes >= count * sizeof(tg_dma_segment) && in[0] % page == 0);
  for (size_t i = 0; i < count; i++) ((tg_dma_segment*)table)[i] =
      (tg_dma_segment){(1ULL << 28) + i * 2 * page, fragmented ? page : in[1]};
  *bytes = count * sizeof(tg_dma_segment);
  out[0] = next_id++;
  out[1] = count + truncated;
  live_dmas++;
  return KERN_SUCCESS;
}

static kern_return_t fake_struct(mach_port_t port, uint32_t op, const void *data,
    size_t size, void *out, size_t *bytes) {
  assert(port == 1 && op == TG_PREPARE_LEGACY && data && *bytes >= 2 * sizeof(tg_dma_segment));
  ((tg_dma_segment*)out)[0] = (tg_dma_segment){1ULL << 28, size};
  ((tg_dma_segment*)out)[1] = (tg_dma_segment){0, 0};
  live_dmas++;
  return KERN_SUCCESS;
}

int main(void) {
  const size_t page = getpagesize();
  tg_dma_allocation *a = NULL;
  assert(tg_dma_map(1, 0, 0, &a) < 0);
  assert(tg_dma_map(1, TG_MAX_DMA_BYTES+1, 0, &a) < 0);
  fragmented = 1;
  assert(!tg_dma_map(1, 4097 * page - 2, 0, &a));
  assert(a->count == 4097 && a->size == 4097 * page && a->name[0] == 0);
  assert(((uint64_t *)a->ptr)[0] == 0);
  assert(fcntl(a->fd, F_GETFD) & FD_CLOEXEC);
  const int fd = a->fd;
  const uint64_t handle = a->handle;
  release_error = 1;
  assert(tg_dma_release(1, handle) < 0 && fcntl(fd, F_GETFD) >= 0);
  release_error = 0;
  assert(!tg_dma_release(1, handle) && !live_dmas);
  assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
  assert(tg_dma_release(1, handle) < 0);
  assert(tg_dma_map(1, 2 * page, 1, &a) < 0 && !live_dmas);
  truncated = 1;
  assert(tg_dma_map(1, page, 0, &a) < 0 && !live_dmas);
  fragmented = truncated = 0;
  for (int i = 0; i < 160; i++) assert(!tg_dma_map(1, 1, 1, &a));
  while (tg_allocations) assert(!tg_dma_release(1, tg_allocations->handle));
  assert(!live_dmas);
  assert(!tg_dma_map(1, page, 0, &a));
  release_error = 1;
  assert(tg_dma_finish(1) < 0 && live_dmas == 1 && tg_allocations);
  release_error = 0;
  assert(!tg_dma_finish(1) && !live_dmas && !tg_allocations);
  version = 1;
  assert(tg_dma_map(1, page, 0, &a) < 0);
  assert(!tg_dma_map_legacy(1, page, 0, &a) && ((tg_dma_segment*)a->ptr)->length == page);
  assert(tg_dma_release(1, a->handle) < 0 && live_dmas == 1);
  live_dmas = 0; // IOServiceClose on a legacy dext.
  tg_dma_dispose();
  assert(!tg_allocations);
  printf("PASS: host page %zu, 4097 detached segments, zero data header, rollback, release retry, 160 live allocations, legacy close\n", page);
}
