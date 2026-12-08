#ifndef TINYGPU_DMA_SERVER_H
#define TINYGPU_DMA_SERVER_H

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <IOKit/IOKitLib.h>
#include "tinygpu_dma_abi.h"

// Owned by the single serving thread and scoped to one IOServiceOpen connection.
typedef struct tg_dma_allocation {
  uint64_t handle, size;
  void *ptr;
  int fd, v2;
  uint32_t count;
  tg_dma_segment *segments;
  char name[32];
  struct tg_dma_allocation *next;
} tg_dma_allocation;

static tg_dma_allocation *tg_allocations;
static uint64_t tg_legacy_handle = 1;

static int tg_dma_available(io_connect_t conn) {
  uint64_t version = 0;
  uint32_t count = 1;
  return conn && IOConnectCallScalarMethod(conn, TG_DMA_VERSION, NULL, 0, &version, &count) == KERN_SUCCESS &&
         count == 1 && version == TG_DMA_ABI;
}

static void tg_dma_destroy(tg_dma_allocation *a) {
  if (a->ptr != MAP_FAILED) munmap(a->ptr, a->size);
  if (a->fd >= 0) close(a->fd);
  if (a->name[0]) shm_unlink(a->name);
  free(a->segments);
  free(a);
}

static tg_dma_allocation *tg_dma_create(uint64_t requested, size_t page) {
  if (!requested || requested > TG_MAX_DMA_BYTES || !page) return NULL;
  tg_dma_allocation *a = calloc(1, sizeof(*a));
  if (!a) return NULL;
  a->fd = -1;
  a->ptr = MAP_FAILED;
  a->size = ((requested + page - 1) / page) * page;
  char name[32];
  uint64_t nonce;
  arc4random_buf(&nonce, sizeof(nonce));
  snprintf(name, sizeof(name), "/tg-%016" PRIx64, nonce);
  a->fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
  if (a->fd < 0) goto fail;
  strlcpy(a->name, name, sizeof(a->name));
  // From here on, the fd is the sole capability for opening this object.
  if (shm_unlink(name) != 0) goto fail;
  a->name[0] = 0;
  if (fcntl(a->fd, F_SETFD, FD_CLOEXEC) || ftruncate(a->fd, a->size)) goto fail;
  a->ptr = mmap(NULL, a->size, PROT_READ | PROT_WRITE, MAP_SHARED, a->fd, 0);
  if (a->ptr != MAP_FAILED) return a;
fail:
  tg_dma_destroy(a);
  return NULL;
}

static int tg_dma_complete(io_connect_t conn, uint64_t handle) {
  return IOConnectCallScalarMethod(conn, TG_RELEASE_DMA, &handle, 1, NULL, NULL) == KERN_SUCCESS ? 0 : -1;
}

static int tg_dma_release(io_connect_t conn, uint64_t handle) {
  tg_dma_allocation **link = &tg_allocations;
  while (*link && (*link)->handle != handle) link = &(*link)->next;
  if (!*link || !(*link)->v2 || tg_dma_complete(conn, handle)) return -1;
  tg_dma_allocation *a = *link;
  *link = a->next;
  tg_dma_destroy(a);
  return 0;
}

static int tg_dma_table_valid(const tg_dma_allocation *a, int contiguous, size_t alignment) {
  if (!a->count || (contiguous && a->count != 1)) return 0;
  uint64_t left = a->size;
  for (uint32_t i = 0; i < a->count; i++) {
    const tg_dma_segment s = a->segments[i];
    if (!s.length || s.address % alignment || s.length % alignment || s.length > left ||
        s.address > UINT64_MAX - s.length) return 0;
    left -= s.length;
  }
  return left == 0;
}

static int tg_dma_prepare(io_connect_t conn, uint64_t requested, int contiguous,
    int legacy, tg_dma_allocation **out) {
  *out = NULL;
  int v2 = tg_dma_available(conn);
  if ((!legacy && !v2) || (contiguous != 0 && contiguous != 1)) return -1;
  size_t page = (size_t)getpagesize();
  tg_dma_allocation *a = tg_dma_create(requested, page);
  if (!a) return -1;
  a->v2 = v2;

  uint64_t slots = a->size / page;
  if (slots < 512) slots = 512; // Out-of-line IOMemoryDescriptor on Darwin.
  if (slots > TG_MAX_DMA_SEGMENTS) slots = TG_MAX_DMA_SEGMENTS;
  if (!v2) slots = 512;
  size_t bytes = slots * sizeof(*a->segments);
  a->segments = calloc(slots, sizeof(*a->segments));
  if (!a->segments) goto fail;
  if (v2) {
    uint64_t in[2] = {(uintptr_t)a->ptr, a->size}, scalars[2] = {0};
    uint32_t nscalar = 2;
    if (IOConnectCallMethod(conn, TG_PREPARE_V2, in, 2, NULL, 0,
                            scalars, &nscalar, a->segments, &bytes) != KERN_SUCCESS) goto fail;
    a->handle = scalars[0];
    if (nscalar == 2 && a->handle && scalars[1] <= slots && scalars[1] <= bytes / sizeof(*a->segments))
      a->count = (uint32_t)scalars[1];
  } else {
    if (!tg_legacy_handle ||
        IOConnectCallStructMethod(conn, TG_PREPARE_LEGACY, a->ptr, a->size, a->segments, &bytes) != KERN_SUCCESS)
      goto fail;
    a->handle = tg_legacy_handle++;
    const size_t received = bytes / sizeof(*a->segments);
    while (a->count < slots && a->count < received && a->segments[a->count].length) a->count++;
    if (a->count == slots || a->count == received) a->count = 0; // No terminator.
  }
  // From this point the dext may own a live DMA mapping, even if validation
  // fails. On an old dext only IOServiceClose can drop it.
  a->next = tg_allocations;
  tg_allocations = a;
  if (!tg_dma_table_valid(a, contiguous, v2 ? page : 4096)) goto rollback;
  if (legacy) {
    size_t span = a->count * sizeof(*a->segments);
    if (span + sizeof(*a->segments) > a->size) goto rollback;
    memcpy(a->ptr, a->segments, span);
    memset((char *)a->ptr + span, 0, sizeof(*a->segments));
  }
  *out = a;
  return 0;
rollback:
  if (a->v2 && a->handle) (void)tg_dma_release(conn, a->handle);
  return -1;
fail:
  tg_dma_destroy(a);
  return -1;
}

static int tg_dma_map(io_connect_t conn, uint64_t size, int contiguous, tg_dma_allocation **out) {
  return tg_dma_prepare(conn, size, contiguous, 0, out);
}

static int tg_dma_map_legacy(io_connect_t conn, uint64_t size, int contiguous, tg_dma_allocation **out) {
  return tg_dma_prepare(conn, size, contiguous, 1, out);
}

// Call after an explicit successful fence acknowledgement or after IOServiceClose.
static void tg_dma_dispose(void) {
  while (tg_allocations) {
    tg_dma_allocation *a = tg_allocations;
    tg_allocations = a->next;
    tg_dma_destroy(a);
  }
  tg_legacy_handle = 1;
}

static int tg_dma_finish(io_connect_t conn) {
  if (IOConnectCallScalarMethod(conn, TG_FINISH_DMA_SESSION, NULL, 0, NULL, NULL) != KERN_SUCCESS)
    return -1;
  tg_dma_dispose();
  return 0;
}

#endif
