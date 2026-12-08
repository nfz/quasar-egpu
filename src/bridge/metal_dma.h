#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Wraps caller-owned, host-page-aligned shared storage. Fence both GPUs before destroy/unmap.
 * Returns an opaque owner, or NULL on allocation/validation failure. */
void *tg_metal_wrap(void *addr, size_t bytes);
void tg_metal_destroy(void *owner);
/* Borrowed id<MTLBuffer>, valid only while owner lives. */
void *tg_metal_buffer(void *owner);
/* Benchmark helpers. Allocate a Metal-private peer lazily. 0 = success, errno on failure. */
int tg_metal_fill_private(void *owner, unsigned char value);
int tg_metal_copy(void *owner, int private_to_shared);
/* Region offsets are bytes within the shared slab and its private peer. */
int tg_metal_copy_range(void *owner, int to_shared, size_t offset, size_t length);
int tg_metal_fill_private_range(void *owner, uint8_t value, size_t offset, size_t length);
/* On success, each ticket must be consumed exactly once by tg_metal_wait. */
int tg_metal_enqueue(void *owner, int to_shared, size_t offset, size_t length, void **ticket);
int tg_metal_wait(void *ticket);
void *tg_metal_private(void *owner, size_t length);
void tg_metal_private_destroy(void *buffer);
int tg_metal_peer_blit(void *owner, void *peer, int to_shared, size_t shared_offset,
                       size_t peer_offset, size_t length, void **ticket);
#ifdef __cplusplus
}
#endif
