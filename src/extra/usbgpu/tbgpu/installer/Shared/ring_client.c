#include "ring.h"

// The caller serializes all uses of this mapping, including its bulk window.
int tg_ring_submit(void *mapping, tg_op *ops, uint32_t count) {
  tg_ring *ring = mapping;
  if (!ring || !ops || !count || count > TG_RING_CAPACITY) return EINVAL;
  if (ring->magic != TG_RING_MAGIC || ring->abi != TG_RING_ABI) return EPROTO;
  if (atomic_load(&ring->closed)) return ECONNRESET;
  uint32_t head = atomic_load(&ring->head);
  if (atomic_load(&ring->tail) != head) return EBUSY;
  for (uint32_t i = 0; i < count; ++i) ring->slots[(head + i) % TG_RING_CAPACITY] = ops[i];
  uint32_t target = head + count;
  atomic_store(&ring->head, target);
  if (atomic_load(&ring->consumer_sleeping)) tg_wake(&ring->head);

  static _Thread_local uint32_t spin_us = 16;
  tg_spin_changed(&ring->tail, head, &spin_us);
  if (atomic_load(&ring->tail) != target) {
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    atomic_store(&ring->producer_sleeping, 1);
    uint32_t tail;
    while ((tail = atomic_load(&ring->tail)) != target) {
      if (atomic_load(&ring->closed) || clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start >= 30000000000ULL) {
        int err = atomic_load(&ring->closed) ? ECONNRESET : ETIMEDOUT;
        atomic_store(&ring->closed, 1);
        atomic_store(&ring->producer_sleeping, 0);
        return err;
      }
      tg_wait(&ring->tail, tail, 50000000);
    }
    atomic_store(&ring->producer_sleeping, 0);
  }
  for (uint32_t i = 0; i < count; ++i) ops[i] = ring->slots[(head + i) % TG_RING_CAPACITY];
  return 0;
}
