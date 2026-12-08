#ifndef TINYGPU_RING_H
#define TINYGPU_RING_H
#include <errno.h>
#include <os/os_sync_wait_on_address.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>

#define TG_RING_ABI 1u
#define TG_RING_MAGIC 0x54475231u
#define TG_RING_CAPACITY 256u
#define TG_WINDOW_OFFSET 65536u
#define TG_WINDOW_SIZE (64u << 20)
#define TG_MAPPING_SIZE (TG_WINDOW_OFFSET + TG_WINDOW_SIZE)
#define TG_POLL_MAX 65536u

enum tg_opcode { TG_READ = 1, TG_WRITE, TG_POLL, TG_WINDOW_TO_BAR, TG_BAR_TO_WINDOW };
typedef struct {
  uint32_t op, bar;
  uint64_t offset, value, mask, window_offset;
  uint32_t width, limit;
  int32_t status;
  uint32_t reserved;
} tg_op;

typedef struct {
  uint32_t magic, abi;
  _Alignas(128) _Atomic uint32_t head;
  _Atomic uint32_t producer_sleeping;
  _Alignas(128) _Atomic uint32_t tail;
  _Atomic uint32_t consumer_sleeping;
  _Atomic uint32_t closed;
  _Alignas(128) tg_op slots[TG_RING_CAPACITY];
} tg_ring;
_Static_assert(sizeof(tg_op) == 56, "ring ABI");
_Static_assert(sizeof(tg_ring) <= TG_WINDOW_OFFSET, "ring layout");
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "interprocess ring requires lock-free atomics");

static inline void tg_pause(void) {
#if defined(__aarch64__)
  __asm__ volatile("yield");
#elif defined(__x86_64__)
  __asm__ volatile("pause");
#endif
}
// Track a bounded active interval in time. The cost of a fixed count of YIELD
// instructions varies between Apple cores; a too-short interval parks both
// sides on every small request. A long idle settles at the minimum budget.
static inline bool tg_spin_changed(_Atomic uint32_t *word, uint32_t old, uint32_t *budget_us) {
  if (atomic_load_explicit(word, memory_order_acquire) != old) return true;
  uint64_t until = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + 1000ull * *budget_us;
  do {
    for (unsigned i = 0; i < 32; ++i) {
      if (atomic_load_explicit(word, memory_order_acquire) != old) {
        if (*budget_us < 64) *budget_us += 4;
        return true;
      }
      tg_pause();
    }
  } while (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < until);
  if (*budget_us > 8) *budget_us /= 2;
  return false;
}
static inline void tg_wait(_Atomic uint32_t *word, uint32_t value, uint64_t ns) {
  if (__builtin_available(macOS 14.4, *)) {
    os_sync_wait_on_address_with_timeout(word, value, sizeof(*word), OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                                         OS_CLOCK_MACH_ABSOLUTE_TIME, ns);
  } else {
    struct timespec short_sleep = {.tv_nsec = 100000};
    nanosleep(&short_sleep, NULL);
  }
}
static inline void tg_wake(_Atomic uint32_t *word) {
  if (__builtin_available(macOS 14.4, *))
    os_sync_wake_by_address_any(word, sizeof(*word), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
}

// Single producer per mapping. Return values are errno codes. On transport error
// close the connection; submitted writes might already have reached the device.
int tg_ring_submit(void *mapping, tg_op *ops, uint32_t count);
#endif
