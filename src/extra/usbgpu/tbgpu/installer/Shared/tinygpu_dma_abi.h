#ifndef TINYGPU_DMA_ABI_H
#define TINYGPU_DMA_ABI_H

#include <stdint.h>

// DriverKit user-client selectors. Socket command numbers are independent.
enum {
  TG_PREPARE_LEGACY = 3, TG_PREPARE_V2 = 4, TG_RELEASE_DMA = 5, TG_DMA_VERSION = 6,
  TG_FINISH_DMA_SESSION = 7,
  TG_DMA_ABI = 2, TG_MAX_DMA_SEGMENTS = 65536
};
#define TG_MAX_DMA_BYTES (32ULL << 30)
typedef struct { uint64_t address, length; } tg_dma_segment;

#endif
