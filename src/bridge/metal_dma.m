#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <unistd.h>
#include "metal_dma.h"

@interface TGMetalOwner : NSObject
@property(strong) id<MTLDevice> device;
@property(strong) id<MTLCommandQueue> queue;
@property(strong) id<MTLBuffer> shared;
@property(strong) id<MTLBuffer> peer;
@end
@implementation TGMetalOwner
@end

void *tg_metal_wrap(void *addr, size_t bytes) {
  @autoreleasepool {
    size_t page = (size_t)getpagesize();
    if (!addr || !bytes || (uintptr_t)addr % page || bytes % page) return NULL;
    TGMetalOwner *owner = [TGMetalOwner new];
    owner.device = MTLCreateSystemDefaultDevice();
    if (!owner.device.hasUnifiedMemory || bytes > owner.device.maxBufferLength) return NULL;
    owner.shared = [owner.device newBufferWithBytesNoCopy:addr length:bytes
                                                  options:MTLResourceStorageModeShared deallocator:nil];
    if (!owner.shared || owner.shared.contents != addr) return NULL;
    return (__bridge_retained void *)owner;
  }
}
void tg_metal_destroy(void *owner) { if (owner) CFBridgingRelease(owner); }
void *tg_metal_buffer(void *ref) { return (__bridge void *)((__bridge TGMetalOwner *)ref).shared; }

static int encode(TGMetalOwner *owner, id<MTLBuffer> peer, int mode, uint8_t value,
                  size_t sharedOffset, size_t peerOffset, size_t length, void **ticket) {
  if (!ticket) return EINVAL;
  *ticket = NULL;
  if (!owner || !length || sharedOffset > owner.shared.length || length > owner.shared.length-sharedOffset) return EINVAL;
  if (!peer) {
    if (!owner.peer) owner.peer = [owner.device newBufferWithLength:owner.shared.length options:MTLResourceStorageModePrivate];
    peer = owner.peer;
  }
  if (!peer) return ENOMEM;
  if (peerOffset > peer.length || length > peer.length-peerOffset) return EINVAL;
  if (!owner.queue) owner.queue = [owner.device newCommandQueue];
  id<MTLCommandBuffer> buffer = [owner.queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [buffer blitCommandEncoder];
  if (!blit) return EIO;
  if (mode == 2) [blit fillBuffer:peer range:NSMakeRange(peerOffset, length) value:value];
  else if (mode == 1) [blit copyFromBuffer:peer sourceOffset:peerOffset toBuffer:owner.shared destinationOffset:sharedOffset size:length];
  else [blit copyFromBuffer:owner.shared sourceOffset:sharedOffset toBuffer:peer destinationOffset:peerOffset size:length];
  [blit endEncoding];
  [buffer commit];
  *ticket = (__bridge_retained void *)buffer;
  return 0;
}

int tg_metal_wait(void *ticket) {
  @autoreleasepool {
    if (!ticket) return EINVAL;
    id<MTLCommandBuffer> command = (__bridge_transfer id<MTLCommandBuffer>)ticket;
    [command waitUntilCompleted];
    return command.status == MTLCommandBufferStatusCompleted ? 0 : EIO;
  }
}
int tg_metal_enqueue(void *ref, int to_shared, size_t offset, size_t length, void **ticket) {
  @autoreleasepool { return encode((__bridge TGMetalOwner *)ref, nil, !!to_shared, 0, offset, offset, length, ticket); }
}
int tg_metal_copy_range(void *ref, int to_shared, size_t offset, size_t length) {
  void *ticket = NULL;
  int rc = tg_metal_enqueue(ref, to_shared, offset, length, &ticket);
  return rc ? rc : tg_metal_wait(ticket);
}
int tg_metal_fill_private_range(void *ref, uint8_t value, size_t offset, size_t length) {
  @autoreleasepool {
    void *ticket = NULL;
    int rc = encode((__bridge TGMetalOwner *)ref, nil, 2, value, offset, offset, length, &ticket);
    return rc ? rc : tg_metal_wait(ticket);
  }
}
int tg_metal_fill_private(void *ref, uint8_t value) {
  return tg_metal_fill_private_range(ref, value, 0, ((__bridge TGMetalOwner *)ref).shared.length);
}
int tg_metal_copy(void *ref, int to_shared) {
  return tg_metal_copy_range(ref, to_shared, 0, ((__bridge TGMetalOwner *)ref).shared.length);
}
void *tg_metal_private(void *ref, size_t length) {
  @autoreleasepool {
    TGMetalOwner *owner = (__bridge TGMetalOwner *)ref;
    if (!length || length > owner.device.maxBufferLength) return NULL;
    id<MTLBuffer> peer = [owner.device newBufferWithLength:length options:MTLResourceStorageModePrivate];
    return (__bridge_retained void *)peer;
  }
}
void tg_metal_private_destroy(void *buffer) { if (buffer) CFBridgingRelease(buffer); }
int tg_metal_peer_blit(void *ref, void *peer, int to_shared, size_t shared_offset,
                       size_t peer_offset, size_t length, void **ticket) {
  @autoreleasepool {
    if (!peer) return EINVAL;
    return encode((__bridge TGMetalOwner *)ref, (__bridge id<MTLBuffer>)peer, !!to_shared, 0,
                  shared_offset, peer_offset, length, ticket);
  }
}
