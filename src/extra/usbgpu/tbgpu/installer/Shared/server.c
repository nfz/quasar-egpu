#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/IOMapTypes.h>
#include <IOKit/IOMessage.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>

#include "ring.h"
#include "tinygpu_dma_server.h"

enum {
  CMD_MAP_BAR = 1, CMD_MAP_SYSMEM_FD = 2, CMD_CFG_READ = 3, CMD_CFG_WRITE = 4,
  CMD_RESET = 5, CMD_MMIO_READ = 6, CMD_MMIO_WRITE = 7, CMD_RESIZE_BAR = 11,
  CMD_RING_OPEN = 12, CMD_MAP_DMA_V2 = 13, CMD_UNMAP_DMA = 14, CMD_CAPS = 15, CMD_FINISH_DMA = 16,
};
typedef struct { uint8_t cmd; uint32_t dev_id, bar; uint64_t arg0, arg1, arg2; } __attribute__((packed)) request_t;
typedef struct { uint8_t status; uint64_t resp0, resp1; } __attribute__((packed)) response_t;
_Static_assert(sizeof(request_t) == 33 && sizeof(response_t) == 17, "socket ABI");

typedef struct {
  mach_vm_address_t addr;
  mach_vm_size_t size;
  bool vram, wc;
} bar_mapping;
typedef struct {
  int fd;
  bool mock;
  io_connect_t conn;
  io_object_t notification;
  IONotificationPortRef port;
  dispatch_queue_t notify_queue;
  IOPMAssertionID assertion;
  pthread_mutex_t device_lock;
  _Atomic bool stopping;
  tg_ring *ring;
  pthread_t worker;
  bar_mapping bars[6];
  uint8_t config[4096]; // RAM backend only.
  void *scratch;
} session;

static bool read_exact(int fd, void *buf, size_t len) {
  uint8_t *p = buf;
  while (len) {
    ssize_t n = recv(fd, p, len, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    p += n;
    len -= (size_t)n;
  }
  return true;
}
static bool write_exact(int fd, const void *buf, size_t len) {
  const uint8_t *p = buf;
  while (len) {
    ssize_t n = send(fd, p, len, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    p += n;
    len -= (size_t)n;
  }
  return true;
}
static bool respond(int fd, response_t r, int pass_fd) {
  if (pass_fd < 0) return write_exact(fd, &r, sizeof(r));
  union { struct cmsghdr align; char bytes[CMSG_SPACE(sizeof(int))]; } control = {0};
  struct iovec iov = {&r, sizeof(r)};
  struct msghdr msg = {.msg_iov = &iov, .msg_iovlen = 1, .msg_control = control.bytes,
                       .msg_controllen = sizeof(control.bytes)};
  struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
  c->cmsg_level = SOL_SOCKET;
  c->cmsg_type = SCM_RIGHTS;
  c->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(c), &pass_fd, sizeof(pass_fd));
  ssize_t n;
  do n = sendmsg(fd, &msg, 0); while (n < 0 && errno == EINTR);
  return n > 0 && write_exact(fd, (uint8_t *)&r + n, sizeof(r) - (size_t)n);
}

static void on_disconnect(void *ref, io_service_t svc, uint32_t msg, void *arg) {
  (void)svc; (void)arg;
  if (msg == kIOMessageServiceIsTerminated) {
    session *s = ref;
    atomic_store(&s->stopping, true);
    shutdown(s->fd, SHUT_RDWR);
  }
}
static bool open_device(session *s) {
  if (s->mock) {
    uint32_t id = 0x75501002, bar0 = 0x0c;
    memcpy(s->config, &id, sizeof(id));
    memcpy(s->config + 0x10, &bar0, sizeof(bar0));
    return true;
  }
  if (IOPMAssertionCreateWithName(kIOPMAssertionTypePreventUserIdleSystemSleep, kIOPMAssertionLevelOn,
                                  CFSTR("Active TinyGPU client"), &s->assertion) != kIOReturnSuccess) return false;
  io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceNameMatching("tinygpu"));
  if (!svc) return false;
  s->notify_queue = dispatch_queue_create("org.tinygrad.tinygpu.disconnect", DISPATCH_QUEUE_SERIAL);
  s->port = IONotificationPortCreate(kIOMainPortDefault);
  kern_return_t kr = kIOReturnNoResources;
  if (s->port && s->notify_queue) {
    IONotificationPortSetDispatchQueue(s->port, s->notify_queue);
    kr = IOServiceAddInterestNotification(s->port, svc, kIOGeneralInterest, on_disconnect, s, &s->notification);
    if (kr == KERN_SUCCESS) kr = IOServiceOpen(svc, mach_task_self(), 0, &s->conn);
  }
  IOObjectRelease(svc);
  return kr == KERN_SUCCESS;
}

static int cfg(session *s, bool write, uint64_t offset, uint64_t width, uint64_t *value) {
  if ((width != 1 && width != 2 && width != 4) || offset % width || offset > 4096 - width) return EINVAL;
  if (s->mock) {
    if (write) memcpy(s->config + offset, value, width);
    else { *value = 0; memcpy(value, s->config + offset, width); }
    return 0;
  }
  uint64_t in[] = {offset, width, *value};
  uint32_t count = 1;
  return IOConnectCallScalarMethod(s->conn, write ? 1 : 0, in, write ? 3 : 2,
                                   write ? NULL : value, write ? NULL : &count) == KERN_SUCCESS ? 0 : EIO;
}

static int map_bar(session *s, uint32_t index, response_t *response) {
  if (index >= 6) return EINVAL;
  bar_mapping *bar = &s->bars[index];
  if (!bar->addr) {
    uint64_t attributes = 0, id = 0;
    bool vram = index == 0 && !cfg(s, false, 0, 4, &id) &&
                (id == 0x75501002 || id == 0x75511002) &&
                !cfg(s, false, 0x10, 4, &attributes) && (attributes & 9) == 8;
    if (s->mock) {
      if (index != 0 && index != 2 && index != 5) return ENODEV;
      size_t size = index == 0 ? TG_WINDOW_SIZE : 65536;
      void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
      if (ptr == MAP_FAILED) return errno;
      *bar = (bar_mapping){(mach_vm_address_t)ptr, size, vram, vram};
    } else {
      bool wc = vram;
      IOOptionBits policy = wc ? kIOMapWriteCombineCache : kIOMapInhibitCache;
      mach_vm_address_t addr = 0;
      mach_vm_size_t size = 0;
      kern_return_t kr = IOConnectMapMemory64(s->conn, index, mach_task_self(), &addr, &size, kIOMapAnywhere | policy);
      // A rejected WC request must not select the wide-write fast path.
      if (kr != KERN_SUCCESS && vram) {
        wc = false;
        addr = size = 0;
        fprintf(stderr, "BAR0 WC mapping refused (%#x), retrying inhibited\n", kr);
        kr = IOConnectMapMemory64(s->conn, index, mach_task_self(), &addr, &size, kIOMapAnywhere | kIOMapInhibitCache);
      }
      if (kr != KERN_SUCCESS) return EIO;
      *bar = (bar_mapping){addr, size, vram, wc};
    }
  }
  response->resp0 = bar->addr; // historical wire value, usable only in the server.
  response->resp1 = bar->size;
  return 0;
}
static void io_barrier(void) {
#if defined(__aarch64__)
  __asm__ volatile("dmb sy" ::: "memory");
#else
  atomic_thread_fence(memory_order_seq_cst);
#endif
}
static void write_vram(volatile uint8_t *dst, const uint8_t *src, size_t len) {
  while (len && ((uintptr_t)dst & 15)) { *dst++ = *src++; --len; }
#if defined(__aarch64__)
  while (len >= 32) {
    __asm__ volatile("ldp q0, q1, [%0]\n\tstp q0, q1, [%1]" ::
                     "r"(src), "r"(dst) : "v0", "v1", "memory");
    src += 32;
    dst += 32;
    len -= 32;
  }
#endif
  while (len >= 4) {
    uint32_t x;
    memcpy(&x, src, 4);
    *(volatile uint32_t *)dst = x;
    src += 4; dst += 4; len -= 4;
  }
  while (len--) *dst++ = *src++;
}
static int check_region(session *s, uint32_t index, uint64_t off, uint64_t n) {
  if (index >= 6 || n > TG_WINDOW_SIZE) return EINVAL;
  bar_mapping *b = &s->bars[index];
  if (!b->addr || off > b->size || n > b->size - off) return ERANGE;
  if (!b->vram && ((off | n) & 3)) return EINVAL;
  if (index == 2 && n == 8 && (off & 7)) return EINVAL;
  return 0;
}
// For registers the access width is always 32 bits, except the naturally
// aligned 64-bit AQL doorbell transaction on BAR2. Wide stores are VRAM-only.
static int bar_copy(session *s, uint32_t index, uint64_t off, uint8_t *host, uint32_t n, bool write) {
  int err = check_region(s, index, off, n);
  if (err) return err;
  bar_mapping *b = &s->bars[index];
  volatile uint8_t *dev = (volatile uint8_t *)(b->addr + off);
  io_barrier();
  if (write && b->wc) {
    write_vram(dev, host, n);
  } else if (index == 2 && n == 8 && !(off & 7)) {
    uint64_t v;
    if (write) { memcpy(&v, host, 8); *(volatile uint64_t *)dev = v; }
    else { v = *(volatile uint64_t *)dev; memcpy(host, &v, 8); }
  } else {
    // Byte prologue/tail can only occur on a prefetchable VRAM mapping.
    while (n && ((uintptr_t)dev & 3)) {
      if (write) *dev++ = *host++; else *host++ = *dev++;
      --n;
    }
    while (n >= 4) {
      uint32_t v;
      if (write) { memcpy(&v, host, 4); *(volatile uint32_t *)dev = v; }
      else { v = *(volatile uint32_t *)dev; memcpy(host, &v, 4); }
      dev += 4; host += 4; n -= 4;
    }
    while (n--) {
      if (write) *dev++ = *host++; else *host++ = *dev++;
    }
  }
  io_barrier();
  return 0;
}
static int execute(session *s, tg_op *op) {
  if (atomic_load(&s->stopping)) return ENODEV;
  if (op->op == TG_WINDOW_TO_BAR || op->op == TG_BAR_TO_WINDOW) {
    if (op->window_offset > TG_WINDOW_SIZE || op->width > TG_WINDOW_SIZE - op->window_offset) return ERANGE;
    uint8_t *host = (uint8_t *)s->ring + TG_WINDOW_OFFSET + op->window_offset;
    return bar_copy(s, op->bar, op->offset, host, op->width, op->op == TG_WINDOW_TO_BAR);
  }
  if (op->width != 4 && op->width != 8) return EINVAL;
  if (op->op == TG_WRITE) return bar_copy(s, op->bar, op->offset, (uint8_t *)&op->value, op->width, true);
  if (op->op != TG_READ && op->op != TG_POLL) return EINVAL;
  uint64_t expected = op->value & op->mask;
  uint32_t limit = op->op == TG_READ ? 1 : op->limit;
  if (!limit || limit > TG_POLL_MAX) return EINVAL;
  for (uint32_t i = 0; i < limit; ++i) {
    if (atomic_load(&s->stopping)) return ENODEV;
    op->value = 0;
    int err = bar_copy(s, op->bar, op->offset, (uint8_t *)&op->value, op->width, false);
    if (err || op->op == TG_READ || (op->value & op->mask) == expected) return err;
  }
  return ETIMEDOUT;
}
static void *consume(void *ref) {
  session *s = ref;
  tg_ring *r = s->ring;
  uint32_t tail = 0, spin_us = 32;
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
  while (!atomic_load(&s->stopping) && !atomic_load(&r->closed)) {
    uint32_t head = atomic_load_explicit(&r->head, memory_order_acquire);
    if (tail == head) {
      if (tg_spin_changed(&r->head, tail, &spin_us)) continue;
      atomic_store(&r->consumer_sleeping, 1);
      if (!atomic_load(&s->stopping) && atomic_load(&r->head) == tail) tg_wait(&r->head, tail, 1000000000);
      atomic_store(&r->consumer_sleeping, 0);
      continue;
    }
    if (head - tail > TG_RING_CAPACITY) break;
    pthread_mutex_lock(&s->device_lock);
    while (tail != head && !atomic_load(&s->stopping)) {
      tg_op *slot = &r->slots[tail % TG_RING_CAPACITY];
      tg_op local = *slot;
      local.status = execute(s, &local);
      *slot = local;
      ++tail;
    }
    pthread_mutex_unlock(&s->device_lock);
    atomic_store(&r->tail, tail);
    if (atomic_load(&r->producer_sleeping)) tg_wake(&r->tail);
  }
  atomic_store(&r->closed, 1);
  tg_wake(&r->tail);
  return NULL;
}

static int open_ring(session *s) {
  if (s->ring) { errno = EALREADY; return -1; }
  char name[32];
  snprintf(name, sizeof(name), "/tgq-%08x%08x", arc4random(), arc4random());
  int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
  if (fd < 0) return -1;
  if (shm_unlink(name) || ftruncate(fd, TG_MAPPING_SIZE)) goto fail;
  void *p = mmap(NULL, TG_MAPPING_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) goto fail;
  s->ring = p;
  s->ring->abi = TG_RING_ABI;
  s->ring->magic = TG_RING_MAGIC;
  atomic_init(&s->ring->head, 0);
  atomic_init(&s->ring->tail, 0);
  atomic_init(&s->ring->consumer_sleeping, 0);
  atomic_init(&s->ring->producer_sleeping, 0);
  atomic_init(&s->ring->closed, 0);
  if (!pthread_create(&s->worker, NULL, consume, s)) return fd;
  munmap(p, TG_MAPPING_SIZE);
  s->ring = NULL;
fail:
  close(fd);
  return -1;
}

static bool serve_request(session *s, const request_t *q) {
  response_t r = {0};
  int pass_fd = -1;
  tg_dma_allocation *dma = NULL;
  uint64_t val = q->arg2;
  int err = 0;
  // Legacy posted writes have no reply. Invalid framing ends the session.
  if (q->cmd == CMD_MMIO_READ || q->cmd == CMD_MMIO_WRITE) {
    if (q->arg1 > TG_WINDOW_SIZE) {
      if (q->cmd == CMD_MMIO_WRITE) return false;
      return respond(s->fd, (response_t){.status = 1}, -1);
    }
    if (!s->scratch) s->scratch = malloc(TG_WINDOW_SIZE);
    if (!s->scratch) return false;
    if (q->cmd == CMD_MMIO_WRITE && !read_exact(s->fd, s->scratch, (size_t)q->arg1)) return false;
  }

  pthread_mutex_lock(&s->device_lock);
  switch (q->cmd) {
  case CMD_CAPS:
    r.resp0 = TG_RING_ABI;
    r.resp1 = 1 | (s->mock ? 4 : (tg_dma_available(s->conn) ? 2 : 0));
    break;
  case CMD_MAP_BAR:
    err = map_bar(s, q->bar, &r);
    break;
  case CMD_RING_OPEN:
    if (q->arg0 != TG_RING_ABI || (pass_fd = open_ring(s)) < 0) err = EINVAL;
    r.resp0 = TG_MAPPING_SIZE;
    r.resp1 = TG_WINDOW_OFFSET;
    break;
  case CMD_MAP_DMA_V2:
  case CMD_MAP_SYSMEM_FD:
    if (s->mock || q->arg1 > 1) { err = EINVAL; break; }
    err = q->cmd == CMD_MAP_DMA_V2 ? tg_dma_map(s->conn, q->arg0, (int)q->arg1, &dma) :
                                      tg_dma_map_legacy(s->conn, q->arg0, (int)q->arg1, &dma);
    if (!err) { r.resp0 = dma->size; r.resp1 = dma->handle; pass_fd = dma->fd; }
    break;
  case CMD_UNMAP_DMA:
    err = s->mock ? EINVAL : tg_dma_release(s->conn, q->arg0);
    break;
  case CMD_FINISH_DMA:
    // The caller explicitly certifies all reachable GPU queues have stopped.
    // EOF and device removal cannot establish that condition.
    err = s->mock || !tg_dma_available(s->conn) ? ENOTSUP : tg_dma_finish(s->conn);
    break;
  case CMD_CFG_READ:
  case CMD_CFG_WRITE:
    err = cfg(s, q->cmd == CMD_CFG_WRITE, q->arg0, q->arg1, &val);
    if (q->cmd == CMD_CFG_READ) r.resp0 = val;
    break;
  case CMD_RESIZE_BAR:
    break;
  case CMD_RESET:
    if (!s->mock && IOConnectCallScalarMethod(s->conn, 2, NULL, 0, NULL, NULL) != KERN_SUCCESS) err = EIO;
    break;
  case CMD_MMIO_READ:
  case CMD_MMIO_WRITE:
    err = bar_copy(s, q->bar, q->arg0, s->scratch, (uint32_t)q->arg1, q->cmd == CMD_MMIO_WRITE);
    r.resp0 = q->arg1;
    break;
  default:
    err = ENOTSUP;
    break;
  }
  pthread_mutex_unlock(&s->device_lock);
  if (q->cmd == CMD_MMIO_WRITE) return err == 0;
  if (err) r = (response_t){.status = 1};
  bool ok = respond(s->fd, r, pass_fd);
  if (pass_fd >= 0 && q->cmd == CMD_RING_OPEN) close(pass_fd);
  if (!ok || err) return ok;
  if (q->cmd == CMD_MMIO_READ) return write_exact(s->fd, s->scratch, (size_t)q->arg1);
  if (q->cmd == CMD_MAP_DMA_V2) {
    uint32_t count = dma->count;
    return write_exact(s->fd, &count, sizeof(count)) && write_exact(s->fd, dma->segments, count * sizeof(*dma->segments));
  }
  return true;
}

static void queue_barrier(void *unused) { (void)unused; }
static void cleanup(session *s) {
  atomic_store(&s->stopping, true);
  if (s->ring) {
    atomic_store(&s->ring->closed, 1);
    // Invalidate the exact slept-on value as well as waking an existing waiter.
    atomic_fetch_add(&s->ring->head, 1);
    tg_wake(&s->ring->head);
    tg_wake(&s->ring->tail);
    pthread_join(s->worker, NULL);
    munmap(s->ring, TG_MAPPING_SIZE);
  }
  if (s->notification) IOObjectRelease(s->notification);
  if (s->port) IONotificationPortDestroy(s->port);
  if (s->notify_queue) {
    dispatch_sync_f(s->notify_queue, NULL, queue_barrier);
    dispatch_release(s->notify_queue);
  }
  for (unsigned i = 0; i < 6; ++i) {
    if (!s->bars[i].addr) continue;
    if (s->mock) munmap((void *)s->bars[i].addr, s->bars[i].size);
    else IOConnectUnmapMemory64(s->conn, i, mach_task_self(), s->bars[i].addr);
  }
  if (s->conn) { IOServiceClose(s->conn); tg_dma_dispose(); }
  if (s->assertion) IOPMAssertionRelease(s->assertion);
  free(s->scratch);
  pthread_mutex_destroy(&s->device_lock);
}
static void handle_client(int fd, bool mock) {
  session s = {.fd = fd, .mock = mock};
  if (pthread_mutex_init(&s.device_lock, NULL)) return;
  if (open_device(&s)) {
    request_t req;
    while (!atomic_load(&s.stopping) && read_exact(fd, &req, sizeof(req)) && serve_request(&s, &req)) {}
  } else {
    // Wait for a real request so an fd-returning caller sees a framed error.
    request_t req;
    if (read_exact(fd, &req, sizeof(req))) {
      const char *msg = "Cannot acquire TinyGPU driver or idle-sleep assertion";
      if (respond(fd, (response_t){.status = 1, .resp0 = strlen(msg)}, -1)) write_exact(fd, msg, strlen(msg));
    }
  }
  cleanup(&s);
}
static int serve(const char *path, bool mock) {
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  if (!path || !*path || strlen(path) >= sizeof(addr.sun_path)) {
    fprintf(stderr, "Invalid socket path\n");
    return 1;
  }
  memcpy(addr.sun_path, path, strlen(path) + 1);
  int server = socket(AF_UNIX, SOCK_STREAM, 0);
  if (server < 0) { perror("socket"); return 1; }
  fcntl(server, F_SETFD, FD_CLOEXEC);
  // Refuse to remove another listener or an unrelated file.
  mode_t previous = umask(0077);
  int bound = bind(server, (struct sockaddr *)&addr, sizeof(addr));
  umask(previous);
  if (bound < 0) { perror("bind"); close(server); return 1; }
  if (listen(server, 1)) { perror("listen"); close(server); unlink(path); return 1; }
  fprintf(stderr, "TinyGPU %s listening on %s\n", mock ? "RAM backend" : "driver backend", path);
  for (;;) {
    int fd = accept(server, NULL, NULL);
    if (fd < 0) { if (errno == EINTR) continue; perror("accept"); break; }
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    int on = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
    uid_t uid; gid_t gid;
    if (!getpeereid(fd, &uid, &gid) && uid == geteuid()) handle_client(fd, mock);
    close(fd);
  }
  close(server);
  unlink(path);
  return 1;
}
int run_server(const char *path) { return serve(path, false); }

#ifdef TINYGPU_STANDALONE
int main(int argc, char **argv) {
  if (argc == 3 && !strcmp(argv[1], "--simulate")) return serve(argv[2], true);
  if (argc == 2) return run_server(argv[1]);
  fprintf(stderr, "usage: %s [--simulate] SOCKET\n", argv[0]);
  return 2;
}
#endif
