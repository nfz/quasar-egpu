/* The parent exports its own page to its child. The BAR variant maps read-only
 * and never dereferences device memory. Run it through run-hardware.py. */
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/mach_error.h>
#include <spawn.h>
#include <stdint.h>
extern char **environ;
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int step(const char *name, kern_return_t kr) {
  printf("%s: %s (0x%x)\n", name, mach_error_string(kr), kr);
  fflush(stdout);
  return kr != KERN_SUCCESS;
}

static int child_map(mach_vm_size_t page, vm_prot_t prot, int device) {
  mach_port_array_t rights = NULL;
  mach_msg_type_number_t count = 0;
  if (step("child lookup", mach_ports_lookup(mach_task_self(), &rights, &count))) return 1;
  if (count < 3 || !MACH_PORT_VALID(rights[2])) return 1;
  mach_vm_address_t mapped = 0;
  if (step("child maps named page", mach_vm_map(mach_task_self(), &mapped, page, 0,
      VM_FLAGS_ANYWHERE, rights[2], 0, FALSE, prot, prot, VM_INHERIT_NONE))) return 1;
  if (!device) *(volatile uint32_t *)(uintptr_t)mapped = 0x7e1305ae;
  return step("child unmap", mach_vm_deallocate(mach_task_self(), mapped, page));
}

int main(int argc, char **argv) {
  if (argc == 2 && (!strcmp(argv[1], "--child-ram") || !strcmp(argv[1], "--child-bar"))) {
    int bar = !strcmp(argv[1], "--child-bar");
    return child_map(getpagesize(), bar ? VM_PROT_READ : VM_PROT_READ|VM_PROT_WRITE, bar);
  }
  if (argc != 2 || (strcmp(argv[1], "--ram") && strcmp(argv[1], "--bar2-readonly"))) {
    fputs("usage: mach-entry --ram | --bar2-readonly\n", stderr);
    return 2;
  }
  int device = !strcmp(argv[1], "--bar2-readonly");
  vm_prot_t prot = device ? VM_PROT_READ : VM_PROT_READ | VM_PROT_WRITE;
  mach_vm_size_t page = (mach_vm_size_t)getpagesize(), length = 0;
  mach_vm_address_t address = 0;
  io_connect_t connection = IO_OBJECT_NULL;
  if (device) {
    if (!getenv("TINYGPU_HARDWARE_GUARDED")) return 2;
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceNameMatching("tinygpu"));
    if (!service) { puts("tinygpu service unavailable"); return 3; }
    kern_return_t kr = IOServiceOpen(service, mach_task_self(), 0, &connection);
    IOObjectRelease(service);
    if (step("IOServiceOpen", kr)) return 3;
    kr = IOConnectMapMemory64(connection, 2, mach_task_self(), &address, &length,
                              kIOMapAnywhere | kIOMapReadOnly | kIOMapInhibitCache);
    if (step("map BAR2 read-only", kr) || length < page) { IOServiceClose(connection); return 3; }
  } else {
    if (step("allocate private test page", mach_vm_allocate(mach_task_self(), &address, page, VM_FLAGS_ANYWHERE))) return 1;
    *(volatile uint32_t *)(uintptr_t)address = 0;
  }
  mach_port_t entry = MACH_PORT_NULL;
  memory_object_size_t exported = page;
  int status = 1;
  if (step("create named entry", mach_make_memory_entry_64(mach_task_self(), &exported, address, prot, &entry, MACH_PORT_NULL)) ||
      exported != page) goto out;
  mach_port_t ports[] = {MACH_PORT_NULL, MACH_PORT_NULL, entry};
  if (step("register right for child", mach_ports_register(mach_task_self(), ports, 3))) goto out;
  pid_t child = -1;
  char *child_args[] = {argv[0], device ? "--child-bar" : "--child-ram", NULL};
  if (posix_spawn(&child, argv[0], NULL, NULL, child_args, environ)) goto out;
  int ws;
  if (child < 0 || waitpid(child, &ws, 0) != child || !WIFEXITED(ws) || WEXITSTATUS(ws)) goto out;
  if (!device && *(volatile uint32_t *)(uintptr_t)address != 0x7e1305ae) goto out;
  puts(device ? "child mapped one BAR page read-only; register access untested" : "child store verified by parent");
  status = 0;
out:
  if (entry) mach_port_deallocate(mach_task_self(), entry);
  if (device) {
    IOConnectUnmapMemory64(connection, 2, mach_task_self(), address);
    IOServiceClose(connection);
  } else mach_vm_deallocate(mach_task_self(), address, page);
  return status;
}
