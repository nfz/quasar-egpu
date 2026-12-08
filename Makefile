SHARED := src/extra/usbgpu/tbgpu/installer/Shared
DEXT := src/extra/usbgpu/tbgpu/installer/TinyGPUDriverExtension
SDK := $(shell xcrun --sdk macosx --show-sdk-path)
CC := xcrun clang
CXX := xcrun clang++
PYTHON ?= $(shell command -v python3)
CFLAGS := -O3 -std=gnu11 -Wall -Wextra -Werror
FRAMEWORKS := -framework IOKit -framework CoreFoundation
HEADERS := $(SHARED)/ring.h $(SHARED)/tinygpu_dma_server.h $(SHARED)/tinygpu_dma_abi.h

.PHONY: all check check-metal dext host
all: build/tinygpu-server build/libtinygpu_ring.dylib build/libtinygpu_metal.dylib build/mach-entry
host: build/TinyGPU-host
dext:
	./build-dext.sh
build:
	mkdir -p $@
build/tinygpu-server: $(SHARED)/server.c $(HEADERS) | build
	$(CC) $(CFLAGS) -DTINYGPU_STANDALONE $< $(FRAMEWORKS) -o $@
build/libtinygpu_ring.dylib: $(SHARED)/ring_client.c $(SHARED)/ring.h | build
	$(CC) $(CFLAGS) -dynamiclib $< -o $@
build/libtinygpu_metal.dylib: src/bridge/metal_dma.m src/bridge/metal_dma.h | build
	$(CC) -O2 -Wall -Wextra -Werror -fobjc-arc -dynamiclib $< -framework Foundation -framework Metal -o $@
build/mach-entry: bench/mach_entry.c | build
	$(CC) $(CFLAGS) $< $(FRAMEWORKS) -o $@
build/dma-lifecycle: bench/dma_lifecycle.c $(HEADERS) | build
	$(CC) $(CFLAGS) $< $(FRAMEWORKS) -o $@
build/dma-parts: bench/dma_parts.cpp $(DEXT)/TinyGPUDMAParts.hpp $(SHARED)/tinygpu_dma_abi.h | build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $< -o $@
build/server.o: $(SHARED)/server.c $(HEADERS) | build
	$(CC) $(CFLAGS) -c $< -o $@
build/TinyGPU-host: $(SHARED)/TinyGPUApp.swift $(SHARED)/TinyGPUCLIRunner.swift $(SHARED)/TinyGPU-Bridging-Header.h build/server.o
	xcrun swiftc -parse-as-library -sdk "$(SDK)" -module-cache-path "$(CURDIR)/build/swift-cache" \
	   -import-objc-header $(SHARED)/TinyGPU-Bridging-Header.h $(filter %.swift,$^) build/server.o \
	   $(FRAMEWORKS) -framework SystemExtensions -o $@
check: all build/dma-lifecycle build/dma-parts
	build/dma-lifecycle
	build/dma-parts
	build/mach-entry --ram
	$(PYTHON) -B bench/check-dext-source.py
	$(PYTHON) -B bench/prepare_baseline.py
	@set -e; for test in $(sort $(filter-out bench/test_metal_blit.py,$(wildcard bench/test_*.py))); do $(PYTHON) -B "$$test"; done

check-metal: build/libtinygpu_metal.dylib
	caffeinate -i -s $(PYTHON) -B bench/test_metal_blit.py
