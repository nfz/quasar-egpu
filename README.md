<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quasar-egpu-lockup-dark.png">
    <img src="docs/assets/quasar-egpu-lockup-light.png" alt="Quasar / egpu" width="420">
  </picture>
</p>

<p align="center">
  <b>English</b> · <a href="README_CN.md">简体中文</a> · <a href="https://github.com/nfz/quasar">quasar</a> · <a href="https://github.com/nfz/quasar-kernels">quasar-kernels</a> · <a href="https://github.com/nfz/quasar-theory">quasar-theory</a>
</p>

Quasar-eGPU is a user-space AMD eGPU driver overlay, transport layer, and zero-copy Metal DMA bridge for Apple Silicon Macs over Thunderbolt / USB4, built on top of [tinygrad](https://github.com/tinygrad/tinygrad) and TinyGPU. It was developed and tested on an **Apple M5 Ultra (256 GiB, macOS)** connected to an **AMD Radeon AI PRO R9700 32 GiB (`gfx1201`, PCI `1002:7551`)** in a Thunderbolt 5 PCIe enclosure (USB4 v2, 80 Gb/s), without official macOS AMD eGPU drivers or ROCm.

It works in two layers:
1. **Non-invasive Python overlay (`tinygpu_overlay.py`)** on top of an already-installed signed TinyGPU v1 service—no re-signing, no kexts, and no replacement of `TinyGPU.app`.
2. **Next-generation SPSC command ring, server, Swift host, and DriverKit patches** (`src/extra/usbgpu/tbgpu/installer/` and `patches/`), including an Objective-C/Python zero-copy `Metal <-> TinyGPU` shared-page bridge (`src/bridge/metal_dma.{h,m,py}`).

## What this fixes and adds

### 1. Thunderbolt stability, recovery, and R9700 SMU v14 control

- **Per-engine soft recovery without `mode1_reset` (`AMDev._soft_recover_dirty_session`):** On Thunderbolt bridges, a full-card `mode1_reset` after an unclean process exit often drops the PSP firmware mailbox. When a dirty previous session is detected (`regSCRATCH_REG6 != 0` or a page-table fault), Quasar-eGPU stops and resets `SDMA0`, drains and re-initializes `MEC`/`PFP`/`ME`, clears `GC`/`MM` fault bits and the `ENG17` semaphore, and rebinds `MMHUB + IH + GCHUB` without resetting the card (`dirty_soft_recovered: true` verified on live R9700).
- **Large `BAR0` write MMHUB timeout fix:** Continuous unpaced 4-byte posted writes to non-WC `BAR0` over v1 `server.c` can overflow the R9700 `NBIF`/`UMC` credit queue, causing `MMHUB` timeouts and zeroed Discovery headers. `APLRemotePCIDevice._bulk_write` automatically chunks v1 `BAR0` writes above `64 KiB` with a `4 B` readback drain per chunk, leaving `4 KiB` page-table updates untouched.
- **256 MiB Small-BAR isolation and coalesced unmap (`batch_edit()`):** Reserves `[96..256 MiB)` (`160 MiB`) for CPU-visible BAR0 allocations while steering large model weights into high VRAM above `256 MiB` (verified with `24 GiB` across 48 slabs on live R9700), coalescing multi-slab unmaps into a single `GC`/`MM` TLB flush.
- **R9700 SMU v14 compute profile and live telemetry ([`bench/smu_telemetry.py`](bench/smu_telemetry.py)):** Disables `ATHUB_MMHUB_PG` and `AllowGfxOff`, enables `WORKLOAD_PPLIB_COMPUTE_BIT` and hard `UCLK`/`FCLK` floors, and reads real-time clocks, board power (`300 W` PPT), edge/hotspot/memory/VR temperatures, and fan RPM via `TABLE_SMU_METRICS = 5` ([sample telemetry](results/smu14-live-telemetry.json)).

### 2. DMA allocation speed and zero-copy Metal bridge

<p align="center">
  <img src="docs/assets/egpu_benchmarks.png" alt="Quasar-eGPU transport, DMA allocation, and zero-copy Metal shared page benchmarks" width="96%">
  <br>
  <sub>Measured on Apple M5 Ultra (256 GiB) + Thunderbolt 5 AMD R9700 (1002:7551); Panel B measured on local RAM BAR backend.</sub>
</p>

Measured on an Apple M5 Ultra (256 GiB, 16 KiB host pages) against the installed signed `org.tinygrad.tinygpu.driver2` v1 service:

| Operation | Upstream client p50 | Quasar-eGPU p50 | Ratio |
| --- | ---: | ---: | ---: |
| 8 MiB cold DMA allocation | 3.415 ms | 0.457 ms | 7.47× |
| 64 MiB cold DMA allocation | 20.045 ms | 1.735 ms | 11.56× |
| 1,000 real packets + completion fence | 16.36 ms | 0.138 ms | 118.6× |
| Full warm device open (median of 3) | 216.52 ms | 154.33 ms | 1.40× |

Zero-copy `Metal <-> TinyGPU` shared pages via `tg_metal_wrap()` / `MetalDMA` (`src/bridge/metal_dma.{h,m,py}`), verified byte-for-byte with identical `MTLBuffer.contents` and `mmap` virtual addresses:

| Metal blit on M5 Ultra | Size | p50 latency | Median GB/s | Peak GB/s |
| --- | ---: | ---: | ---: | ---: |
| Metal private → TinyGPU shared page | 8 MiB | 155.08 µs | 54.09 | 70.10 |
| TinyGPU shared page → Metal private | 8 MiB | 158.29 µs | 52.99 | 73.18 |
| Metal private → TinyGPU shared page | 64 MiB | 274.38 µs | 244.59 | 279.09 |
| TinyGPU shared page → Metal private | 64 MiB | 294.92 µs | 227.55 | 279.23 |

### 3. Lock-free SPSC command ring and DriverKit v2 work

Measured between two local processes against the new server's RAM BAR backend (v1 socket vs v2 lock-free shared-memory ring):

| Operation | v1 p50 / p95 | Ring p50 / p95 | p50 speedup |
| --- | ---: | ---: | ---: |
| 4-byte read | 5.666 / 16.375 µs | 0.584 / 0.667 µs | 9.70× |
| 4-byte write + readback | 9.646 / 19.584 µs | 0.666 / 0.709 µs | 14.48× |
| 32 consecutive writes + readback | 23.667 / 29.917 µs | 1.083 / 1.458 µs | 21.85× |

**Scope note:** The v2 DriverKit `.dext` C++ sources compile offline (`bench/check-dext-source.py`), and the new server/Swift host build cleanly (`make all host`), while final IIG generation, bundle linking, and Apple DriverKit entitlements signing require a full Xcode installation and appropriate signing certificates. All live R9700 hardware results in [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) were verified on the existing signed TinyGPU v1 service using the Python overlay and C/Metal bridge.

## Quick start

### 1. Build native components and run offline regression tests

All unit tests run offline using the local RAM BAR backend and fault injection—no eGPU hardware is touched:

```sh
git clone https://github.com/nfz/quasar-egpu.git
cd quasar-egpu

# Point to a local tinygrad checkout (reference commit 33cd373ad35371ccb483c9645d0c0637a04debc2)
export TINYGRAD_REFERENCE=/path/to/tinygrad

make all host
make check
```

### 2. Use the non-invasive overlay in Python

Call `tinygpu_overlay.activate()` before importing `tinygrad`:

```python
import os
os.environ.update({
    "DEV": "PCI+AMD",
    "APL_REMOTE_SOCK": "/tmp/tinygpu_r9700.sock",
    "TINYGPU_NO_MODE1_RESET": "1",
    "TINYGPU_SMU_COMPUTE_PROFILE": "1",
    "TINYGPU_SMU_HARD_UCLK": "1",
    "TINYGPU_SMU_DISABLE_MMHUB_PG": "1",
    "TINYGPU_DISALLOW_GFXOFF": "1",
    "TINYGPU_SMALL_MAX": "0",
    "AMD_USB_POLL_US": "0",
    "PARALLEL": "0",
})

import tinygpu_overlay
tinygpu_overlay.activate()

from tinygrad import Device
dev = Device["AMD"]
```

Read live R9700 SMU v14 telemetry (clocks, power, temperatures, fan):

```sh
python3 -B bench/smu_telemetry.py
```

## Repository layout

```text
quasar-egpu/
├── tinygpu_overlay.py      # Non-invasive runtime overlay activator (before importing tinygrad)
├── Makefile                # Builds server, ring dylib, Metal DMA bridge dylib, Swift host, offline tests
├── build-dext.sh           # DriverKit .dext build script (requires full Xcode + DriverKit SDK)
├── src/
│   ├── bridge/             # Zero-copy Metal <-> TinyGPU shared-page bridge (metal_dma.{h,m,py}, metal_pipeline.py)
│   ├── tinygrad/           # Patched AMD runtime, AMDev soft recovery, SMU v14, Small-BAR VM, ring transport
│   └── extra/usbgpu/tbgpu/ # New SPSC command ring server, Swift host, and DriverKit extension sources
├── patches/                # Clean unified patches against upstream tinygrad (01-client-metal, 02-server-driverkit)
├── bench/                  # Offline fault-injection / unit tests and live hardware verification scripts
├── docs/PERFORMANCE.md     # Detailed measurement notes, edge cases, and reproduction commands
├── results/                # Sample live R9700 SMU v14 telemetry JSON
├── THIRD_PARTY_LICENSES    # Upstream tinygrad / TinyGPU MIT notice
└── LICENSE                 # MIT license
```

## Companion repositories

| Repository | Scope |
| --- | --- |
| [`quasar`](https://github.com/nfz/quasar) | Dual-GPU PD-disaggregated LLM serving engine (Apple M5 Metal 4.0 + AMD R9700 TB5 eGPU, OpenAI `/v1`, web console). |
| [`quasar-egpu`](README.md) *(this repo)* | Apple Silicon Thunderbolt 5 AMD eGPU driver overlay, soft recovery, SMU v14 telemetry, and zero-copy Metal DMA bridge. |
| [`quasar-kernels`](https://github.com/nfz/quasar-kernels) | Standalone 61-kernel WGP-mode RDNA4 (`gfx1201`) HIP library, LLVM `#204254` bank-conflict pass, and offline ISA checker. |
| [`quasar-theory`](https://github.com/nfz/quasar-theory) | Mathematical bounds, Lean 4 proofs (`35` theorems, `0 sorry`), and CPU-reproducible numerical audits. |

## Credits

- **Upstream:** [tinygrad](https://github.com/tinygrad/tinygrad) and TinyGPU (George Hotz and tinygrad contributors, MIT), which provide the base macOS DriverKit extension, USB4/Thunderbolt PCIe user-space runtime, and AMD AMDev driver that Quasar-eGPU patches and extends. Reference commit: `33cd373ad35371ccb483c9645d0c0637a04debc2`. Licence: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## License

MIT, see [LICENSE](LICENSE).
