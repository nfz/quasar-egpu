<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quasar-egpu-lockup-dark.png">
    <img src="docs/assets/quasar-egpu-lockup-light.png" alt="Quasar / egpu" width="420">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> · <a href="https://github.com/nfz/quasar">quasar</a> · <a href="https://github.com/nfz/quasar-kernels">quasar-kernels</a> · <a href="https://github.com/nfz/quasar-theory">quasar-theory</a>
</p>

Quasar-eGPU 是面向 Apple Silicon Mac 雷电 / USB4 外接 AMD 显卡的用户态驱动覆盖层、传输层与零拷贝 Metal DMA 桥接库，基于 [tinygrad](https://github.com/tinygrad/tinygrad) 与 TinyGPU 构建。实测硬件为 **Apple M5 Ultra（256 GiB，macOS）** 通过雷电 5（USB4 v2，80 Gb/s）PCIe 显卡坞外接 **AMD Radeon AI PRO R9700 32 GiB（`gfx1201`，PCI `1002:7551`）**，不依赖 macOS 官方 AMD 外接显卡驱动或 ROCm。

项目分为两层：
1. **无侵入 Python 覆盖层（`tinygpu_overlay.py`）**：直接运行在已安装并签名的 TinyGPU v1 服务之上，不需要重签扩展、不需要内核 kext，也不替换 `TinyGPU.app`。
2. **新版 SPSC 共享内存命令环、服务端、Swift 宿主与 DriverKit 补丁**（`src/extra/usbgpu/tbgpu/installer/` 与 `patches/`），以及 Objective-C / Python 零拷贝 `Metal <-> TinyGPU` 共享页桥接（`src/bridge/metal_dma.{h,m,py}`）。

## 解决的问题与主要特性

### 1. 雷电连接稳定性、软恢复与 R9700 SMU v14 控制

- **免 `mode1_reset` 局部软恢复（`AMDev._soft_recover_dirty_session`）：** 雷电连接下，进程异常退出后触发整卡 `mode1_reset` 容易导致 PSP 固件通信失联。检测到脏会话（`regSCRATCH_REG6 != 0` 或页表保护故障）时，改为停用并软复位 `SDMA0`、排空并重配 `MEC`/`PFP`/`ME`、清除 `GC`/`MM` 故障位与 `ENG17` 信号量、重绑 `MMHUB + IH + GCHUB`，实卡首轮验证 `dirty_soft_recovered: true` 通过。
- **修复大块 `BAR0` 写导致 `MMHUB` 超时与 Discovery 归零：** 已安装 v1 `server.c` 对无 WC 的 `BAR0` 连续发送百万级无回执 4 字节 posted 写会导致 R9700 `NBIF`/`UMC` 信用队列溢出。`APLRemotePCIDevice._bulk_write` 对超过 `64 KiB` 的 v1 `BAR0` 写入自动按 `64 KiB` 分片并插入 `4 B` 读回排空，`4 KiB` 页表写保持零额外开销。
- **`256 MiB` Small-BAR 物理隔离与 `batch_edit()` 批量解绑：** 将 `[96..256 MiB)`（`160 MiB`）专留给 CPU 可见分配，模型权重优先落入 `256 MiB` 以上高显存（实卡通过 `24 GiB` / 48 块分配验证），多块释放合并为单次 `GC`/`MM` TLB 刷新。
- **R9700 SMU v14 计算档与实时遥测（[`bench/smu_telemetry.py`](bench/smu_telemetry.py)）：** 禁用 `ATHUB_MMHUB_PG` 休眠与 `AllowGfxOff`，开启 `WORKLOAD_PPLIB_COMPUTE_BIT` 与 `UCLK`/`FCLK` 硬下限，支持通过 `TABLE_SMU_METRICS = 5` 读取实时频率、功耗（`300 W` PPT）、核心/热点/显存/供电温度与风扇转速（[实卡遥测样本](results/smu14-live-telemetry.json)）。

### 2. DMA 分配性能与零拷贝 Metal 共享页

<p align="center">
  <img src="docs/assets/egpu_benchmarks.png" alt="Quasar-eGPU 传输层、DMA 分配与零拷贝 Metal 共享页性能对比" width="96%">
  <br>
  <sub>实测平台：Apple M5 Ultra（256 GiB）+ 雷电 5 AMD R9700（1002:7551）；图 B 基于本机 RAM BAR 模拟后端测得。</sub>
</p>

以下数据实测于 Apple M5 Ultra（256 GiB、16 KiB 主机页），对接已安装的签名版 `org.tinygrad.tinygpu.driver2` v1 服务：

| 操作 | 原客户端 p50 | Quasar-eGPU p50 | 加速 |
| --- | ---: | ---: | ---: |
| 8 MiB 冷 DMA 分配 | 3.415 ms | 0.457 ms | 7.47× |
| 64 MiB 冷 DMA 分配 | 20.045 ms | 1.735 ms | 11.56× |
| 1,000 个实包 + 完成栅栏 | 16.36 ms | 0.138 ms | 118.6× |
| 完整热启动打开设备（3 次中位） | 216.52 ms | 154.33 ms | 1.40× |

通过 `tg_metal_wrap()` / `MetalDMA`（`src/bridge/metal_dma.{h,m,py}`）将 TinyGPU `mmap` 地址零拷贝包装为 `id<MTLBuffer>`（核对 `MTLBuffer.contents` 与 mmap 虚址相同，双向逐字节校验通过）：

| M5 Ultra 上的 Metal 操作 | 大小 | p50 延迟 | 中位 GB/s | 峰值 GB/s |
| --- | ---: | ---: | ---: | ---: |
| Metal private → TinyGPU 共享页 | 8 MiB | 155.08 µs | 54.09 | 70.10 |
| TinyGPU 共享页 → Metal private | 8 MiB | 158.29 µs | 52.99 | 73.18 |
| Metal private → TinyGPU 共享页 | 64 MiB | 274.38 µs | 244.59 | 279.09 |
| TinyGPU 共享页 → Metal private | 64 MiB | 294.92 µs | 227.55 | 279.23 |

### 3. 无锁 SPSC 命令环与 DriverKit v2

双真实进程对接新版 server 同一 RAM BAR 后端的对比测试（v1 socket vs v2 共享内存无锁环）：

| 操作 | v1 p50 / p95 | 环 p50 / p95 | p50 加速 |
| --- | ---: | ---: | ---: |
| 读 4 字节 | 5.666 / 16.375 µs | 0.584 / 0.667 µs | 9.70× |
| 写 4 字节并读回 | 9.646 / 19.584 µs | 0.666 / 0.709 µs | 14.48× |
| 连续 32 写并读回 | 23.667 / 29.917 µs | 1.083 / 1.458 µs | 21.85× |

**验证边界说明：** v2 DriverKit `.dext` 的 C++ 源码已通过离线编译检查（`bench/check-dext-source.py`），新版 server 与 Swift 宿主可直接编译（`make all host`）；但 `.dext` 的最终 IIG 生成、bundle 链接与 Apple DriverKit 权限签名需要完整 Xcode 与对应签名证书。[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) 中的实卡测试数据均基于已安装的签名版 TinyGPU v1 服务 + 本项目 Python 覆盖层与 C/Metal 桥接测得。

## 快速开始

### 1. 编译原生组件并运行离线回归测试

所有离线回归测试均使用本地 RAM BAR 模拟后端与故障注入，不接触真实外接显卡：

```sh
git clone https://github.com/nfz/quasar-egpu.git
cd quasar-egpu

# 指定参考 tinygrad 仓库路径（参考提交 33cd373ad35371ccb483c9645d0c0637a04debc2）
export TINYGRAD_REFERENCE=/path/to/tinygrad

make all host
make check
```

### 2. 在 Python 中无侵入启用覆盖层

在首次导入 `tinygrad` 之前调用 `tinygpu_overlay.activate()`：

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

读取实卡 R9700 SMU v14 遥测（频率、功耗、温度、风扇）：

```sh
python3 -B bench/smu_telemetry.py
```

## 目录结构

```text
quasar-egpu/
├── tinygpu_overlay.py      # 无侵入运行时覆盖入口（在导入 tinygrad 前调用）
├── Makefile                # 构建 server、命令环 dylib、Metal DMA dylib、Swift 宿主与离线测试
├── build-dext.sh           # DriverKit .dext 构建脚本（需完整 Xcode 与 DriverKit SDK）
├── src/
│   ├── bridge/             # 零拷贝 Metal <-> TinyGPU 共享页桥接（metal_dma.{h,m,py}、metal_pipeline.py）
│   ├── tinygrad/           # AMD 运行时覆盖层、AMDev 软恢复、SMU v14、Small-BAR VM 与命令环传输
│   └── extra/usbgpu/tbgpu/ # 新版 SPSC 命令环 server、Swift 宿主与 DriverKit 扩展源码
├── patches/                # 基于上游 tinygrad 的完整补丁（01-client-metal、02-server-driverkit）
├── bench/                  # 离线故障注入/单元测试与实卡验收脚本
├── docs/PERFORMANCE.md     # 详细实测记录、边界现象与复现命令
├── results/                # 实卡 R9700 SMU v14 遥测样本 JSON
├── THIRD_PARTY_LICENSES    # 上游 tinygrad / TinyGPU MIT 许可声明
└── LICENSE                 # MIT 许可协议
```

## 相关仓库

| 仓库 | 内容 |
| --- | --- |
| [`quasar`](https://github.com/nfz/quasar) | 异构双卡 PD 分离大模型推理引擎（Apple M5 Metal 4.0 + AMD R9700 雷电 5 显卡坞、OpenAI `/v1`、Web 控制台）。 |
| [`quasar-egpu`](README_CN.md) *（本仓库）* | Apple Silicon 雷电 5 AMD eGPU 驱动覆盖层、软恢复、SMU v14 遥测与零拷贝 Metal DMA 桥接。 |
| [`quasar-kernels`](https://github.com/nfz/quasar-kernels) | 独立的 61 核 WGP 模式 RDNA4（`gfx1201`）HIP 核函数库、LLVM `#204254` Bank 冲突消除器与离线 ISA 审计器。 |
| [`quasar-theory`](https://github.com/nfz/quasar-theory) | 数学下界分析、Lean 4 形式化证明（35 条定理，0 sorry）与纯 CPU 数值实验。 |

## 致谢

- **上游项目：** [tinygrad](https://github.com/tinygrad/tinygrad) 与 TinyGPU（George Hotz 及 tinygrad 贡献者，MIT），提供了基础 macOS DriverKit 扩展、USB4/Thunderbolt PCIe 用户态运行时与 AMD AMDev 驱动；Quasar-eGPU 在此基础上扩展与修补（参考提交 `33cd373ad35371ccb483c9645d0c0637a04debc2`）。许可声明见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)。

## 许可

MIT，见 [LICENSE](LICENSE)。
