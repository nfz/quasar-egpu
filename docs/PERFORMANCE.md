# M5 Ultra 与 R9700 实卡结果

测试日期为 2026-12-04。设备为 `1002:7551`、gfx12.0.1、SDMA 7.0.1、OSSSYS 7.0.0，PCIe 配置空间与运行时架构均经核对。签名 v1 报告协议位 0。每个进程由 `caffeinate -i -s` 保护，检查两处 eGPU 锁、监听进程和链路后才连接。用户已关闭 8080、8082 模型服务。本文 GB/s 使用十进制，MiB 使用二进制。

## 分配和小张量

下表为 p50，单位 µs。旧版为同一机器上的前一版 overlay，另列用户已经测得的基线。分配测已预热的 `iface.alloc + free`，包含 Python 调用与归还租约。小拷贝测普通 allocator 入口，设备预先完成上一轮工作。单轮 4 次调用取均值，再对 31 轮取中位数。实际应用中未完成的写生产者仍需等待。

| 操作 | 用户基线 | 同机旧版 | 本轮 | 相对同机旧版 |
|---|---:|---:|---:|---:|
| 64 MiB Host 分配、释放 | 2,214.9 | 1,915.17 | 1.250 | 1,532× |
| 4 KiB VRAM 分配、释放 | 873.4 | 773.29 | 2.334 | 331× |
| 4 B 写 / 读 | — | 22.406 / 63.990 | 0.292 / 0.240 | 77× / 267× |
| 4 KiB 写 / 读 | 27.54 / 87.29 | 20.469 / 60.354 | 0.312 / 0.271 | 65× / 223× |
| 64 KiB 写 / 读 | — | 23.969 / 72.125 | 0.813 / 0.771 | 29× / 94× |

arena 同时保留 DART、AMD VA/PTE 和首次使用时创建的 MTLBuffer。复用已有空间可直接取得新租约，Metal 绑定使用共有 MTLBuffer 及各自的字节偏移。真实算子在 4 B、4 KiB、64 KiB 三种输入上修改数据，读回校验还覆盖非对齐切片、未手工同步的 GPU 输出、强制 VRAM 的 SDMA 路径和清零复用。新映射依次取得 GC 与 MM 的失效确认。影子页表只在成功清零的新建页初始化为零，已存在的表读取一次后维护本地镜像，并按连续脏区间写回。VMID0 的双 hub 页表失效与 GCR 缓存操作具有不同的硬件语义。[同机旧版](results/perf/before-micro.json) · [实卡样本](results/perf/final-micro.json) · [GPU 数值校验](results/perf/final-verify.json) · [页表与失败路径回归](results/vm-tests.txt) · [Linux GFX12 VM 失效实现](https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/amd/amdgpu/gmc_v12_0.c)

## 队列和中断

| 操作 | 同机旧版 | 本轮 | 计时边界 |
|---|---:|---:|---|
| 原始 ih.drain | 16.10 µs | 14.92 µs | 真实检查 IH WPTR |
| 零包 submit | 13.09 µs | 0.075 µs | 同一空命令对象，发布 0 个数据包 |
| 零包 submit + synchronize | 31.17 µs | 1.75 µs | 已完成、同一轮队列状态 |
| 1,000 次零包调用加尾栅栏 | 17.54 ms | 0.088 ms | 始终包含一个 GPU 完成栅栏 |
| 1,000 个 PM4 NOP 逐个发布加尾栅栏 | 16.36 ms | 2.05 ms | GPU 实际消费全部 NOP |
| 同一组 1,000 个 NOP 和尾栅栏一次批提交 | 16.36 ms 逐个 | 0.138 ms | 含主机打包、门铃和 GPU 完成 |

显式 `dev.iface.submit_pm4_batch(queues)` 比同机旧版真实逐包快 118.6×，比新版真实逐包快 14.8×。v1 使用一次 socket 发送按序发布 HDP 刷写与门铃。独立计数测得，一个真实 NOP 发送 1 次且接收 0 次。刚有新提交的 synchronize 发送 1 次、接收 2 次。已完成且无新发布的同一状态可在最长 1 ms 的健康检查间隔内复用结果，此时为 0 次 socket 调用、中位 1.54 µs。显式 IH 检查仍访问硬件，与用户 0.05 µs 目标有差距。v1 未启用 Host IH WPTR 写回。具备断连 DMA 保留能力的升级服务可显式测试该路径。硬件普通队列沿用 GFX12 门铃，SDMA MCU 的 WPTR 配置未提供经验证的双端无门铃提交。[计数与设备寄存器信息](results/perf/final-diagnostic.json) · [队列实现](src/tinygrad/runtime/ops_amd.py) · [Linux GFX12 门铃](https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/amd/amdgpu/gfx_v12_0.c#L4371-L4384) · [Linux SDMA7 配置](https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/amd/amdgpu/sdma_v7_0.c#L525-L531)

## 100 个算子与 SDMA IB

每次在 64 个 int32 上串行执行 100 次加一，eager 用 100 次 realize 形成 100 个实发算子。两种计时都包括 Python 调用到设备同步返回。捕获、编译与换输入验证在计时之外。实测默认配置相对自身 eager 为 **67.5×**，同时重放比旧版慢 38%。全 VRAM 对照相对自身 eager 为 **112.7×**，比旧版重放快 18.4%。旧版已支持 HCQGraph，旧版 eager 41.74 ms、重放 417.63 µs，捕获为 32、64、4 三组。新版将此图捕获为一组。首次测试的普通小张量均在 SYS，eager 39.01 ms、重放 578.17 µs。显式设置 `TINYGPU_SMALL_MAX=0` 的 VRAM 对照为 38.39 ms 和 340.67 µs。前者显示小张量的 CPU 访问收益和中间张量的 GPU 访存成本可以同时存在。[旧版重放](results/perf/before-graph.json) · [SYS 对照](results/perf/final-graph.json) · [全 VRAM 对照](results/perf/vram-graph.json)

gfx1201 的 SDMA 队列可将命令固化为 IB。实测两次重放更换源、目的 VA 和同步值，经同一块私有 VRAM 完成 H2D 及 D2H，各 64 KiB，两个目的区逐字节匹配。6 DWORD INDIRECT 包指向同一 IB，独立的尾栅栏从 0 推进到 2。修改实参和释放 IB 均须等待此前的实际使用完成。[SDMA IB 结果](results/perf/final-sdma-ib.json)

## Metal → R9700 → Metal

每轮传送 8 × 64 MiB，从 Metal 私有源出发，经共享入站页、R9700 私有 VRAM、独立共享回程页，写入另一块 Metal 私有目的缓冲。用每块、每轮各异的数据预置源并填充目的。计时从入口设备同步至最后一个 Metal 命令完成。校验在计时外将每块读回并比对全部字节。每种模式含 1 轮预热和 3 轮计时，共校验 2 GiB。有效吞吐只计交付给目的缓冲的字节，链路合计同时计入去程与回程。

| 上传 / 回程 | 深度 | 有效 GB/s | 双向合计 GB/s |
|---|---:|---:|---:|
| SDMA / SDMA | 1 | 3.28 | 6.57 |
| SDMA / SDMA | 2 | 3.40 | 6.80 |
| SDMA / compute | 1 | 2.83 | 5.66 |
| SDMA / compute | 2 | **4.25** | **8.49** |

同一双引擎路径从串行到双缓冲提高 **1.50×**，相对最佳串行配置提高 **1.29×**。有效往返吞吐仍低于 6.5 GB/s。单向 64 MiB 基准各预热两次、测九次并作全量校验。旧版 H2D/D2H 中位为 6.79/6.86 GB/s，新版为 6.78/6.86 GB/s，峰值 6.80/6.88 GB/s。含 Metal 的单向结果中，Metal→AMD 的 CPU staging 与共享页各为 5.43/5.93 GB/s，AMD→Metal 各为 5.73/6.26 GB/s。[跨芯流水线结果](results/perf/final-pipeline.json) · [旧版 SDMA](results/perf/before-dma.json) · [新版 SDMA](results/perf/after-dma.json) · [Metal 与 CPU staging 实卡对照](results/perf/sdma-metal64.json) · [流水线实现](src/bridge/metal_pipeline.py)

## 设备打开与故障恢复

热启动指标采用新 Python 进程，先导入 AMD 后端，然后计时首次 `Device["AMD"]`。仅对 `partial_boot=true` 汇总。每次打开的启动操作均执行，进程内设备单例缓存不进入样本。Discovery 缓存绑定本次系统启动和设备实例，校验实时表头、固件校验和及内容摘要。SMU 表还校验固件、档位数和使用的端点。v1 默认保留逐条有序初始化写。staging 成功时一次申请 64 MiB，再取 32 个 2 MiB 视图。新版第一次观察到的初始化包含 14–15 ms staging。换设备后首次读取 Discovery 还需重建缓存。[初次启动分段](results/perf/final-boot-profile.json) · [同机旧版第 1 轮](results/perf/before-boot-1.json) · [旧版第 2 轮](results/perf/before-boot-2.json) · [旧版第 3 轮](results/perf/before-boot-3.json)

三个干净的新进程热启动中，旧版中位 **216.52 ms**，新版中位 **154.33 ms**，相对同机旧版提升 **1.40×**，相对用户的 298.34 ms 提升 **1.93×**，仍高于 10 ms。此配置保留 50 ms MEC 等待。根据 Linux GFX12 的控制器启用序列，另外提供限本型号的 `TINYGPU_MEC_FAST_BOOT=1`，控制位读回后至少等待 50 µs。含此实验代码的单次 MMIO 进程记录打开为 97.18 ms，但此次没有记录路径命中和首个 PM4 完成栅栏，后续 BAR 操作还失败。因此这个数值不纳入热启动验收，该选项默认关闭。[新版第 1 轮](results/perf/after-boot-1.json) · [新版第 2 轮](results/perf/after-boot-2.json) · [新版第 3 轮](results/perf/after-boot-3.json) · [Linux GFX12 MEC 启用时序](https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/amd/amdgpu/gfx_v12_0.c#L2583-L2607)

中途原服务退出。用同一签名程序恢复监听后，64 MiB VRAM 新映射遇到 MMHUB 的 VMID0 ACK 超时。随后补充了 BAR0 窗口、大页物理对齐以及超时后保留页表和归还硬件信号量的处理。首次恢复尝试在 Discovery 校验处停止，下一次经用户授权的 mode1 复位到 PSP 固件环发生超时。用户给显卡盒重新上电后设备实例改变，原基线成功初始化各 IP 并正常退出，再完成上面的新旧版本试验。现有证据不足以将首次 ACK 超时归因到某一项修改。[首次超时](results/perf/sdma-metal64.log) · [只读寄存器](results/perf/state.json) · [复位日志](results/perf/recovered-boot.log) · [冷启动恢复](results/perf/reattach.log)

第二次长 BAR 试验在起始字回读校验中发现不一致，释放阶段又出现 MMHUB 的 VMID0 ACK 超时。最后一次检查仍能读到 PCI ID，固件 Discovery 表头全零，已有签名服务仍在监听。从此时起按用户要求保留设备现状。该次没有完整、可采信的硬件 BAR 大块带宽或 RTT 对照值。报告中仅 RAM BAR 使用模拟后端，SDMA、Metal 流水线和小张量数值均来自此前成功完成的真卡测试。未签名的 Mach 探针在 IOServiceOpen 收到 0xe00002e2，直接映射 BAR2 未获实证。新版完整 dext 仍缺 DriverKit SDK、IIG 与可用加载签名。[BAR 故障日志](results/perf/final-mmio.log) · [最后寄存器与固件表头](results/perf/post-mmio-state.json) · [Mach 探针](results/perf/mach.log)

随后用户再次重启显卡盒，新 TinyGPU 设备实例为 `0x100018b82`。在原 socket 恢复签名 v1 服务后，优化版 overlay 冷启动成功，设备打开用时 400.87 ms。R9700 在 4 B、4 KiB、64 KiB 上各执行一个计算核，全部逐字节匹配，另通过 4 KiB VRAM 拷贝校验。测试进程正常结束，原签名服务继续监听，PCIe 链路为 `Link up`。本轮仅作恢复验证。[恢复样本](results/perf/restart-short-verify.json) · [初始化与退出日志](results/perf/restart-short-verify.log)

## 复现

在工程根目录运行。对照组从存档补丁和本机只读参考 checkout 构建，清单按 SHA-256 核验。每次只运行一个实卡测试进程。下例沿用临时目录中的签名服务。

```sh
cd quasar-egpu
P=python3
make check
make check-metal
"$P" -B bench/prepare_baseline.py
"$P" -B bench/run-hardware.py perf --variant before --suite micro --output results/perf/rerun-before.json
"$P" -B bench/run-hardware.py perf --variant after --suite micro --output results/perf/rerun-after.json
```

`--suite` 还支持 `boot`、`boot-profile`、`verify`、`diagnostic`、`graph`、`sdma-ib`、`dma`、`pipeline` 和 `mmio`。业务端在导入 AMD 后端前调用 `tinygpu_overlay.activate()`，`DEV=PCI+AMD` 时未显式指定的 JIT 初始批大小为 128。常用 A/B 开关为 `TINYGPU_ARENA_MIB=0`、`TINYGPU_VM=0`、`TINYGPU_COMBINE_STAGING=0`、`TINYGPU_BOOT_CACHE=0`、`TINYGPU_SMALL_MAX=0` 与 `AMD_SDMA_BIND=0`。[加载入口](tinygpu_overlay.py) · [基准程序](bench/perf_round.py) · [补丁逐文件验证](results/patch-check.txt)
