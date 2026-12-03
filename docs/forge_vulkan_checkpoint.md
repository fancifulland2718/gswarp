# RTX 5090 上的 Vulkan 前反向驻留

在 gswarp `4a4a71b` 的普通 Torch 接口中，每次非空光栅前向可把最后贡献位置和末端透射率留在 Vulkan。设备排序还可保留排序后的点 ID 和 tile 区间。基于 CPU 的排序继续交付主机点列表。每个视图拥有自己的状态，排序计划的临时空间可随即复用。运行参数为 `GSWARP_FORGE_VULKAN_IO=resident`（默认）。设为 `device` 可复现每个阶段分别交回 Torch 的行为。[实现](../gswarp/_internal/backends/forge/vulkan_buffers.py) · [生命周期测试](../tests/test_forge_vulkan_checkpoint.py)

## 配对耗时

在 Python 3.14.3、Forge 0.7.1 build 2、Torch 2.11.0+cu130、驱动 610.88 上，两条 API 均核对 RTX 5090 的 UUID。固定 8,192 点、192×192、39,780 个配对，两边使用同一逐像素公式和打包稳定排序。计时包含公开输出、Torch 损失和六个输入梯度。每个新进程先预热，每个样本含四帧并在末尾等待完成。下表是两次进程各自中位数的范围，单位 ms/帧。[原始样本与分阶段计数](../benchmarks/results/forge-vulkan-checkpoint-rtx5090.json)

| 计时边界 | Forge CUDA | Vulkan 原路径 | Vulkan 驻留 |
| --- | ---: | ---: | ---: |
| 各自的公开 Torch 接口，11 样本 | 1.84–1.88 | 8.64–8.84 | **7.52–7.84** |
| 两端均使用 CPU 输入并取回全部 CPU 结果，另测 9 样本 | 3.01–3.12 | 8.82–9.61 | **7.92–8.20** |
| 从已排序的点和已知损失梯度开始，四个相连 kernel 全驻留 | 0.622–0.625 | 0.880–0.914 | 0.875–0.907 |

进程依次为 CUDA、原路径、驻留、驻留、原路径、CUDA。第一组中每个进程启动前的 GPU 利用率快照均为 0%。按两轮中位数的平均值，Vulkan 公开接口节省 1.06 ms/帧（12.2%），与 CUDA 的比值为 4.13。两端都使用 CPU 时，比值为 2.63。四个 kernel 的计时排除了前向投影、分桶、Torch 损失和主机结果交付。

另用 `--route auto` 让两边自行选取光栅算法，按 CUDA、Vulkan、Vulkan、CUDA 的顺序各测 9 个样本。基准记录的实际 kernel 在 CUDA 上来自 `tiles_warp32`，在 Vulkan 上来自 `tiles`。公开整步分别为 1.62–1.89 ms 和 7.55–8.32 ms。

## 每帧的数据与等待

| 指标 | Vulkan 原路径 | Vulkan 驻留 |
| --- | ---: | ---: |
| 传给 host external-array ABI 的参数字节/帧 | 4,068,040 | 3,293,464 |
| 显式设备到主机回读字节/帧 | 2,437,648 | 1,982,464 |
| 显式回读批次/帧 | 4 | 3 |
| 12 帧的 vkQueueSubmit | 125 | 97 |
| 12 帧的 vkWaitForFences | 116 | 95 |
| 其中分桶阶段的提交 / 等待 | 48 / 48 | 24 / 24 |

点列表和区间合计 160,272 B，两个像素状态合计 294,912 B。省下的 455,184 B 回读完全来自这四项。主机绑定少 774,576 B，其中含未启用 Flow 时别名到点列表的一次占位绑定。绑定字节按实参累加，不能直接作为 PCIe 物理流量。Nsight Systems 2026.1.2 在独立进程记录预热后 12 帧的 Vulkan CPU API，范围含帧组末尾的完成等待。

变长测试轮换 14,424、39,780、20,945 和 92,610 个配对。两次独立驻留进程的普通分桶整步为 8.62–8.76 ms，复用 native 排序计划为 7.39–7.56 ms，发布 `DeviceExtent` 的 prefix 计划为 7.33–7.64 ms。三个方案的点 ID、tile 区间和半径逐项相同。相对各自进程的普通分桶，浮点输出及梯度最大绝对差为 1.12e-7。复用计划的两种方式在本次整步测试中耗时重叠。

## 正确性与资源寿命

同设备两次带主机端点的独立进程中，驻留对原 Vulkan 路径的七项前向结果逐项相同，六个梯度最大绝对差 5.59e-9。与 CUDA 比较，固定视图中有 1/110,592 个 RGB 分量越过逐元素容差，差 6.10e-5，与原路径相同。该像素的一项贡献在不同后端落在 alpha 剔除阈值 1/255 两侧。另用 Warp CUDA 作参考，同卡 Forge CUDA 逐像素和 Forge Vulkan 通过 12 项短算例，覆盖 SH、预计算协方差、Mip、Flow、Generated、SSIM 和 KNN。[阈值复核](forge_gap_rtx5090.md)

普通反向完成后可在图像仍被调用方持有时释放驻留状态。`retain_graph=True` 保留它，丢弃未反传的图也会释放它。显式读取内部阶段结果时，适配器把对应数组交给主机，此后读取同一主机张量上的修改。Torch 使用 saved-tensor hooks 或缺少所需查询接口时，前向保存主机张量。正常 `ti.reset()` 前会回读仍有消费者的状态，延迟反向可在新运行时执行。

## Forge 接口需求与验收

1. **设备前缀贯穿投影、排序和导出。** 这张卡的 Vulkan 已经能稳定排序 64 位键，也能发布 `DeviceExtent`。gswarp 仍把 8,192 个计数交给 CPU 做前缀和并按精确长度建数组。建议让同一个有界工作区显式承载设备扫描的末项、排序有效前缀、区间导出及溢出状态；gswarp 的消费者也需支持逻辑长度。验收应在上述四个视图和零长度、超容量输入上逐项检查次序与区间，对容量内帧确认没有整组计数回读，溢出能安全重试。
2. **让 eager kernel 与分批回读共享完成凭据。** Forge 已有同步的批量回读，预备 Graph 也有提交 ticket 和观察快照。建议给普通 kernel 链提供可组合的设备依赖、缓冲切片回读和完成查询，允许打包到可复用的主机缓冲区，真正使用结果时等待。投影一批仍回读 688,128 B，其中协方差、深度、包围盒和计数占 393,216 B；光栅输出和返回梯度另外两批共 1,294,336 B。验收可复用本文的 CPU 端点计时、字节账本和 12 帧等待计数，并检查两个在途视图各自取得正确结果。[Khronos 计算与主机同步示例](https://docs.vulkan.org/guide/latest/synchronization_examples.html)
3. **公开可跨框架持有的设备数组与所有权交接。** 这次 gswarp 直接依赖 Forge 的 Program 分配、运行时失效回调和混合原生／外部数组绑定。公开有运行时代际、显式主机观察和最后消费者释放语义的 API，可以复用这条路径。进一步让 Torch CUDA 损失消费 Vulkan 像素时，应使用同一 UUID 上显式导出的专用存储和信号量。安装版的 Win32 互操作能力有固定 Graph 执行域限制，普通 CUDA Torch 张量的 DLPack 导入探针在 Vulkan 上失败。验收应包括双向数据可见性、非默认 CUDA 流、两个活图、保留反向、重置及释放。该跨 API 训练路径仍待实现。[NVIDIA 外部内存与同步互操作](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html)

5090 报告 32-lane subgroup、ballot、shuffle 和原生 FP32 原子加。上一轮的同算法试验已验证协作遍历可执行。本轮两边固定逐像素计算以检验存储改动；可移植的 subgroup 原语和能力查询仍有价值，其整步收益应在上述传输边界改善后复测。[同卡协作遍历实测](forge_gap_rtx5090.md) · [Khronos subgroup 能力查询](https://docs.vulkan.org/guide/latest/subgroups.html)

## 多缓冲交接与设备端配对数

gswarp `3ced082` 和本地 Forge `d710abe01` 在同一张 RTX 5090 上复现了两种机制。Forge 的 `ti.interop.torch_access((keys, indices), stream)` 为每个共享 buffer 记录所有权屏障，在一条 eager CUDA 流上复用一对二进制信号量。Khronos 的 OpenCL/Vulkan 一致性测试也把多个 buffer 放在一次队列交接中。gswarp 的 `device_prefix` 则让扫描结果决定排序与 tile 区间的有效长度。NVIDIA 的 Vulkan splat 示例使用设备计数驱动间接 radix sort，这里的 Forge 实现复用设备计数驱动的稳定归并计划。[Khronos 多缓冲测试](https://github.com/KhronosGroup/OpenCL-CTS/blob/d338b42e8f97da34dfcaf71683acb1bd31c09fcc/test_conformance/vulkan/test_vulkan_interop_buffer.cpp#L553-L605) · [NVIDIA 间接排序调用](https://github.com/nvpro-samples/vk_gaussian_splatting/blob/d9253468591e03ede90ee519d81d500f444362ef/src/gaussian_splatting.cpp#L1945-L1951)

65,536 点的 Morton 子链使用 gswarp 的 encode 和 gather，中间由 Torch 做稳定排序。每个进程预热 6 轮，每条路径测 31 次，每次等到 gather 完成。两个进程分别从相反顺序开始，逐轮交错各条路径。完整子链耗时如下，单位 ms。

| 后端与交接方式 | 进程 A | 进程 B |
| --- | ---: | ---: |
| Forge CUDA，键和索引直接使用 Torch CUDA 张量 | 0.180 | 0.167 |
| Forge Vulkan，键和索引各自交接 | 0.710 | 0.829 |
| Forge Vulkan，键和索引成组交接 | 0.573 | 0.712 |

Morton 码、重复键的稳定次序和 gather 坐标均与 NumPy 精确相等。单独的 Nsight Systems 采集覆盖 31 轮，成组后 CUDA 外部等待从 62 次降到 31 次，外部信号从 62 次降到 31 次，`vkQueueSubmit` 从 217 次降到 155 次。两组均有 217 个 CUDA kernel 和 31 次 256 KiB 的设备内拷贝，CUDA 轨迹中主机与设备之间的拷贝为零。整段包含 Torch 排序与 Forge 提交，计时范围到 gather 为止。[交接基准](../benchmarks/forge_morton_handoff.py)

分桶使用 8,192 点、192×192、四个连续变化的视图，配对数为 14,424 至 92,610。容量取 92,610。每帧可省去投影阶段 160 KiB 的矩形和计数回读，8 字节总数随像素批次返回。普通前向与反向使用各自的默认光栅路线，Vulkan 为 pixel 和 CPU Torch 端点，CUDA 为 warp32 和 CUDA Torch 端点。以下每个样本执行四帧，包含 Torch 损失、六个输入梯度和末尾同步。

| Vulkan 路径 | 31 样本正序，ms/帧 | 31 样本反序，ms/帧 |
| --- | ---: | ---: |
| 原有 `prefix` 整步 | 6.425 | 6.564 |
| `device_prefix` 整步 | 6.280 | 6.278 |
| 原有 `prefix`，单独分桶 | 0.804 | 0.794 |
| `device_prefix`，单独分桶 | 0.813 | 0.818 |

单独分桶使用已投影的主机输入。两个长测进程中的整步分别快 2.3% 和 4.4%。包含第三种 provider 的 7 样本短测分别快 4.7% 和慢 0.4%，CUDA `prefix` 的同口径短测为 1.625–1.976 ms/帧。`device_prefix` 保持显式选择，超容量视图会重算，每个尚未释放的视图需要一个容量大小的点列表。

四个视图在两后端之间的 ID、区间和半径均相等。Vulkan 与 CUDA 的颜色、深度、alpha 最大绝对差分别为 `6.10e-5`、`1.98e-5`、`8.83e-6`，六项梯度的最大绝对差为 `9.52e-8`。在 Vulkan 内对照原有分桶，公开前向结果逐项相等。额外回归验证零配对、满容量、超容量重试、64 位总数越过 int32、显式观察后修改矩形和计数、两个活图逆序反向以及运行时重置。[原始样本与逐项误差](../benchmarks/results/forge-grouped-handoff-device-count-rtx5090.json)

## 复现

下面的设备序号取自本机 Vulkan 枚举，基准还会验证物理 UUID。分别启动新进程测量，传入 `--host-endpoints` 可增加主机端点对照，传入 `--trace` 可使用上一轮的 Nsight 采集命令。

```powershell
$env:TI_VISIBLE_DEVICE = '1'
python benchmarks/forge_rtx5090_gap.py --arch cuda --route pixel --samples 11 --snapshot cuda.pt --output cuda.json
python benchmarks/forge_rtx5090_gap.py --arch vulkan --route pixel --io device --samples 11 --reference cuda.pt --output staged.json
python benchmarks/forge_rtx5090_gap.py --arch vulkan --route pixel --io resident --samples 11 --reference cuda.pt --output resident.json
python benchmarks/forge_dynamic_binning.py --arch vulkan --sort warp_radix --providers ordinary native prefix --repeats 7 --output views.json
python tests/test_forge_vulkan_checkpoint.py -v
python benchmarks/forge_morton_handoff.py --arch vulkan --output morton.json
nsys profile --trace=cuda,vulkan,nvtx --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop -o grouped python benchmarks/forge_morton_handoff.py --arch vulkan --trace group_sort --output grouped.json
python benchmarks/forge_dynamic_binning.py --arch vulkan --sort warp_radix --providers prefix device_prefix --repeats 31 --output bounded.json
python benchmarks/forge_dynamic_binning.py --arch cuda --sort warp_radix --providers prefix --snapshot cuda-views.pt --output cuda-views.json
python benchmarks/forge_dynamic_binning.py --arch vulkan --sort warp_radix --providers device_prefix --reference cuda-views.pt --output checked.json
```
