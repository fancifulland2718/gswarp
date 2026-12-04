# 变长 tile 分桶的 Forge 排序工作区

连续渲染多个视图时，`gswarp.forge.tile_sort_workspace` 可以复用排序数组、临时空间和计划。容量单位是一个 Gaussian 与一个 tile 的配对。示例为 Vulkan 上已经按深度排列的 tile ID 使用 FidelityFX 排序。使用 `prefix` 或 `native` 时可以省略编译器参数。

```python
from gswarp import rasterize_gaussians
from gswarp.forge import tile_sort_workspace

# GSWARP_DSL=forge，GSWARP_FORGE_ARCH=vulkan，输入为 CPU Torch 张量
with tile_sort_workspace(100_000, provider="fidelityfx", compiler_path=dxc_path):
    for camera in cameras:
        settings = camera._replace(binning_sort_mode="warp_depth_stable_tile")
        color, radii, aux = rasterize_gaussians(**gaussians, raster_settings=settings)
```

| provider | 存储与执行 | 已验证设备 |
| --- | --- | --- |
| `prefix` | 发射 kernel 从前缀和的最后一项取得配对总数，写入 `DeviceExtent`。Forge 的 `prepare_sort(..., count=extent)` 在设备读取长度，稳定归并有效键与点 ID。支持 32 位 tile 键与 64 位打包键。 | CPU、CUDA、Vulkan |
| `device_prefix` | Vulkan 驻留模式配合 `warp_radix` 或 `auto` 时，投影矩形及每点计数保留在设备端，设备扫描产生偏移和有效配对数，排序、tile 区间和光栅化直接消费设备结果。其他配置沿用 `prefix`。 | RTX 5090 Vulkan |
| `native`（工作区默认值） | 保持固定数组绑定，用最大键填充当前帧的空尾部，复用 `PreparedSortPlan` 排序整个容量。 | CPU、CUDA、Vulkan |
| `device_native` | 在设备上取得有效长度，用哨兵填充尾部，执行原生稳定基数排序并只写出有效区间。CUDA 默认流可将计数回读和排序重叠。 | RTX 5090 CUDA、Vulkan |
| `fidelityfx` | 复用 `ti.hardware.sort.VulkanParallelSortPlan` 的融合前缀计划。固定容量、无符号 32 位键及 payload，使用相同的尾部填充。 | RTX 5090 Vulkan、Radeon 核显 Vulkan |

作用域内按需创建计划，每种实际使用的键宽至多一个。已知配对数的路径对空帧跳过排序，对超容量帧使用原有分桶路径，并为每个前向分配确切长度的点列表。FidelityFX 遇到 64 位打包键也沿用原有路径。作用域退出时完成在途工作并释放计划。多个前向可以按任意顺序反向。

`device_prefix` 给每个活视图分配容量大小的点列表，工作区复用覆盖记录、扫描与排序临时数组。覆盖判定只算一次。完整矩形直接使用整数边界，条带保存整数区间，小范围的精确相交测试用两个 32 位字保存掩码。计数与发射使用同一份结果，快速数学模式下也不会因重算边界而漏写。

正常前向把有效长度与图像输出批量交回 CPU。覆盖记录或配对缓冲容量不足时跳过越界写入，在观察结果时扩容重算。已知容量足够的 Vulkan 训练视图可直接继续执行。超过 int32 索引范围会报错。调用者可以读取或修改公开的投影矩形及每点计数。提供的计数与当前覆盖不符时会收到错误。

在这两个 Vulkan 设备上，Forge 被动状态查询 `hardware.status("sort.radix.fidelityfx")` 均返回 `operation_requirements_not_evaluated`。显式创建并执行计划后，两台设备都通过了重复键的稳定性及输出对照。发行包在建计划时通过指定的 DXC 编译 SPIR-V；设备的 subgroup 宽度和操作集合已记录在结果文件中。两台设备的 subgroup 宽度分别为 32 与 64。[AMD Parallel Sort](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/parallel-sort/) · [Khronos Vulkan Subgroups](https://docs.vulkan.org/guide/latest/subgroups.html)

## 四个视图的整步与分桶耗时

下表记录 `3f07dbe` 阶段的工作区实验。相同四个视图在加入 Vulkan 设备梯度缓冲与 subgroup 归并后的数据见[硬件分流与 CUDA/Vulkan 差距](forge_raster_hardware.md)。

旧基准首次解析的方法计划缓存了用于核对排序结果的回调，历史整步数据包含额外主机观察。新基准在正确性检查后清除方法计划缓存，并检查计时段内未再调用该回调。两种口径分别保留。[修正口径的同卡实验](forge_vulkan_checkpoint.md#多缓冲交接与设备端配对数)

Windows、Python 3.14.3、Forge 0.7.1 build 2、Torch 2.11.0+cu130。固定 8,192 个点和 192×192 图像，每八个点取相同深度。依次改变 Gaussian 尺度，生成 14,424、39,780、20,945、92,610 个配对。工作区容量为 92,610。分桶计时使用同一份预投影输入，整步计时独立执行公开前向和颜色、深度损失的反向。每个样本运行完整的四帧序列，结束时同步。单位为 ms/帧，每格依次列出 **分桶 / 整步**。

| 设备与键型 | 原有路径 | 复用 native | 动态 prefix | FidelityFX |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 CUDA，打包 | 0.394 / 2.105 | 0.890 / 2.360 | 0.356 / 1.970 | — |
| RTX 5090 CUDA，有序 tile | 0.763 / 2.077 | 0.782 / 2.197 | 0.572 / 2.226 | — |
| RTX 5090 Vulkan，打包 | 2.845 / 13.109 | 1.346 / 10.963 | 1.189 / 11.219 | — |
| RTX 5090 Vulkan，有序 tile | 2.044 / 11.909 | 1.486 / 11.274 | 1.502 / 11.236 | 1.519 / 11.170 |
| Radeon 核显 Vulkan，打包 | 3.446 / 102.862 | 4.326 / 103.242 | 4.002 / 103.231 | — |
| Radeon 核显 Vulkan，有序 tile | 1.706 / 101.130 | 1.782 / 101.555 | 2.947 / 104.521 | 2.961 / 104.230 |
| Ryzen 9 9950X，打包 | 2.379 / 20.321 | 2.819 / 20.551 | 5.347 / 23.536 | — |
| Ryzen 9 9950X，有序 tile | 1.266 / 19.273 | 2.592 / 21.301 | 5.304 / 23.845 | — |

每种键型在独立进程中正序、反序各测一次，每次取 9 个样本。CUDA 另做一组正反序，各取 31 个样本。表中为各进程中位数的中位数。RTX Vulkan 的打包键整步，两次 native 分别从 13.46 降至 10.73、从 12.76 降至 11.20 ms。CUDA 有序键的整步波动较大。AMD 和 CPU 此处保留原有策略更合适。作用域由调用方显式开启，首次分桶的开销单独记录；例如 RTX Vulkan 上的 FidelityFX 首帧为 201–327 ms，包含计划和管线准备。原始样本、执行顺序、计划标识和内存统计见[测量记录](../benchmarks/results/forge-dynamic-binning.json)。

## 一致性、资源与 CUDA profile

- 每种设备和 provider 都与同设备原有路径逐项核对。点列表、区间、半径及公开前向浮点结果全部一致，六个输入梯度的全矩阵最大绝对差为 `1.05e-7` 以内。独立回归覆盖空帧、单配对、正好满、超容量回退、收缩后的最后一个 tile、嵌套作用域、非默认 CUDA stream 和延迟反向。[回归测试](../tests/test_forge_tile_workspace.py)
- 稳定 Warp CUDA 对照检查公开输出和六个梯度。另在 81 点和 47 点上将两种键型、两种通用计划与原生 CUDA rasterizer 比较，共八组。半径完全一致，颜色最大绝对差 `2.21e-6`，六个输入梯度的最大相对 L2 误差 `2.69e-6` 以内。
- 每个 provider 的计时段前后检查了 Forge 的存活资源数、待回收数、设备请求字节数和原始分配字节数。20 个进程中的这些计数在各热区间的两端相同。计数的范围是 Forge 运行时；Torch 缓存及驱动内部开销另计。
- Nsight Systems 2026.1.2 使用 `--cuda-graph-trace=node` 展开 Graph。RTX CUDA 打包键的 12 帧分桶里，原有路径共 204 次 GPU kernel，累计 0.641 ms；动态前缀共 600 次，累计 1.393 ms。其中有 204 次并行归并。前缀路径的热态整步墙钟收益与 GPU kernel 累计耗时方向不同。Nsight Compute 2026.1.0 采到首个视图的发射 kernel，原有和融合长度发布均为 64 个 block、每 block 128 线程、每线程 47 个寄存器，单次诊断分别为 5.70 和 5.92 µs。

## 复现

```powershell
python benchmarks/forge_dynamic_binning.py --arch cuda --sort warp_radix --output cuda-packed.json
$env:TI_VISIBLE_DEVICE = "1"
python benchmarks/forge_dynamic_binning.py --arch vulkan --providers ordinary native prefix fidelityfx --compiler (Get-Command dxc).Source --output vk-ordered.json
nsys profile -t cuda,nvtx --cuda-graph-trace=node -o tile-cuda python benchmarks/forge_dynamic_binning.py --arch cuda --sort warp_radix --providers ordinary prefix --output profiled.json
```
