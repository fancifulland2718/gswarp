# Forge 与 Warp 的设备验证

**Forge 后端处于 Alpha 测试阶段，Warp 仍为默认后端。** 当前 Forge 安装目标为 0.7.2，仅支持单设备；下文不同版本的测量保留各自来源。近期 Python 3.14、单张 RTX 5090 的阶段验证见[优化结果与证据边界](forge_stage_optimization_results.md)，不能据此推定其他硬件、多卡或所有训练配置均已通过验证。

当前集成分支使用 Warp 1.20.0 和本地 Forge 开发构建复测了同一张 RTX 5090 与 CPU，包含默认后端、五种设备组合、Truck 稠密窗口及 Lego 多视图训练。[最新单设备性能与一致性](single_device_performance.md)

本页保留 `bf4c6b7` 的五种设备对照。后续版本扩展了 Vulkan 的 64 位排序，调整了有序 tile 的分流阈值，并实测了 AMD 核显。[当前排序策略、硬件能力与实测](vulkan_primitives.md)

本地稳定 Warp 算法基线为 `7213e77`。本轮在 Windows、Ryzen 9 9950X 和 RTX 5090 上运行，使用 Python 3.14.3、Torch 2.11.0+cu130、Warp 1.12.1、Forge 0.7.1 build 2（`b9dafb2a`）及 NVIDIA 驱动 610.88。数值、耗时和完整的稳定排序检查见[逐项测量数据](../benchmarks/results/forge-devices-rtx5090.json)。

## 如何选择设备

| DSL | `GSWARP_ARCH` | 普通算子执行时使用的 Torch 存储 |
| --- | --- | --- |
| Warp（默认） | `cpu` 或 `cuda` | 对应的 CPU 或 CUDA 存储。CUDA 输入保留原 GPU，从 CPU 转入 CUDA 时使用 Torch 当前 GPU |
| Forge | `cpu` | CPU，连续存储直接借用 |
| Forge | `cuda` | Forge 运行时选定的 CUDA 设备，借用设备存储并与调用方 stream 排序 |
| Forge | `vulkan` | 同卡 Torch CUDA 自动使用共享显存。CPU 输入及无法共享的设备使用主机暂存 |

设置 `GSWARP_DSL` 选择实现，`GSWARP_ARCH` 选择计算架构。未指定架构时 Warp 跟随输入张量，Forge 优先沿用已初始化的运行时，再按输入张量选择。Forge 进程使用一个固定架构。光栅和 SSIM 反向沿用前向的选择。

公开入口接受 Torch CPU 或 CUDA 张量。同一算子的相机和模型张量应在同一设备。存储不匹配时，普通入口在前向调用边界传入所需张量，将公开结果送回来源设备，Torch 在反向沿复制关系返回梯度。Forge CUDA 直接绑定同卡连续张量。Forge Vulkan 自动验证 Torch CUDA 与 Vulkan 的外部内存和信号量交接，可共享时以 CUDA 张量执行 Torch 部分，普通张量与共享分配之间仍可能有卡内复制。CPU 来源或探测失败时使用主机暂存。2DGS surfel 阶段在所选 Torch 设备上执行。显式设置 `GSWARP_FORGE_VULKAN_IO=resident|device|external` 可以对照旧有主机路径，默认 `auto`。设备矩阵的 `operator_execution` 标出各项主计算的实现和设备，`--storage cpu|cuda` 可独立指定输入与梯度所在设备。

```powershell
$env:GSWARP_DSL = 'forge'
$env:GSWARP_ARCH = 'vulkan'
python -c "import torch, gswarp; print(gswarp.distCUDA2(torch.rand(16, 3)))"
```

## 通用计算及设备优化

- 三种 Forge 设备共享投影、SH、协方差、tile 发射与区间、渲染采样和伴随公式。通用光栅前反向按像素顺序遍历；CUDA 上可设置 `GSWARP_FORGE_RASTER=pixel` 单独检查这条路径。默认 CUDA 调度由 32 个 lane 协作处理一个像素，使用 ballot 和 shuffle，沿用相同的 alpha 判定、终止条件、Flow 写入与梯度公式。
- SSIM 在三种 Forge 设备上共享可分离卷积、块内同步与标量分量布局的 `SharedArray`。KNN 共享按最大跨度轴排序及双向剪枝的精确扫描，三个最近邻的插入使用相同的 min/max 比较网络。可设 `GSWARP_FORGE_KNN=morton` 选择另一种精确实现。
- 对 `warp_depth_stable_tile`，输入先按深度稳定排序，后续只需对 32 位 tile 键做稳定排序。Vulkan 运行时提供原生 radix 且至少有 65,536 个配对时，发射 kernel 将键和点 ID 直接写入 Forge ndarray，`PreparedSortPlan` 在设备上排序，区间 kernel 将最终列表与区间写回。阈值以下以及其他排序配置使用原有路径。每次调用释放 plan，gswarp 不持有跨图的原生数组缓存。
- Warp CPU 使用逐像素前反向。CPU SSIM 的 same 训练路径沿用标量 kernel 并保留零填充边界。对比语法树，原有 42 个 Warp kernel 和 21 个 func 均与 `7213e77` 相同，另外两个 Warp CPU kernel 也有 Forge 对应。[逐项算子映射](forge_operator_map.md)

## 数值对照

各设备在独立进程中运行；输入对齐 stable Warp CUDA。矩阵包括 Standard、三阶 SH 与预计算协方差、三种排序配置、Generated、Mip、Flow（K=20）、共用 surfel、非连续 SSIM 的 same/valid，以及含重复点和退化轴的 KNN。另在隐藏所有 CUDA 设备后运行了 Warp CPU 与 Forge CPU 对照。Forge 和 Warp 两种默认设置下的完整测试各通过 93 项。

83 个 Gaussian、35×49 图像上，五种设备组合和额外的 CUDA 通用光栅对照中，3DGS 各路径的浮点前向输出最大绝对差为 `3.82e-6` 以内，输入梯度张量最大相对 L2 误差为 `8.18e-7` 以内。半径、Flow 贡献者 ID 完全一致。共用 surfel 的 CPU/CUDA 位置梯度相对 L2 误差为 `5.35e-5`。测试按元素容差比较，并单独记录每个输出的误差。

独立原生 CUDA 参考在另一组测试上验证 RGB 和 SH 渲染、SSIM 和 KNN。尺度倍率为 1 的 RGB／SH 颜色最大绝对差分别为 `1.11e-6` 和 `4.18e-6` 以内，所有输入梯度的最大相对 L2 误差为 `2.92e-6` 以内。SSIM 分数和首幅图像梯度最大绝对差分别为 `1.87e-9`、`2.33e-9` 以内，两种精确 KNN 对原生参考均在 `2.39e-7` 以内。原生深度定义与 gswarp 不同，gswarp 的深度和辅助输出对照 Warp。[CUDA 参考与已知尺度差异](forge_backend.md)

## 实测耗时

下表为独立进程、三次预热、21 次公开调用的中位数，单位 ms。光栅与 SSIM 包含前反向，光栅损失覆盖图像和可导辅助输出。KNN 为 1,029 点前向。Torch 使用四个 CPU 线程。Vulkan 耗时包含主机暂存与回写。

| 执行配置 | Standard | Flow | SSIM same | 精确 KNN |
| --- | ---: | ---: | ---: | ---: |
| Warp CUDA | 1.722 | 1.840 | 0.323 | 0.991 |
| Forge CUDA | 1.729 | 1.787 | 0.356 | 0.322 |
| Warp CPU | 1.480 | 1.758 | 0.407 | 2.034 |
| Forge CPU | 2.365 | 3.210 | 0.946 | 0.567 |
| Forge Vulkan | 2.985 | 3.801 | 0.864 | 0.517 |

**CUDA 光栅。** 在 4,096 点、128×128、尺度加倍、13,050 对的固定输入上，Nsight Systems 捕获三个预热后的整步。通用逐像素与 warp32 调度的主前向 kernel 中位数分别为 152.674 与 45.920 µs，主反向为 326.883 与 100.929 µs。Nsight Compute 对 warp32 主反向单独重放，记录 94 registers/thread、9.60 waves/SM、SM 吞吐 16.74%、L2 吞吐 66.43%。主反向仍是最长的单个 GPU kernel。整步还包含 Python 调度、分桶、分配及其他 kernel。在优化前后两组各两次的独立进程测量中，旧 CUDA 默认路径为 2.111–2.172 ms，本轮 CUDA 默认路径为 1.662–2.052 ms（每进程 31 次中位数）。[此前的 CUDA 详测](forge_optimization.md)

**精确 KNN。** 16,384 个均匀点，固定种子并将 x 的跨度乘以 0.01；每种配置五次预热后取 23 次公开调用的中位数。旧版固定 x 扫描与新版最大跨度轴扫描耗时见下表。均匀体积分布的 Vulkan 耗时从 2.111 增至 2.151 ms，说明选择坐标轴的额外开销会影响收益。

| 16,384 点 | Forge CPU | Forge CUDA | Forge Vulkan |
| --- | ---: | ---: | ---: |
| 薄片，优化前 → 后（ms） | 75.588 → 2.492 | 2.828 → 0.400 | 4.409 → 1.966 |
| 均匀体积，优化前 → 后（ms） | 10.415 → 5.306 | 0.638 → 0.565 | 2.111 → 2.151 |

**Vulkan 分桶。** 强制主机或设备排序，按主机、设备、设备、主机顺序运行，每次独立进程取 21 次中位数。在 256×256、16,384 点、107,293 配对时，分桶由 9.622–9.715 ms 降至 5.545–5.646 ms，含反向的整步由 26.058–26.258 ms 降至 21.987–22.066 ms。13,050 配对时主机为 2.294–2.321 ms，设备为 2.985–3.247 ms，因而保留小输入的主机路径。对 883 至 107,293 配对的五个场景，逐元素检查完整的点 ID 列表、tile 区间、半径和 RGB 均一致，六组输入梯度最大绝对差为 `4.66e-9` 以内。65,536 是本机测得的保守阈值。

## 复现

在仓库根目录使用安装好 Forge 与 Warp 的 Python 3.14 环境。跨设备工具会验证实际架构并在超出容差时返回非零。CUDA 性能采样在独立进程运行。需要安装与当前 Torch ABI 匹配的原生 CUDA 扩展，才能在精度报告中看到对应的 native 字段。

```powershell
python benchmarks/dsl_devices.py --devices warp-cuda forge-cuda forge-cuda-pixel forge-cpu forge-vulkan warp-cpu --repeats 21 --output devices.json
python benchmarks/dsl_devices.py --devices warp-cpu forge-cpu --repeats 1 --output cpu.json
$env:GSWARP_ARCH = 'cuda'
python benchmarks/dsl_accuracy.py --output native-accuracy.json
$env:GSWARP_FORGE_RASTER = 'pixel'
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o pixel python benchmarks/dsl_microbench.py --dsl forge --nsight
$env:GSWARP_FORGE_RASTER = 'auto'
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o warp32 python benchmarks/dsl_microbench.py --dsl forge --nsight
nsys stats --report cuda_gpu_kern_sum warp32.nsys-rep
ncu --profile-from-start off --kernel-name 'regex:^backward_c.*range_for' --launch-count 1 --section SpeedOfLight --section LaunchStats -o backward python benchmarks/dsl_microbench.py --dsl forge --nsight
```
