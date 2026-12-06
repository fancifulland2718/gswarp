# gswarp 的 Warp 版本选择

**阶段结论。** 常规训练的性能参照固定为 Warp 1.12.0。在 Python 3.11+ 上，推荐用 1.20.0 测试非默认流的原生 scan、radix sort 和 standard 3DGS 可选的逐位可复现梯度。Python 3.10 继续支持。包声明的 Warp 下界为 1.8.0，本机通过 Rasterizer 的最早补丁版为 1.8.1。精确 1.8.0 的向量 tile 编译失败留作发行决策。[最低版本、wheel 与 GPU 架构边界](#最低版本与安装)

30K 和 50K 的估计已按 SH 阶数、增密、重置和停止增密后的普通步分段。16K / 65K 点的局部收益只计入对应实验。后续若要继续缩小与原生 CUDA 的差距，可优先用像素反向时间线选择场景。多设备分支仍需在双卡机器上验证当前设备与输入设备不同时的排序和反向。[分阶段训练估计](training_time_projection.md) · [CUDA Graph 的适用条件](training_graph_capture.md) · [与原生 CUDA 的阶段对照](pixel_adjoint_pipeline.md)

收口复核使用提交 `d1e7c83`、Windows x86-64、RTX 4060 Laptop 和 Warp 1.20.0+cu12。92 项测试中 91 项通过，双卡用例跳过。在 Compute Sanitizer memcheck 打开 `--track-stream-ordered-races all` 后，非连续投影输入复用、双流前反向、热缓存下丢弃图、侧流分箱扩容四项均通过，汇总为 0 个错误。[对应回归用例](../tests/test_rasterizer_cuda_contracts.py)

16K 和 65K 点的普通训练步进一步区分了库内的临时分配、增密统计与 Adam。投影的直接描述符已在 1.8.1、1.12 和 1.20 验证；1.20 的小点云连续块整体快约 1.8%。[小点云的逐步开销](small_training_overhead.md) · [投影与原生 CUDA 对照](projection_dispatch.md)

常规 RGB 光度训练后续采用了 8×4 像素分组和按命中像素数选择梯度写回。该优化在 1.8.1、1.12 和 1.20 上均可执行。已用累计墙钟对比旧路径和 Graphdeco CUDA。[像素反向对连续光度步的影响](pixel_adjoint_pipeline.md)

真实点云的后续对照覆盖 31.3 万和 206 万高斯，在 Warp 1.20 上复测了现有前向、两种反向候选、精确计数回读和完整原生 CUDA 光度基线。[已训练点云上的 Graphdeco 对照](checkpoint_replay.md)

这里的 1.12 是 Warp 版本内的性能参照。跨实现比较使用同输入的 Graphdeco CUDA 3DGS。[原生 CUDA 前反向与分箱时间线](binning_readback.md)

后续在 1.12 和 1.20 的标准 Rasterizer 上验证了按输出需求执行反向。300K 粒子部分可见和全部可见的对照涵盖光度训练步、几何 metadata 梯度及 Graphdeco 原生 CUDA。[按 loss 使用的输出执行反向](raster_unused_outputs.md)

2026-12-03，Windows x86-64，RTX 4060 Laptop 8 GiB。测试从 gswarp `7213e77` 开始，运行时修复位于 `675a7f3`。

后续验证已将按 tile 位宽排序和 SSIM 垂直 kernel 寄存器上限接入公开调用路径，并修复了丢弃前向图时的引用环。下文保留首轮版本对照；连续丢弃前向输出会影响旧实现的显存和计时，排序阶段优先采用修复后重新测得的数据。[可选路径、复测与启用方法](warp_optional_paths.md)

**保留 1.12.0 作为常规训练性能基线，将 1.20.0 作为 Python 3.11+ 上的侧流和多设备测试版本。** 在这张 Ada GPU 上，1.20 默认 wheel 的 300K Rasterizer 反向 event 时间下降约 7%，800×800 和 545×980 的完整 SSIM 路径却分别增加约 19% 和 19%。1.20 最有价值的是让 gswarp 能在非阻塞 PyTorch 流上继续用 Warp 原生 scan 和 radix sort。旧版通过已有的 Torch 路径保持正确性。此次未修改包元数据、公共 API 或后端选择架构。

原先记录的反向梯度非确定性已有可选实现。需要逐位梯度对照时，在 standard 3DGS 的 advanced 路径使用 Warp 1.20；常规训练仍采用默认反向。[历史限制复测](warp_tile_backward.md)

## 流、设备与数值

公开 Rasterizer 调用进入 `execution_context`，取得输入设备的当前 PyTorch 流，把 Warp 提交绑定到该流。默认两阶段排序先按深度排序粒子，再 scan 每粒子的 tile 数，读回总数，复制并按 tile 稳定排序。这个扫描和两次 radix sort 都调用 `wp.utils`。KNN 的 Morton 排序也调用 radix sort。SSIM 的最终均值和 KNN 的包围盒归约由 PyTorch 执行，Rasterizer 的 tile 归约在自己的 kernel 内执行。上游针对 `wp.utils.array_sum` 的修复不能直接解释这些归约的性能。[Warp 1.20 完整变更记录](https://github.com/NVIDIA/warp/blob/v1.20.0/CHANGELOG.md)

| 实验 | 数值断言 | Compute Sanitizer memcheck 的流有序分配检查 |
|---|---|---|
| 原始 1.12，仓库已有双流前反向用例 | 通过 | 两个 767 字节分配各出现一次 free-before-alloc 和一次 use-after-free |
| 1.12，旧版 scan 和排序已换为 Torch，工作区仍由 Warp 分配；双流及容量增长用例 | 通过 | 28 个错误，含 4、8 字节分配 |
| 1.20，两种 wheel 各测一次，仍用 Warp 分配侧流工作区；同一组用例 | 通过 | 各 1 个错误，涉及 16,384 字节分配 |
| 分支最终实现，在 1.8.1、1.12、1.20 默认和 1.20 +cu12 上分别检查四个用例 | 均通过 | 每个版本均为 0 个错误 |

上游 GH-2094 处理 Warp 工具函数**内部**的临时区。在 1.12 的 scan 实现中，CUB 工作与分配使用当前流，异步释放却排入 NULL 流。gswarp 的调用锁只串行化 Host 提交，无法为两个 GPU 流建立这个依赖。另一类问题来自 gswarp 调用 `wp.empty` 等函数取得的数组。后续 forward 扩大缓存或丢弃临时数组时，即使 1.20 已修复工具内部的 scratch，数组本身的释放仍可能早于最后一次读取。将侧流上的标量工作区交给 PyTorch 分配后，四项检查全部通过。仅对比图像和梯度会漏掉这两类问题。[上游流生命周期诊断](https://github.com/NVIDIA/warp/issues/2094)

分支采用以下执行规则。

- 所有版本在非零 PyTorch 流上以 Torch 分配 gswarp 的标量缓冲区。默认流继续使用原有工作区及缓存。
- Warp <1.20 在非零流或进程可见多张 CUDA 卡时使用 Torch 的 int32 cumsum 和稳定排序。Rasterizer 复用现有的排序实现，KNN 使用稳定的 Morton 索引排序。单卡默认流继续走已配置的排序路径。
- Warp 1.20 按配置使用原生工具。其修复还将 scan、radix 等绑定到输入数组的设备。旧版调用的位置确实依赖 ambient CUDA context，传给其他 kernel 的显式 device 参数无法保护这些 native helpers。新增双卡测试在设备 0 为 current 时处理设备 1 的数组，与设备 1 上的参考输出和梯度对照。本机仅一张卡，该测试跳过；旧版多卡上的 Torch 选择是保守策略，多卡吞吐和真实跨卡执行仍待实机验证。[上游设备修复](https://github.com/NVIDIA/warp/issues/2262)

容量增长测试在同一非阻塞流上先提交 4,096 粒子的 packed radix 路径，再提交 65,536 粒子的两阶段路径，逆序反传，与隔离的 Torch 排序结果逐张量比较。另覆盖两个同时活跃的流、KNN 对穷举三邻居的误差、SSIM 双流梯度，以及现有 suite 的 retain_graph、缓存回收及流槽驱逐。单卡运行 72 个用例，其中 71 个通过、1 个双卡用例跳过。1.12、1.20 默认及 +cu12 均得到此结果。

300K 比较保存所有输出、radii、六项输入梯度及两个尺寸的 SSIM 标量和完整图像梯度。对照 1.12，1.20 两种 wheel 的 Rasterizer 输出和 radii 均逐元素一致，输入梯度最大绝对差为 1.23e-6 以内，各梯度的相对 L1 不超过 4.0e-7。两种尺寸的 SSIM 标量相同，图像梯度最大绝对差不超过 1.82e-12。梯度包含原子累加，重复运行 1.12 本身也有微小差异。

## 性能与计时边界

对照组共用 CPython 3.11.15、Torch 2.7.0+cu126、驱动 610.62（CUDA Driver API 13.3）、单张 sm_89，FP32。1.12 PyPI 与 1.20 +cu12 均使用 Warp CUDA Toolkit 12.9；1.20 PyPI 使用 13.4。同一进程一次只导入一个 Warp。基准沿用仓库 microbench 的相机和输入生成器，固定为 300,000 粒子、800×800、SH3、36,842 个可见粒子、98,028 个 tile 引用。历史 5090 测量提供目标规模，这里重新生成了相同可见数的合成视角。545×980 匹配 Train 训练图像的尺寸，像素使用固定种子随机数。

每个公开操作先预热 12 次，测 40 次。每个版本独立进程各跑两轮，第二轮反向安排顺序，下面给出两个中位数的平均值，单位 ms。**Host / event** 分别表示 Python 调用返回前的耗时和同一 CUDA 流上首尾事件的间隔。两者重叠，不能相加；event 也可能包含 GPU 等待后续 Host 提交的间隙。分开测前反向时在两者之间同步，完整损失栈只在整次调用后同步。Raster 反向使用固定的 RGB 上游梯度。分项探针另跑，避免污染公开操作时间。GPU 频率未锁定，分项和小幅差异以原始双轮值为准。[原始测量](warp_version_evidence.json)

| 路径 | 1.12.0 PyPI | 1.20.0 PyPI | 1.20.0 +cu12 |
|---|---:|---:|---:|
| Raster 前向 | 1.904 / 2.242 | 1.975 / 2.324 | 1.901 / 2.238 |
| Raster 反向 | 0.932 / 5.862 | 0.887 / 5.447 | 0.910 / 5.580 |
| Binning | 1.272 / 0.631 | 1.239 / 0.652 | 1.258 / 0.676 |
| 深度 radix | 0.074 / 0.104 | 0.084 / 0.101 | 0.080 / 0.102 |
| int32 scan | 0.031 / 0.011 | 0.044 / 0.012 | 0.041 / 0.012 |
| tile radix | 0.074 / 0.097 | 0.084 / 0.098 | 0.089 / 0.107 |
| 引用数 .item()，Host 等待及读回 | 0.286 / 0.058 | 0.266 / 0.066 | 0.230 / 0.061 |
| SSIM 800×800 前向 | 0.184 / 0.784 | 0.187 / 0.892 | 0.191 / 0.899 |
| SSIM 800×800 反向 | 0.252 / 0.697 | 0.258 / 0.822 | 0.263 / 0.825 |
| SSIM 800×800 完整训练损失 | 0.478 / 1.259 | 0.525 / 1.492 | 0.508 / 1.497 |
| L1 + SSIM 800×800 完整训练损失 | 0.767 / 1.531 | 0.817 / 1.765 | 0.821 / 1.779 |
| SSIM 545×980 前向 | 0.184 / 0.671 | 0.181 / 0.769 | 0.185 / 0.780 |
| SSIM 545×980 反向 | 0.244 / 0.616 | 0.262 / 0.730 | 0.266 / 0.735 |
| SSIM 545×980 完整训练损失 | 0.464 / 1.065 | 0.493 / 1.272 | 0.500 / 1.284 |
| L1 + SSIM 545×980 完整训练损失 | 0.796 / 1.308 | 0.824 / 1.573 | 0.807 / 1.530 |

完整 SSIM 测 `1 - fused_ssim` 到图像梯度，混合损失为 0.8 L1 + 0.2 (1 − SSIM)。无需生产场景或优化器。单独的 300K 侧流对照也通过相同的逐元素断言，1.12 回退与 1.20 原生路径的 binning event 分别为 0.973 和 0.808 ms，整次前向分别为 2.501 和 2.531 ms。局部节约没有直接变成整次前向收益。

为定位 SSIM 回归，用同一 Python 3.11、Torch、CUDA 12.9 Warp wheel 和输入补测了 1.19.0。其完整 SSIM 在 800×800 的两轮中位数为 1.758 / 1.489 ms，在 545×980 为 1.281 / 1.286 ms。两个尺寸都已慢于 1.12，后者与 1.20 +cu12 的 1.284 ms 接近。由此可将回归定位到 1.19 或更早；定位首个变慢的发行版不会改变此次选择。另用原生 Python 3.10.11 跑 1.19 +cu12，71 个测试通过、1 个双卡用例跳过。3.10 可以使用 1.19，但就这组工作负载仍推荐 1.12。

## 编译、调度与资源

- **首次使用。** 分别清空到独立的新 Warp/driver 缓存后，初次 Raster 前向加反向约 44.66 / 39.24 / 47.19 秒，首次 800×800 SSIM 前后向约 9.33 / 12.26 / 11.94 秒，顺序同上表。包含 lazy load、JIT、首次分配和同步。在新进程复用磁盘缓存后，Raster 首次约 1.07 / 0.84 / 0.83 秒。单次冷启动对系统负载敏感，不用它给稳态性能排名。
- **GH-1983、2186、2187。** GH-1983 自 1.18 起加速从 Python 直接调用 Warp built-in。25 次热 Raster 前反向的 cProfile 中，未见 Warp `Function.__call__`，实际高频调用是 1,075 次 `from_torch`、100 次批量参数更新。1.12 与 1.20 PyPI 的 `from_torch` 累计约 22.5 / 28.3 ms，gswarp `set_launch_params` 为 6.49 / 7.66 ms。profile 带有插桩，用来识别调用组成。预先导入 Torch 并初始化 Warp 后，一次包含基准、gswarp 声明及相关模块的导入约 201 / 115 / 121 ms。GH-2186 作用在生成代码时的参数解析，2187 作用在声明。上述数字不单独归因到某一项 PR，也不支持热路径 Host 普遍加快。[上游 changelog](https://github.com/NVIDIA/warp/blob/v1.20.0/CHANGELOG.md)
- **GH-712。** 16 字节对齐的 `vec4` 旋转、conic/opacity 已出现在现有 kernel 参数中。对同一 1.20 PyPI wheel 关闭 wide access、使用独立 JIT 缓存，Raster 前向 / 反向 event 从 2.324 / 5.447 变为 2.369 / 5.680 ms。对 1.12 的最大梯度差也从约 1.22e-6 降至 7.0e-10 以内。这是在此输入上观测到的开关效应；未锁频，也没有分离每条向量访问与编译器算术调度。采用上游自动选择，保留现有张量布局。
- **GH-2318。** 在实际加载的 kernel 上查询 CUDA 函数资源属性。相同 Toolkit 12.9、block_dim=256 时，深度排序预备和 SSIM 水平前向 kernel 的静态共享内存从 1,024 字节降至 0。Raster tile render 仍为 1,072 字节静态、11,280 字节动态，SSIM 垂直前向仍为 1,024 / 9,216 字节。未为此改写 tile 使用方式。
- **SSIM 回归诊断。** 相同 Toolkit 12.9 下，SSIM 垂直前向的每线程寄存器从 80 升至 117，1.20 默认 wheel 为 112。对 1.20 默认 wheel 的垂直前反向 kernel 试用了正式的 `cuda_max_registers`，通过驱动查询确认上限生效，输出、梯度通过。545×980 的 SSIM 完整路径在 80 寄存器上限下两轮为 1.139 / 1.198 ms，无上限为 1.292 / 1.343 ms。但 800×800 收益较小且不稳定，64 上限还会变慢。寄存器分配至少解释了部分可改变的代价；没有测过其他架构，不增加全局上限或型号分支。[上游 kernel 选项](https://github.com/NVIDIA/warp/issues/1671)

## 最低版本与安装

- **Python 3.10 继续支持。** 本机原生 Python 3.10.11 + Torch 2.7.0+cu126 + Warp 1.12.0 跑通了原始的 69 个用例。1.20 wheel 的元数据要求 Python ≥3.11。Python 3.10 的性能基线可固定 `python -m pip install "warp-lang==1.12.0"`。[PyPI 1.12](https://pypi.org/project/warp-lang/1.12.0/) · [PyPI 1.20](https://pypi.org/project/warp-lang/1.20.0/)
- **区分声明下界与可运行下界。** 当前包声明 ≥1.8.0。原始 1.8.0 在编译 binning 模块时找不到 `wp.cast`，即使当前选择另一排序模式，该模块也需要编译。分支让两个 kernel 直接读 FP32 的零复制 int32 位视图，回归用例逐位检查 packed key 的低 32 位。1.8.1 和 1.9.1 均在原生 Python 3.10 上通过单卡 suite。精确 1.8.0 仍在向量 tile 生成的 C++ 和向量归约模板中编译失败。1.8.1 是本机验证的最早可运行补丁版。保留包声明，若正式发行时要将声明对齐实测结果，建议单独审批 1.8.0 → 1.8.1。为单个旧补丁版本另写 render/backward 没有足够收益。
- **1.20 默认 wheel。** Python 3.11+、Turing sm_75+、R580 系列或更新驱动，按平台安装 `python -m pip install "warp-lang==1.20.0"`。本机同时运行了 Torch cu126 和 Warp 默认 CUDA 13.4 wheel。
- **1.20 CUDA 12 兼容 wheel。** 从正式 release 选择匹配平台的 `1.20.0+cu12` 文件，用 `python -m pip install <wheel文件>` 安装。上游驱动门槛为 R525 系列；还要满足所选 PyTorch 的驱动及 GPU 架构要求。本机验证了 Windows x86-64 的 +cu12。选择 wheel 取决于驱动、架构和平台，预编译 wheel 自带 Warp 运行所需的 CUDA 组件。[官方安装与 wheel 链接](https://github.com/NVIDIA/warp/blob/v1.20.0/docs/user_guide/installation.rst)
- **Volta。** gswarp 的 sm_70 架构目标有条件成立。x86-64 需要包含该架构的 CUDA 12 Warp 和 Torch 构建。1.20 默认 CUDA 13 wheel 排除 Volta，Linux AArch64 的 CUDA 12.9 官方构建也省略 sm_70，Windows Arm64 没有该版本的 +cu12 wheel。本页早期版本对照只验证 sm_89。后续集成复测已覆盖 RTX 5090 上的 Warp 1.20.0，见[单设备性能与一致性](single_device_performance.md)。保留架构目标，不将单卡结果外推为 Volta 或 Blackwell 的实测性能。[官方架构说明](https://github.com/NVIDIA/warp/blob/v1.20.0/docs/user_guide/compatibility.rst) · [AArch64 例外](https://github.com/NVIDIA/warp/blob/v1.20.0/docs/user_guide/installation.rst)

## 复现

在各自版本环境中，从仓库根目录执行下列命令。使用固定的相同 Torch build、GPU 与种子。两种 1.20 wheel 使用独立缓存目录。下列示例中的 JSON 和张量参考由基准生成。

```text
python -m unittest discover -s tests
python benchmarks/warp_versions.py --output baseline.json --save-reference baseline.pt
python benchmarks/warp_versions.py --output candidate.json --reference baseline.pt
python benchmarks/warp_versions.py --output side.json --reference baseline.pt --side-stream
python benchmarks/warp_versions.py --output wide-off.json --reference baseline.pt --wide-off
```

将 `PYTHONPATH` 指向仓库根目录及其 `tests` 目录，用下列 memcheck 运行真实的库调用。设 `WARP_CACHE_PATH` 和 `CUDA_CACHE_PATH` 为当前版本独立的可写目录。Windows 的 NVRTC 还需要可写的 TEMP/TMP。

```text
compute-sanitizer --tool memcheck --track-stream-ordered-races all --error-exitcode 44 python -m unittest test_rasterizer_cuda_contracts.RasterizerCUDAContractTests.test_two_stream_forward_backward_matches_isolated_references test_rasterizer_cuda_contracts.RasterizerCUDAContractTests.test_side_stream_binning_grows_scratch_with_live_graphs test_public_contracts.KNNContractTests.test_side_stream_morton_sort_matches_three_neighbors test_fused_ssim_cuda_contracts.FusedSSIMCUDAContractTests.test_two_stream_plans_match_isolated_gradients
```
