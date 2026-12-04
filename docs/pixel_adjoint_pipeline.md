# 按连续光度步评估像素反向

从这些光度步进一步估算整个作业时，还需计入点数增长、SH 升阶、增密与剪枝、Adam、验证和保存。[30K 与 50K 的分阶段估计](training_time_projection.md) · [自动捕获光度目标的实测](training_graph_capture.md)

默认的 RGB 光度训练使用 8×4 像素分组。在一次分组与一个高斯的交互中，若只有 1–4 个像素贡献梯度，就让它们直接写回；更多像素命中时，先在 32 个线程内归约，再写回。选择依据是相同时间边界内的完整光度步。在单卡上只看每次发射的成本，会低估 kernel 内重复数千万次的操作。[逐块时间、梯度、lane 直方图与时间线](pixel_adjoint_pipeline_evidence.jsonl)

## 默认 RGB 反向使用硬件投票计数

一个 8×4 像素组正好占一个 CUDA warp。默认 RGB 反向在每次遍历一个高斯时用 `__ballot_sync` 收集 32 个 lane 的命中位，再用 `__popc` 得到命中数。每个 lane 的循环边界相同，图像外的 lane 以零参加投票。1–4 个像素直接写回，5–32 个像素先归约。深度、alpha、仅部分输入求导及确定性模式按各自原有的后向条件分派。[RGB kernel](../gswarp/_internal/backends/warp/backward_kernels.py) · [分派条件](../gswarp/_internal/backends/warp/backward_ops.py)

在 RTX 4060 Laptop 上计时公开光栅化、RGB clamp、L1 + SSIM 和六类输入的梯度。每轮在单独进程中交错四个实现，A/A 重复运行新默认，原生 CUDA 使用 Graphdeco rasterizer 和 CUDA fused-SSIM。表中秒数是所有计时步的墙钟总和，每个单元依次列出两个种子的结果。Lego 每个实现每轮 144 步，Truck 局部视野每轮 120 步。[逐块时间与梯度](rgb_vote_evidence.jsonl)

| 工作负载 | Warp | 旧计数 (s) | 默认投票 (s) | 原生 CUDA (s) | 投票相对旧计数 |
|---|---|---:|---:|---:|---:|
| Lego 313,391 点，800×800 | 1.12 | 2.547 / 2.548 | 2.258 / 2.262 | 2.346 / 2.340 | −11.35% / −11.24% |
| 同一 Lego | 1.20 | 2.608 / 2.704 | 2.355 / 2.364 | 2.325 / 2.336 | −9.67% / −12.57% |
| Truck 两个稠密窗口 | 1.12 | 0.941 / 0.901 | 0.852 / 0.829 | 1.434 / 1.435 | −9.51% / −8.01% |
| 同一 Truck 窗口 | 1.20 | 0.935 / 0.930 | 0.861 / 0.853 | 1.489 / 1.450 | −7.91% / −8.30% |

Truck 使用成熟检查点的 000012.jpg 和 000137.jpg。在原始 979×546 画布上渲染，只对从 (384,192) 开始的 192×160 窗口计算光度损失。按 65,536 点分批读取完整点云，保留两种实现引用窗口内任一 tile 的所有点，并逐 tile 核对两种实现筛选前后的粒子 ID 集合。两个窗口分别保留 149,291 和 123,649 点，每像素最后贡献位置以内的候选数均值分别为 842 和 796。两版 Warp 的六类输入梯度相对旧计数的最大逐张量相对 L1 小于 3×10⁻⁶。此处测量固定点云上的连续光度步，训练中的更新、增密和保存需要另外计时。

复测完整 Lego 时，使用本仓库的 checkpoint 重放脚本，传入检查点、训练图、两个原生 CUDA 包与输出文件，附加 `--modes rgb_tile_vote new aa native --views 6 --blocks 8 --repeats 3 --seed 301`，另一进程改用种子 913。`rgb_tile_vote` 只把当前 RGB kernel 的组计数改回 tile sum。[重放脚本](../benchmarks/checkpoint_replay.py)

全套 93 项测试在 Warp 1.8.1、1.12、1.20 及 1.20+cu12 上均无失败，各环境分别跳过 3、3、1、1 项。新增回归核对 0、1、4、5、31、32 个命中时全部 lane 取得的计数。Warp 1.12 与 1.20 的四个投票、部分 tile、混合终止与双流用例通过 Compute Sanitizer synccheck。RGB kernel 还在 CUDA 12 wheel 下离线编译至 sm_70、sm_120，在 1.20 默认 wheel 下编译至 sm_75、sm_120，并核对目标 PTX 的投票和位计数指令。运行与性能数据来自 sm_89。[CUDA 回归](../tests/test_rasterizer_cuda_contracts.py)

## 在哪里花时间

从已有的六视角连续 CUDA 时间线重新计数。Lego 共有 444 项 GPU 活动，流跨度 119.70 ms。两次排序加起来提交 144 项活动，累计 1.60 ms。像素反向阶段只有 12 项活动，却占 73.26 ms，其中六次像素 kernel 占 72.96 ms。Truck 的像素反向阶段占 166.34 / 278.60 ms。活动按发起工作的 Host 阶段归属，流跨度从首项 GPU 工作开始算到末项结束，包括中间空档。这里的累计归因用于找热点。实际训练步收益另用关闭采样的 Host 墙钟测量。[时间线解析](../benchmarks/analyze_raster_visibility.py)

Graphdeco 的 CUDA 实现让每个命中像素直接写入粒子梯度，gsplat 的 CUDA 实现先做 warp 内归约，再由一个 lane 写回。前一轮在 gswarp 中把所有贡献都改成直接写回，Lego 的光度步缩短、Truck 的光度步变长。保留已有合成递推和判定条件后，这一轮只改变相邻像素如何分组，以及哪些组值得付归约成本。[Graphdeco 写回](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/backward.cu#L535-L585) · [gsplat 归约](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/cuda/csrc/RasterizeToPixels3DGSBwd.cu#L228-L257) · [前一轮逐像素消融](checkpoint_replay.md)

把每个视角保存的 tile 范围、排序 ID 和每像素最后贡献者重放，统计同一个高斯在一个 32 像素组里实际命中多少像素。表内为六视角加总。每个像素的反向遍历顺序与阈值相同。

| 场景 | 非空组 × 高斯，16×2 | 非空组 × 高斯，8×4 | 8×4 组中仅 1–4 像素命中 | 8×4 组中至少 5 像素命中 | 两种分组的有效像素贡献 |
|---|---:|---:|---:|---:|---:|
| Lego | 9,858,870 | 7,834,974 | 2,824,546 | 5,010,428 | 78,828,643 |
| Truck | 22,756,500 | 18,934,164 | 5,561,019 | 13,373,145 | 255,381,638 |

旧实现为每个非空组执行三次向量归约。采用新规则后，Lego 需要三次归约的组数减少 49.2%，Truck 减少 41.2%。这里数的是执行归约的组；稀疏组可以由多个像素向同一地址原子加，硬件冲突率还取决于并发和调度。运行中复用原有的整组计数，无需另外收集直方图、回读 GPU 或按场景选择阈值。[独立重放](../benchmarks/checkpoint_lane_counts.py) · [运行时实现](../gswarp/_internal/backends/warp/backward_kernels.py)

## 为什么选这一组合

在同一公开光度步中每次只换像素反向。Warp 1.20 的首轮消融以镜像配对的步时变化中位数计，负值表示更快。后两行来自第二个进程。各轮的顺序、频率采样和原始时长均已记录。

| 改动 | Lego | Truck |
|---|---:|---:|
| 仅改成 8×4 | −4.03% | −3.20% |
| 仅改成 4×8 | −5.11% | −2.75% |
| 仅让 1–4 个命中像素直接写回 | −5.42% | −3.09% |
| 32 线程合作预取一批 ID、中心与锥矩阵 | +4.64% | +2.36% |
| 仅把无深度、无 alpha 的 RGB 导数路径特化 | −2.34% | −2.92% |
| 8×4、稀疏直接写回与 RGB 特化合用 | −12.32% | −9.59% |

8×4 在两份点云上都比 4×8 产生更少非空组。两种形状配合稀疏写回的端到端结果接近，合入一套分组即可。4 是本次验证的阈值，其他硬件和其他阈值的最优点未知。批量预取增加了访问和线程间交换，在两个场景都使光度步变慢，保留为实验对照。[消融实现](../benchmarks/pixel_group_trials.py)

## 公开调用的累计墙钟

使用同一 RTX 4060 Laptop 8 GiB、CPython 3.11.15、PyTorch 2.7.0+cu126、FP32、SH3。每个实现使用同一份已激活的叶张量，相同相机、目标图和视角序列。每步包括公开 Rasterizer 前向、RGB clamp、0.8 L1 + 0.2 (1 − SSIM) 和对全部六种输入求梯度。原生 CUDA 对照使用 Graphdeco `54c035f` 固定的 rasterizer `9c5c202` 和 fused-SSIM `1272e21`。旧 gswarp 与合入版仅替换反向 kernel，均使用自己的 fused SSIM。这里评估反复运行中的光度步，训练中的 Adam、增密、数据解码和冷编译需要另算。[相机、原生扩展与损失细节](checkpoint_replay.md)

每种实现先预热六个相机，再连续执行相同序列，只在块边界同步。每一对相邻块反转实现顺序和视角顺序。下表的秒数直接求和，节省比例等于两列总时间的差除以旧总时间。A/A 是合入版的第二个标签，用同一块顺序协议估计噪声。Lego 为 313,391 个粒子、800×800；Truck 为 2,063,090 个粒子、979×546。留出的 Chair 在优化确定后才测量，为 7K checkpoint、314,677 个粒子、800×800。

| Warp / 场景 | 每实现步数 | 旧 gswarp (s) | 合入版 (s) | 原生 CUDA (s) | 合入相对旧版 | A/A 相对合入版 | 合入更快的镜像配对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.20 / Lego | 144 | 13.747 | 12.645 | 9.068 | −8.01% | −2.25% | 3/4 |
| 1.20 / Truck | 144 | 26.816 | 24.658 | 23.641 | −8.05% | −0.96% | 4/4 |
| 1.20 / Chair | 144 | 15.645 | 12.493 | 9.906 | −20.15% | −1.36% | 4/4 |
| 1.12 / Lego | 144 | 12.265 | 10.691 | 8.595 | −12.83% | −0.23% | 4/4 |
| 1.12 / Truck | 144 | 15.618 | 10.434 | 13.491 | −33.20% | +30.47% | 4/4 |
| 1.12 / Chair | 144 | 10.576 | 10.459 | 7.866 | −1.10% | −4.55% | 3/4 |
| 1.8.1 / Lego | 72 | 6.712 | 5.247 | 4.269 | −21.82% | −0.78% | 2/2 |
| 1.8.1 / Truck | 72 | 14.701 | 11.721 | 11.807 | −20.27% | −0.43% | 2/2 |
| 1.8.1 / Chair | 72 | 7.361 | 5.669 | 4.796 | −22.99% | −0.26% | 2/2 |

1.12 的 Truck 中 A/A 的累计差达到 30.47%；Chair 有一个配对反向变慢 129%，其他三个分别缩短 12.1%、11.8%、10.1%。把所有步相加衡量了实际运行花掉的时间，也保留了切换运行状态时的代价。仅凭这轮数据无法将 Truck 的 33.20% 全部归因于实现，也无法把跨进程绝对时间拿来给 Warp 版本排序。

另起进程、更换顺序，每实现再连续计时 72 步。1.20 的 Lego 从 1.621 s 到 1.517 s（−6.41%，A/A −2.49%），Chair 从 1.567 s 到 1.493 s（−4.75%，A/A +3.22%）。同轮 Graphdeco 分别为 1.298 s、1.471 s。1.12 的 Truck 从 3.381 s 到 3.147 s（−6.95%，A/A −2.04%），Chair 从 1.628 s 到 1.405 s（−13.72%，A/A +12.16%）。这些数值支持选择新的 RGB 路径。特别是留出的 Chair，收益方向重现，幅度仍受运行状态影响。

## 像素反向的节省去了哪里

合入后重新追踪了旧反向、新反向及 Graphdeco 原生 CUDA。每种实现连续处理同样的六个视角，舍弃切换后的预热帧。下列数值均是六帧累计毫秒。这里两场景都处在比早期追踪慢的运行状态，各项差值只在同一份追踪内比较。

| 场景 / 实现 | 六次像素反向 kernel | 整段 GPU 流跨度 | 精确计数回读占用 Host | 回读期间前序阶段在 GPU 上执行 | 回读完成至 duplicate 的 GPU 空档 |
|---|---:|---:|---:|---:|---:|
| Lego / 旧 gswarp | 376.54 | 539.71 | 506.53 | 490.66 | 2.23 |
| Lego / 合入版 | 301.12 | 464.90 | 433.62 | 420.09 | 2.43 |
| Lego / 原生 CUDA | 193.50 | 387.89 | 382.55 | 373.65 | 1.61 |
| Truck / 旧 gswarp | 752.90 | 1,112.89 | 1,081.23 | 1,009.16 | 2.46 |
| Truck / 合入版 | 645.33 | 1,008.22 | 975.38 | 903.47 | 2.57 |
| Truck / 原生 CUDA | 598.94 | 1,000.22 | 985.52 | 963.08 | 0.89 |

Lego 六次像素 kernel 共省 75.42 ms，整段流缩短 74.81 ms；Truck 分别为 107.57 ms 和 104.67 ms。精确计数的回读方式相同，Host 却分别少等了约 73 ms 和 106 ms：前一帧反向更早完成，使下一帧到达回读时的排队工作减少。这里 Host 占用与 GPU 执行重叠，两列相加会把同一段时间算两次。副本完成至 duplicate 的空档仍是六帧约 2–3 ms；消除整个 Host 等待不能视作移除 `.item()` 可获得的管线收益。原生一列取该实现的同步计数拷贝边界。[此前对 scan、回读和预分配的干预实验](binning_readback.md)

## 导数与兼容边界

共用的像素反向在既需要几何梯度，又需要特征梯度，并且没有有效的深度和 alpha 上游梯度时选择 RGB 特化。调度器把这一条件加入已记录 launch 的缓存键，允许同一计算图先后按不同输出求导。带辅助导数、只需一组输入导数、确定性反向各自走对应路径。正常光度训练中的浮点写回顺序随分组改变；要求逐位重现时仍可使用已有的确定性模式。新的工作分组使用仓库已依赖的 Warp tile 操作。[调度代码](../gswarp/_internal/backends/warp/backward_ops.py) · [Warp 版本及 wheel 选择](warp_version_selection.md)

在 Warp 1.20 对 Lego、Truck 各两个视角的六种叶梯度逐一和旧反向比较。RGB 光度目标的最大逐张量相对 L1 分别为 4.55×10⁻⁶、1.04×10⁻⁴，都出现在旋转梯度；对应的 A/A 为 2.82×10⁻⁶、5.43×10⁻⁵。混合 RGB、深度和 alpha 仍用原有分组，对 Truck 的相对 L1 最大为 1.03×10⁻³，同轮 A/A 为 1.02×10⁻³。该项量出了非确定性原子累加的实际波动。另用独立的单高斯解析导数逐像素加权，在 31×19 的边缘 tile 上对同一张图先后求 RGB、混合、RGB 梯度，覆盖重复调用和缓存切换。[解析回归](../tests/test_rasterizer_cuda_contracts.py)

Warp 1.8.1、1.12.0、1.20.0 默认 wheel 和 1.20.0+cu12 各跑 89 项仓库测试，旧版各跳过三项，1.20 两种 wheel 各跳过单机无法执行的双卡用例。在 1.12 与 1.20 对解析切换、侧流冻结参数、缺失输出导数和双流对照运行 Compute Sanitizer，两次 memcheck 与两次 synccheck 各报 0 个错误。首次使用 RGB 特化会生成独立的 Warp 模块；本机一次 1.20 冷编译日志为 806 ms。墙钟表采用预热后的成本。

另在本机已有的原生 Python 3.10.11、PyTorch 2.7.0+cu126 和 Warp 1.12 下复跑仓库测试，89 项中 86 项通过、3 项跳过。

## 合成输入的收益边界

以 800×800、SH3、六个可导输入固定，分别改变可见数、点数和投影大小。五种 workload 在 1.12 / 1.20 各累计 72 个完整光度步，沿用合成基准的原始 RGB 损失。300K 的小投影、大投影和高可见小投影三组，两版本的累计时间均缩短（4.8% 至 17.7%）。65,536 粒子组在 1.20 的第一轮慢 11.2%，但 A/A 相差 20.7%。将相同 72 步改为每块 3 步、24 块交错，1.20 与 1.12 均缩短 6.6%，两边各 12 个镜像配对全部同向。

300K 高可见、较大投影的输入是证据最弱的一组。缩短计时块后，1.20 从 1,112.39 ms 到 1,046.35 ms（−5.94%，A/A +0.30%）；1.12 从 2,430.59 ms 到 2,436.03 ms（+0.22%，A/A −8.29%）。1.12 的 12 个配对有 10 个变快，几次较慢的块足以吃掉累计收益。在这种工作区间，不能据此承诺总步时会降低。[固定可见度与投影的基准](../benchmarks/pixel_group_workloads.py)

## 复现

使用前一轮的 Graphdeco 数据和已编译扩展，将仓库根和 tests 加入 PYTHONPATH。旧反向来自本地历史 `7d880b9`，旧前向对照来自 `25c2d95`。可用 `--adjoint-source` 指定从该提交预先导出的 backward_kernels.py。在探针和吞吐测量之间单独启动进程。以下参数运行 144 个纳入计时的光度步／实现；Chair 另加 `--iteration 7000`。

```text
python benchmarks/checkpoint_replay.py --checkpoint CHECKPOINT --data DATA --cuda-package CUDA_PACKAGE --cuda-ssim CUDA_SSIM --modes new base16 aa native --blocks 8 --repeats 3 --seed 619 --diagnostics --output replay.json
python benchmarks/checkpoint_lane_counts.py --checkpoint CHECKPOINT --data DATA --widths 16 8 4 --output lanes.json
python benchmarks/pixel_group_workloads.py --modes base16 new aa --blocks 6 --steps 12 --output footprints.json
python benchmarks/pixel_group_workloads.py --cases mixed65 high --modes base16 new aa --blocks 24 --steps 3 --seed 461 --output short.json
nsys profile --trace=cuda,nvtx --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop -o replay python benchmarks/checkpoint_replay.py --checkpoint CHECKPOINT --data DATA --cuda-package CUDA_PACKAGE --cuda-ssim CUDA_SSIM --trace --modes base16 new native --output meta.json
nsys export --type=sqlite --output replay.sqlite replay.nsys-rep
python benchmarks/analyze_raster_visibility.py replay.sqlite --output timeline.json
```
