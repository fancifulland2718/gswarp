# 小点云训练里每步重复的工作

在 RTX 4060 Laptop 8 GiB、Torch 2.7.0+cu126 上，16,384 点的 Lego 每次光度前反向省约 0.15 ms。可以直接采用的改动在预处理的 SH 输出和可见掩码上。冻结屏幕坐标时还可少分配一块梯度。增密统计、Adam 的效果则取决于调用方。下表用同输入的 Graphdeco CUDA rasterizer 与原生 fused-SSIM 作直接对照。[逐块墙钟、视角、梯度核验及原生二进制摘要](small_training_overhead_evidence.json)

## 已接入的两项改动

* 每次 SH 前向原先分配并清零 RGB 和 clamped，接着用 SH kernel 的两份输出覆盖这两个变量。现在在实际使用颜色的分支中构造结果。融合 scale/rotation 的投影 kernel 直接写 bool 可见掩码。Torch profiler 在一次前向中确认去掉两次清零和一次 int32 转 bool，合计少申请 `19N` 字节，在两个规模分别为 304 KiB、1,216 KiB。这是单次申请量的差，显存池峰值另受其他张量生命周期影响。预计算颜色仍返回全 false 的 clamped，预计算协方差仍转换其原有投影路径的掩码。
* 同时训练 3D 坐标、形状和外观时，调用方可以冻结屏幕坐标占位张量。几何反向照常把像素空间的导数传回 3D，只略过单独导出 `grad_means2D[N,3]` 的申请和写入，每步再省 192 KiB 或 768 KiB。收集增密统计等需要该梯度的步骤仍会得到原值。[前向](../gswarp/_internal/backends/warp/preprocess_ops.py) · [反向](../gswarp/_internal/backends/warp/backward_ops.py)

Lego，320×320，SH3，普通 raster + clamp + L1/SSIM + 对所有可训练输入求导，排除 Adam。基线为 `0ef7f6a`，改动为 `330ab77`。Warp 1.20 下每个点数两组视角，每组 12 块，每块相同四个视角各跑三次。表中单位为累计墙钟毫秒/步。A/A 是相同新版实现重跑一次。

| 点数 | 屏幕梯度 | 基线 | 当前 | A/A |
|---:|---|---:|---:|---:|
| 16,384 | 需要 | 3.93 | 3.77 | 3.82 |
| 16,384 | 冻结 | 3.86 | 3.80 | 3.76 |
| 65,536 | 需要 | 5.10 | 4.95 | 5.03 |
| 65,536 | 冻结 | 4.74 | 4.75 | 4.75 |

16K、需要屏幕梯度时两个视角组分别快 2.9% 和 4.9%。65K、冻结时分别快 1.3% 和慢 1.6%，这项改动的确定收益是缓冲区。Warp 1.12 另测 16K 的一组视角。所有五次运行中，两种梯度配置均逐视角比较 RGB、radii 和全部元数据，逐元素相同；各可训练输入梯度最大相对 L1 误差为 9.87×10⁻⁷ 以下。Warp 1.20 / 1.12 / 1.8.1 各执行 91 项仓库测试，分别跳过 1 / 3 / 3 项，其余通过。已有非默认流测试同时覆盖 scale/rotation、预计算协方差和冻结输入。[数值与分配基准](../benchmarks/small_raster_overhead.py) · [CUDA 契约测试](../tests/test_rasterizer_cuda_contracts.py)

## 训练器里的三个候选

两组各四个 Truck 训练相机，320×178，SH3，16K 或 65K 粒子从同一 PLY 在 CPU 上抽取。每组 12 个四步连续块，在各实现间轮换出场顺序。每块重新加载相同参数，按同样的步骤预热 Adam；所有普通步都含目标与掩码上传、光度损失、反向、日志标量回读、六组稠密 Adam 更新和清梯度。阶段 6000–9999 采集增密统计，22000–30000 已停止增密。测试固定拓扑，比较普通步累计时间。表中的 A/A 重跑 gswarp 普通实现，毫秒/步按总墙钟计算。

| 阶段 | 点数 | 原生 CUDA | gswarp | A/A | 原生 CUDA + 候选 | gswarp + 候选 |
|---|---:|---:|---:|---:|---:|---:|
| 增密，融合统计 | 16,384 | 8.22 | 8.71 | 8.03 | 5.26 | 10.34 |
| 增密，融合统计 | 65,536 | 13.70 | 17.41 | 18.06 | 12.62 | 17.39 |
| 后期，省可见索引与屏幕梯度 | 16,384 | 6.54 | 7.35 | 7.40 | 5.26 | 8.87 |
| 后期，省可见索引与屏幕梯度 | 65,536 | 11.03 | 18.28 | 17.43 | 11.82 | 17.99 |

**增密统计。** 每个高斯独占一行。一个 kernel 在 `radii[i]>0` 时更新最大半径、二维梯度范数之和与次数，可以直接消费输出，省去 `nonzero` 和多次索引。100 次视角更新后，用独立 CUDA stream 比较原方案，最大半径和计数逐项相等，梯度和最大绝对差 1.50×10⁻⁷ 以下；所有受测点在阈值 0.0002 上的选择相同。原生 CUDA 的 16K 两个视角组各有 11/12 个块获益，配对中位数分别快 10.4% 和 8.9%。gswarp 在一组持平，另一组中位数快 6.8%，较慢块可抵消收益。简单 Torch 掩码版也随视角变化。融合版本保留为训练器基准，库内不增加运行时策略。[融合统计实现](../benchmarks/densification_stats.py)

**停止增密以后。** Graphdeco 的这份稠密配置已没有消费者使用可见索引和屏幕梯度，可以省掉 `nonzero` 并复用一个冻结的零张量。65K 上两个视角组仅省可见索引时配对中位数快 8.0% 和 4.4%；其中一组累计仅从 16.21 到 16.13 ms/步。两项一起开启的整块收益也有反转。使用屏幕梯度的自定义损失或可见性消费者要按自身逻辑保留输入。库能保证的是遵从实际传入的梯度需求。训练器决定何时停止采集。[Graphdeco 训练循环](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/train.py)

**融合 Adam。** 独立轮换 `torch.optim.Adam(fused=True)` 与普通 Adam。在 65K gswarp 上，增密期由 15.82 到 24.14 ms/步，后期由 16.55 到 25.07 ms/步；两个视角组均退化。16K 增密期的两组配对中位数方向相反。当前证据支持沿用普通 Adam。以上两组训练器实验独立计时，有些慢块明显拉高累计值；原始逐块结果保留相机顺序，便于区分典型步与总用时。这些数据不能外推 30K/50K 的新速度。[分阶段的整程估计](training_time_projection.md)

## 下一个值得量的调用点

这个调用点现已完成实现和复测。16 项投影参数与 SH 的位置复用在 24 步连续块中合计缩短约 1.8% 的普通训练时间。[投影调度、原生 CUDA 对照及适用范围](projection_dispatch.md)

在另一次四步采样中，对执行训练的 Python 线程打开 cProfile。16K、65K 的两个阶段，每步都看到 45 次 `wp.from_torch`。其中投影预处理 16 次、SH 5 次、前向渲染 11 次，分箱直接调用 10 次、scan 1 次、即时描述符 2 次。包装累计 1.08–1.13 ms/步。最值得单独对照的是投影预处理：首次记录 command 后，每次热调用仍会为 16 个数组建视图，其中一部分还要随当前 Autograd 图交给反向。应只尝试缩短同次调用中参数的包装路径，并检查重叠图、跨流以及完整步墙钟。历史上单纯跨阶段复用八个描述符，300K 连续步只变化约 0–0.03 ms。[以往描述符复用对照](sparse_forward.md)

同一插桩里，binning 的精确计数 `.item()` 仅占 0.037–0.057 ms/步。65K 日志 `loss.item()` 处测得 1.19–1.37 ms/步，期间可能在等待此前的 GPU 工作。cProfile 会改变提交间隔，这两个 Host 值均不能当作消除调用可得的加速，也不能用来判断 GPU 空档。中大场景另有包含 GPU 时间线的读回实验。[Host 等待与后续 GPU 空档](pixel_adjoint_pipeline.md)

## 复现

在仓库基准环境中运行，使用与[普通步重放](training_time_projection.md)相同的包路径与数据。Lego 的 `--seed` 取 313、563，点数分别取 16384、65536。

```text
python benchmarks/small_raster_overhead.py --checkpoint LEGO_CHECKPOINT --data LEGO_DATA --point-limit 16384 --seed 563 --output raster.json
```

Truck 的普通步命令加 `--ordinary-steps --consecutive --upload-opaque-mask --phase-starts 6000 22000 --max-width 320 --views 4 --blocks 12 --point-limit 16384 --compare-density`。分别使用 `--seed 521 --view-offset 0` 和 `--seed 311 --view-offset 13`，再复测 65536 点。将 `--compare-density` 换成 `--compare-trainer` 得到 Adam 对照；换成 `--profile-dispatch --blocks 2` 得到调用归因。复现命令需要提供各自的 `--output` 路径。[训练步采样器](../benchmarks/training_phase_samples.py)
