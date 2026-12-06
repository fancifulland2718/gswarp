# 投影预处理的 Torch → Warp 参数准备

保留 `d0a7988` 的实现。RTX 4060 Laptop 8 GiB、Torch 2.7.0+cu126、Warp 1.20 上，Truck 的 SH3 普通训练步在 24 步连续块中从 **7.444 到 7.304 ms/步**，相同新版重跑为 **7.315**，同输入的 Graphdeco CUDA 3DGS 为 **5.128**。每种实现累计 1,536 步。改动集中在每帧重复的 Host 工作，点数、排序长度、GPU kernel 和像素计算保持一致。[逐块时间、视角、版本、原生扩展摘要及数值](projection_dispatch_evidence.json)

## 16 个数组参数如何传递

融合 scale/rotation 投影每次提交 6 个数组输入、10 个数组输出。旧版将它们分别包装为完整 Warp 数组，再给已记录的 command 设置参数。正式版 `wp.from_torch(..., requires_grad=False, return_ctype=True)` 可直接构造 launch 所需的描述符。Warp 返回的对象持有 Torch 张量，复用的 command 又能持有传入的参数。gswarp 已有的 `TransientLaunchArrayScope` 将两者分开，向 command 提交不带张量所有权的描述符副本。[Warp 1.20 Torch 互操作](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/torch.py) · [gswarp 作用域实现](../gswarp/_stream.py)

9 个数组只需活到本次提交。标准反向还会消费位置、尺度、旋转、两个相机矩阵、协方差和半径，因此每个前向图持有这 7 项准备好的输入或输出；Flow、原始兼容路径无需保存这组视图时，16 项都按本次调用管理。SH 前向直接复用同一份位置描述符，非连续位置也只需准备一次。反向继续检查 PyTorch 解包后的张量地址，支持 saved-tensor hooks 恢复到新存储。[投影与 SH](../gswarp/_internal/backends/warp/preprocess_ops.py) · [反向地址核验](../gswarp/_internal/backends/warp/backward_ops.py)

在同一轮 Warp 1.20 普通步中轮换原实现、仅替换 9 项、全部替换 16 项。完整预处理的 Host 提交中位数依次是 **0.412 / 0.387 / 0.325 ms**。这次对照定位了值得继续处理的 7 项。最终版再复用 SH 的位置参数，另一次三组相机的对照中，预处理从 **0.557 到 0.407 ms**。计时在真实前向的预处理入口和返回处读取主机时钟，覆盖 SH 和分配，不在阶段内同步 GPU。另用 cProfile 看调用组成，普通步主线程可见的 `from_torch` 从 **45 到 44 次**，插桩累计从 1.172 到 0.930 ms/步。多数收益来自每次参数准备更轻，实际只少了一次调用。[测量入口](../benchmarks/training_phase_samples.py)

## 放回训练循环

Truck 缩到 320×178，分别从 PLY 固定抽取 16,384 和 65,536 点。表中取两组互不重叠的训练视角，每组四个，每块连续轮换六遍，轮换实现顺序，八块合计 192 步/视角组。gswarp 与原生 CUDA 各自使用配套的 rasterizer 和 fused-SSIM。两边都有 CPU 图像及掩码上传、参数激活、光度前反向、日志标量回读和六组稠密 Adam；6000–9999 阶段还采集增密统计。表中均为连续块总墙钟除以步数，单位 ms/步。A/A 是完全相同的新实现。

| 点数 | 阶段 | 基线 | 当前 | A/A | 原生 CUDA |
|---:|---|---:|---:|---:|---:|
| 16,384 | 增密期普通步 | 7.291 | 7.144 | 7.103 | 5.097 |
| 16,384 | 停止增密后 | 7.059 | 7.013 | 7.014 | 4.747 |
| 65,536 | 增密期普通步 | 8.073 | 7.950 | 7.961 | 5.644 |
| 65,536 | 停止增密后 | 7.353 | 7.110 | 7.182 | 5.026 |

将当前与 A/A 两次同实现的墙钟等权合并，长块总收益为 **1.80%**。以点数、阶段、相机组为层，对相邻的正反序块成对重采样 4,000 次，条件于这些样本的 95% 百分位区间为 **1.17%–2.47%**。16K 后期单独区间跨零，两组视角的方向也有反转。四步短块单独看，三组视角的合并收益为 1.63%，区间为 −2.65%–6.01%。这两种计时粒度说明了为何用更长的连续块作决定。短块运行中断过的一组从头重跑，汇总只使用完整文件。此轮只研究普通步，长程训练估计仍以原有分阶段报告为准。[既有训练日程及估计](training_time_projection.md)

Lego 320×320 的纯光度前反向中，保留屏幕梯度时，16K 累计从 3.898 到 3.729 ms/步，65K 从 5.180 到 5.059。65K 冻结屏幕梯度的首轮却从 4.824 到 4.991。复核时共享当前 GPU kernels 和整个反向实现，仅切换前向参数准备，每块拉长到 24 步；冻结时两组视角分别从 5.043 到 5.066、5.012 到 4.939 ms/步。这个子路径的净时间差较小，方向依赖样本。[光度步对照](../benchmarks/small_raster_overhead.py)

## 数值与生命周期

* 在上述 Lego 样本逐视角核对 RGB、半径和全部辅助输出，基线与当前逐元素相同。对所有可训练输入计算梯度，已测的最大相对 L1 误差为 **7.09×10⁻⁷ 以下**，覆盖请求和冻结屏幕梯度。
* 对非连续位置输入同时保留两个 SH 图，逆序反向。基线共制作 4 个连续位置副本，图活跃时 2 个仍存活；只改 16 项描述符的中间版会留住 4 个。最终版共制作 2 个，各图持有一个。释放两个图后，三个受测 Warp 版本上的副本存活数都为 0，command 缓存仍热。
* 同一测试过程中，在基线 `b64f526` 复现了预计算颜色与非连续 xyz 组合的反向错误。未启用 SH 时，一个未读取的参数槽仍尝试将原始非连续张量包装为 `vec3`。现在该槽复用前面已准备好的位置。回归覆盖相同点数的两个非默认流、非连续位置/相机/尺度/旋转、预计算颜色与 SH、逆序反向以及图释放。[回归测试](../tests/test_rasterizer_cuda_contracts.py)

Warp 1.20、1.12、1.8.1 均运行 92 项仓库测试，分别跳过 1、3、3 项，其余通过。旧版也支持直接描述符。此次保留原有 Python、Warp 与 GPU 支持合同，继续使用原有公开入口。单卡测量未覆盖多 GPU。原有 binning 精确计数回读与跨设备策略见[版本选择](warp_version_selection.md)。

## 复现

在[已有小点云普通步命令](small_training_overhead.md)中，使用 `--projection-base b64f526 --consecutive --ordinary-steps --upload-opaque-mask --phase-starts 6000 22000 --views 4 --max-width 320`，分别取 `--point-limit 16384` 和 `65536`。原生 CUDA 扩展、原生 SSIM、PLY、相机与标量日志沿用相同路径。

* 24 步连续块使用 `--queued-repeats 6 --blocks 8`。两组 `--seed / --view-offset` 为 521/0、311/13。
* 四步块使用 `--queued-repeats 1 --blocks 20 --profile-dispatch`，Warp 1.20 另加 818/29。Host 与 cProfile 使用计时块之外的附加步，保留同步边界。要在同一轮加入历史中间版，可加 `--projection-alternative ef8fa95`（9 项）或 `6417e3c`（16 项）。
* Lego 沿用 `benchmarks/small_raster_overhead.py`，增加 `--base b64f526`，取种子 313、563。65K 共享 kernel 的复核另加 `--projection-only --blocks 16 --camera-cycles 6`。各次运行单独指定 `--output`。
