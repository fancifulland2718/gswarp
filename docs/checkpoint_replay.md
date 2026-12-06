# 已训练点云上的 CUDA 3DGS 对照

后续将逐像素写回限制在只有 1–4 个像素命中的组，并在三份点云上复测了合入后的常规 RGB 反向。本文的“现实现”与数据对应 `7d880b9` 阶段。[后续分组、梯度和连续光度步对照](pixel_adjoint_pipeline.md)

保留 `09e196b` 的前向像素提前退出。它能缩短公开前向，光度步能收回多少取决于反向占比和运行状态。Lego 上，Graphdeco 在三个独立进程的全部 16 个镜像配对中更快。Truck 上两种实现的排名发生过反转。仅凭合成输入的投影尺度或排序后的引用数来选择后端，会漏掉这个差异。[合成输入上的前向消融](sparse_forward.md) · [逐块、逐视角及时间线数据](checkpoint_replay_evidence.jsonl)

## 同一份点云、相机和损失

复用本机已有的 iteration 30000 点云。Lego 来自 gswarp 训练的黑背景模型，取六张训练图。Truck 来自 Graphdeco CUDA 训练的模型，在按名称排序的相机中等距取六张。Truck 的标定尺寸为 1957×1091，实际 JPEG 为 979×546，按宽高分别缩放焦距以保留原视场。两边共用全部高斯及相同的 FP32 SH3、相机、目标图、黑背景、默认流及六类求导输入。每次计时覆盖公开光栅化、0.8 L1 + 0.2 (1 − SSIM) 以及对六个已激活参数张量的稠密梯度。图像解码、参数激活、优化器和增密均在这个边界之外。

| 输入 | 分辨率 | 粒子数 | 每视角可见数 | gswarp tile 引用 | Graphdeco tile 引用 |
|---|---:|---:|---:|---:|---:|
| Lego | 800×800 | 313,391 | 313,391 | 733,800–856,824 | 1,484,524–1,769,099 |
| Truck | 979×546 | 2,063,090 | 596,541–914,948 | 1,621,778–1,998,701 | 3,831,256–4,879,411 |

RTX 4060 Laptop 8 GiB、Windows WDDM、CPython 3.11.15、PyTorch 2.7.0+cu126、Warp 1.20.0 默认 wheel。原生参考为 Graphdeco `54c035f`，包括 CUDA rasterizer `9c5c202` 及该仓库固定的 fused-SSIM `1272e21`，均在本机为 sm_89 编译。gswarp 使用默认光栅路径和自己的 fused SSIM。两者执行各自的覆盖和附加输出，损失只读 RGB。使用同一稠密 SH 张量，跨实现比较范围止于光度梯度。[Graphdeco 渲染入口](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/gaussian_renderer/__init__.py#L93-L115) · [上游损失](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/train.py#L107-L115) · [原生 fused-SSIM](https://github.com/rahul-goel/fused-ssim/tree/1272e21a282342e89537159e4bad508b19b34157)

## 光度步的收益能否复现

每种实现先热身六个视角，然后连续测两遍，到块尾同步。相邻两个块反向执行实现和相机序列，算术平均这两个块的每帧耗时，再计算同一配对内的百分比变化。表中取各配对百分比的中位数，负值表示箭头右侧耗时更短。A/A 以两个名字执行同一份 gswarp 代码。各进程独立启动，表内保留了全部样本。

| 场景 / 随机种子 | 镜像配对数 | 旧前向 → 现前向 | 现前向 → 同实现 A/A | gswarp → Graphdeco 原生 | 现反向 → 加权后缀 |
|---|---:|---:|---:|---:|---:|
| Lego / 301 | 6 | −3.97% | +1.85% | −15.88% | — |
| Lego / 871 | 5 | −6.30% | −3.04% | −32.16% | −2.04% |
| Lego / 719 | 5 | −2.24% | +0.57% | −18.47% | −1.65% |
| Truck / 301 | 6 | −6.03% | +3.60% | −9.76% | — |
| Truck / 871 | 5 | −13.00% | +11.91% | +2.85% | +1.23% |
| Truck / 719 | 5 | −3.54% | +2.86% | +9.86% | −0.87% |

301 直接对原始渲染 RGB 求损失，以便和前次消融衔接。871、719 对两边的渲染 RGB 都加了上游使用的 [0,1] clamp，并更换随机顺序。301 还交叉替换了两边的 SSIM。在 gswarp 上只换 CUDA fused-SSIM，Lego、Truck 的配对中位步时分别变化 −1.41%、−0.55%，单组均出现反向变化。在原生 rasterizer 上换回 CUDA fused-SSIM 分别变化 −0.93%、+0.83%。同一张原始渲染图上，两种 SSIM 标量最大绝对差小于 9e−7。旧、新 gswarp 的 12 张原始 RGB 逐位一致，Graphdeco 相对 gswarp 的逐图相对 L1 不超过 1.7e−6，单个通道的最大绝对差为 0.00492。

Truck / 871 的第 6 块内，同一批点、相机和损失，A/A 路径约 65 ms，下一块约 47 ms；更早的块里相同代码常超过 180 ms。块端记录的 SM 频率也从约 1.8–2.0 GHz 变至约 2.3 GHz。Torch 保留的显存约 1.75 GiB，贯穿这次切换。两次频率采样无法确定整个块的供电、系统竞争或驱动调度状态，故保留异常块，并单列独立进程交叉验证。历史 Truck 训练日志记录的全程平均迭代为 69.48 ms，最后 1,000 步平均 14.38 FPS；训练阶段、计时边界和系统状态均不同，不能用来计算本轮加速比。

Truck 单独运行一个实现，每进程三块，顺序为旧、新、原生、原生、新、旧。两个独立进程各自的块中位数为 **旧 49.68 / 50.48 ms，新 47.99 / 49.32 ms，Graphdeco 52.79 / 52.21 ms**。这次每个进程只执行一种实现，复现了 719 下的排名。Lego / 719 的块中位数为旧 21.35、新 21.13、Graphdeco 17.23 ms。不能把一个场景的差额推广到另一个场景。

## 读取精确引用数时，GPU 在做什么

用 Nsight Systems 将 CUDA 活动按提交调用归属于前向、损失或反向，逐工作负载先丢弃切换后的第一帧，再取六个视角的中位数。下面是第一份时间线，单位 ms。前、反向 GPU 列统计该流实际 kernel、memcpy、memset 的持续时间。Host 读回时与前序阶段重叠的时间是区间交集；回读后空档是复制结束到启动引用填充之间，扣除同一流上有活动的部分。原生 CUDA 也同步读回精确数。Truck 的 gswarp 使用 int64 检查总数，Lego 使用 int32，分析器按实际复制宽度识别。

| 场景 / 实现 | 前向 GPU | 光度反向 GPU（含损失反传） | 像素反向 kernel | 精确数 Host 读回 | 其中前序阶段仍在该流执行 | 读回后的流空档 |
|---|---:|---:|---:|---:|---:|---:|
| Lego / gswarp | 3.22 | 14.92 | 12.21 | 15.10 | 14.12 | 0.26 |
| Lego / Graphdeco | 4.27 | 10.66 | 8.16 | 13.50 | 12.71 | 0.10 |
| Truck / gswarp | 10.40 | 34.89 | 27.31 | 40.61 | 35.94 | 0.34 |
| Truck / Graphdeco | 12.54 | 37.34 | 30.43 | 48.32 | 45.93 | 0.16 |

Lego 即便少约一半 tile 引用、前向也确实更快，像素反向仍多花了约 4.05 ms。回读之前的大部分等待落在已提交的前序 GPU 工作上；优先缩短像素反向还有机会同步缩短下一帧的 Host 等待。已有固定计数反事实实验量过可收回的连续步时，本轮的空档是现实帧上的归因，不是完全移除同步后的加速承诺。[先前的读回反事实](binning_readback.md)

## 反向算法

现实现和 Graphdeco 都把后方颜色递归合成，再乘当前透射率。gsplat 的加权后缀把每个点的颜色按其最终贡献权重加入累积量。设当前点前方透射率为 T，透明度为 α，颜色为 c，后方颜色对最终像素的已加权贡献为 B；当前颜色项对 α 的导数为 T·c − B/(1−α)。基准只替换这段递推，沿用 gswarp 的深度、alpha、阈值、贡献顺序、梯度归约和写回契约。[Graphdeco 后缀递推](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/backward.cu#L525-L566) · [gsplat 的加权后缀](https://github.com/nerfstudio-project/gsplat/blob/937e29912570c372bed6747a5c9bf85fed877bae/gsplat/cuda/csrc/RasterizeToPixels3DGSBwd.cu#L194-L245)

原始与加权后缀的 sm_89 编译结果分别为 127 和 102 个寄存器/线程，均无 local memory，静态共享内存均为 128 B。第一份时间线上的像素反向 kernel 为 Lego 12.21 → 12.08 ms、Truck 27.31 → 26.85 ms。完整光度步的差值和 A/A 波动同量级。每个场景取两个视角，每个视角分别施加光度损失和混合 RGB、深度、alpha 的空间变化上游梯度，对六个输入取逐张量最大相对 L1。Lego 的加权后缀为 4.52e−6、1.60e−5，A/A 为 3.32e−6、2.15e−5；Truck 分别为 7.30e−5、1.06e−3，A/A 为 3.92e−5、1.03e−3。数值接近现有原子累加的波动范围，但舍入次序确实改变。

## 写回粒子梯度的粒度能改变结论

Graphdeco 的 CUDA 反向让每个有效像素直接原子累加颜色、中心、锥矩阵和不透明度梯度。gswarp 先在 2×16 像素的 warp 内投票，命中后归约为该粒子的一组写回。将 gswarp 单独换为逐像素原子累加，保留相同的遍历、几何、后缀递推和张量布局，可直接测出这项取舍。[Graphdeco 原子写回](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/backward.cu#L535-L585)

| 输入 | 逐像素写回的光度步变化，种子 187 / 943 | 种子 943 的现实现 → 逐像素 ms¹ | 独立 RGB 光栅反向 event，现实现 → 逐像素 ms² |
|---|---:|---:|---:|
| Lego | −22.44% / −14.01% | 19.41 → 16.61 | 14.32 → 11.52 |
| Truck | +11.58% / +13.64% | 44.27 → 50.33 | 36.01 → 41.76 |

¹ 两个独立进程各有三个正反顺序配对。百分比为配对差中位数，毫秒列为各自六块的中位数。相同场景的六个配对方向一致。种子 943 两场景的 A/A 配对差绝对值都小于 1.4%。² 每视角先预热，再以相同的 RGB 上游梯度分别同步前、反向；表内是六个视角各四个样本中位数的均值。该诊断与连续光度步的同步边界不同。

以保存的 tile 范围、排序列表、几何和最后贡献者编号，将相同的阈值判断重放到每个 2×16 像素组。Lego 和 Truck 各有 25.8% 和 24.7% 的候选组引用已越过组内最后贡献者；实际遍历的 2,852 万和 6,397 万个组引用中，又分别有 **65.4% 和 64.4%** 全组无贡献。非空组平均有 **8.0 和 11.2 个**有效像素。空组比例几乎相同；Truck 的非空组归约能合并更多对同一粒子的写入。该统计能解释归约的代价与收益为何可能随场景改变。它没有测出硬件原子冲突率，也不足以从两个场景拟合通用切换阈值。[按视角的 0–32 lane 直方图](checkpoint_replay_evidence.jsonl) · [独立重放与循环次数校验](../benchmarks/checkpoint_lane_counts.py)

第二份 Nsight 追踪反转了基准顺序，并插入逐像素变体。在这份较慢的追踪里，两场景的逐像素 kernel 都短于现有归约（Lego 60.73 → 40.32 ms，Truck 126.97 → 104.88 ms）。Truck 的这一单次 kernel 排名与两个独立进程的连续步结果相反。即使找到了热点，也需要以可重复的正常调用来决定是否接入。

逐像素变体在 Lego 光度梯度上的最大逐张量相对 L1 为 5.69e−6。在混合 RGB、深度、alpha 导数上达到 2.63e−4，同轮 A/A 为 1.19e−5。Truck 的两种目标分别为 1.78e−4、6.29e−4。不同写回次序会影响浮点累加，特别是有抵消的导数。逐像素写回和加权后缀均保留为可复现的基准选项。常规训练继续用原有归约，公开 API 和版本策略沿用原结论。若要接入逐像素写回，有价值的证据是让同一场景跨相机或训练阶段越过同一条可预测的收益边界，并验证混合导数的误差预算。[版本及安装策略](warp_version_selection.md)

## 复现

运行环境需有 gswarp、Warp、PyTorch、Pillow、plyfile，以及与当前 PyTorch/CUDA 匹配的 Graphdeco rasterizer 和 fused-SSIM 扩展。这些是基准依赖。参数 CHECKPOINT 指含 point_cloud/iteration_30000 和 cameras.json 的模型目录，DATA 指原始图像数据集。CUDA_PACKAGE、CUDA_SSIM 分别是对应 Python 包的父目录。将仓库根和 tests 加入 PYTHONPATH，并保留本地历史对象 `25c2d95` 供旧前向消融使用。[基准实现](../benchmarks/checkpoint_replay.py)

```text
python benchmarks/checkpoint_replay.py --checkpoint CHECKPOINT --data DATA --cuda-package CUDA_PACKAGE --cuda-ssim CUDA_SSIM --raw-rgb --output raw.json
python benchmarks/checkpoint_replay.py --checkpoint CHECKPOINT --data DATA --cuda-package CUDA_PACKAGE --cuda-ssim CUDA_SSIM --modes old new aa weighted native --blocks 10 --seed 871 --diagnostics --output adjoint.json
python benchmarks/checkpoint_replay.py --checkpoint CHECKPOINT --data DATA --cuda-package CUDA_PACKAGE --cuda-ssim CUDA_SSIM --modes new --blocks 3 --seed 871 --isolated --output single.json
python benchmarks/checkpoint_replay.py --checkpoint CHECKPOINT --data DATA --cuda-package CUDA_PACKAGE --cuda-ssim CUDA_SSIM --modes new aa pixel_atomics --blocks 6 --seed 187 --diagnostics --output atomics.json
python benchmarks/checkpoint_lane_counts.py --checkpoint CHECKPOINT --data DATA --output lanes.json
nsys profile --trace=cuda,nvtx --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop -o replay python benchmarks/checkpoint_replay.py --checkpoint CHECKPOINT --data DATA --cuda-package CUDA_PACKAGE --cuda-ssim CUDA_SSIM --trace --modes new weighted native --output meta.json
nsys export --type=sqlite --output replay.sqlite replay.nsys-rep
python benchmarks/analyze_raster_visibility.py replay.sqlite --output timeline.json
```
