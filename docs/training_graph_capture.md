# 光度训练的 CUDA Graph 捕获

gswarp 的默认执行路径复用 Warp 的 launch command、SSIM workspace 和调度计划，每次调用仍由 Host 提交。PyTorch 提供的 `torch.cuda.make_graphed_callables` 可以在选定可调用对象上自动预热、捕获前反向并接入 Autograd。本次在 RTX 4060 Laptop、Torch 2.7.0+cu126 的真实点云上测了整段 Rasterizer、自动捕获的图像损失和显式单图回放。[PyTorch 自动捕获接口](https://docs.pytorch.org/docs/2.7/generated/torch.cuda.make_graphed_callables.html) · [Warp 1.20 捕获接口](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/utils.py) · [原始计时与数值](training_graph_capture_evidence.json)

## 捕获边界

PyTorch 还有编译器入口 `torch.compile(mode="reduce-overhead")`，会尝试对合适的 CUDA 区域使用图。本机的 Windows Torch 环境未安装 Triton。本次的自动捕获计时直接来自 `make_graphed_callables`，因此测到的是调用和回放收益，不能推断 Inductor 的算子融合收益。[PyTorch 编译模式](https://docs.pytorch.org/docs/2.7/generated/torch.compile.html)

- **整个公开 Rasterizer。** 300K、SH3、800×800，先在捕获流预热。同一个非空输入，1.12 在 scan 后读取精确 tile 引用数时被 CUDA 拒绝。1.20 直接包在 PyTorch graph 里还会遇到 Warp 原生排序的临时资源释放；按 Warp API 用 `ScopedCapture(external=True)` 注册外部捕获后，执行能明确定位到同一个 `count_source.item()`。单独切换 Torch 排序也停在此处。即使相机尺寸固定，引用数也随视角、位置、尺度变化，排序长度、后续分配和每个活跃前向图保存的 point list 都会用到它。[分箱调用](../gswarp/_internal/backends/warp/binning_ops.py) · [精确回读的累计时间线](pixel_adjoint_pipeline.md)
- **固定图像形状的损失。** 只捕获 clamp、L1、gswarp fused SSIM 及其反向。每个新相机的 RGB 和目标图均更新到固定缓冲区。自动方式保留正常的梯度链，可直接让损失反传到 Rasterizer 的全部六个叶张量。另测显式捕获整个图像导数，然后把该导数传给公开 Rasterizer 反向，以及不捕获的分段对照。后者可以区分分段本身与图回放的代价。[基准](../benchmarks/photometric_graph.py)

## 自动捕获在调用管线中的表现

### 小显存下的常规复测

先在 CPU 对训练好的点云取固定子集，保留原始粒子顺序，再传到 GPU。Lego 用 320×320 的四个视角；另在 Truck 的 320×178、SH3 稳态普通步上加入原始参数激活、上传目标和掩码、标量回读、全部六组 Adam 更新及清梯度。捕获边界始终只包含光度目标。表中是连续块的累计墙钟，原生对照为同输入的 Graphdeco CUDA rasterizer 和原生 fused-SSIM。

| 对象与计时范围 | 点数 | 每种实现的步数 | 原生 CUDA | gswarp 常规 | gswarp 捕获 | 耗时变化 | 进程 Torch 峰值保留内存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lego，光栅前反向和损失 | 16,384 | 144 | 244 ms | 531 ms | 432 ms | −18.6% | 156 MiB |
| Lego，光栅前反向和损失 | 65,536 | 144 | 372 ms | 682 ms | 605 ms | −11.3% | 258 MiB |
| Truck，含 Adam 的普通步 | 16,384 | 32 | 134 ms | 220 ms | 191 ms | −13.2% | 86 MiB |
| Truck，含 Adam 的普通步 | 65,536 | 32 | 180 ms | 284 ms | 255 ms | −10.1% | 158 MiB |

Lego 的两组 144 步实验中，同实现 A/A 分别为 +2.9% 和 +0.1%。另外两轮各 48 步的 16K 结果一次慢 5.6%、一次快 18.8%；65K 则分别快 2.4% 和 12.3%。Host 提交减少较稳定，但短窗口能放大运行状态的影响。Truck 两个完整普通步实验的 A/A 分别为 +1.1%、−3.4%。捕获初始化为 698、628 ms，以该次每步所省的 0.91、0.90 ms 计算，约需 **770、700 次**复用才收回初始化。Torch 内存数字不含 CUDA context 和 Warp 自有分配。

这种小点云、固定图像形状、顺序反向且反复使用的训练器值得显式捕获损失。只要传入的图像形状、dtype 和梯度要求一致，点云增密不改变损失的静态地址；捕获 Adam 则需要固定参数地址。小点云是用于机制验证的子集，其耗时不能代表完整点云的训练速度。

### 原尺寸点云

Lego 313,391、Truck 2,063,090 个高斯，每实现 8 块 × 2 遍 × 6 个视角。块首预热，块末同步，相邻块反转相机和实现顺序。Host 提交时间到最后一次调用返回为止，端到端墙钟包含块末流同步。A/A 用两个标签执行相同的常规实现。负数表示用时减少。

| Warp / 数据 | 损失及其导数的 Host 时间变化 | 完整光度步，常规 → 自动捕获，96 步累计 s | 完整步耗时变化 | 同实现 A/A | 初始化和预热 / Torch 活跃内存增量 |
|---|---:|---:|---:|---:|---:|
| 1.12 / Lego | −70.2% | 1.756 → 1.733 | −1.34% | +0.39% | 947 ms / 200 MiB |
| 1.12 / Truck | −66.4% | 3.928 → 3.972 | +1.11% | +2.18% | 1,104 ms / 165 MiB |
| 1.20 / Lego | −58.2% | 1.742 → 1.745 | +0.20% | +0.49% | 887 ms / 201 MiB |
| 1.20 / Truck | −58.8% | 4.045 → 4.134 | +2.19% | +0.83% | 991 ms / 165 MiB |

这些初始化费用包含新 workspace 和首次自动预热。显式合成一个图能进一步减少损失段的 Host 提交时间（四组 91%–94%），每组另计 72 个完整光度步；完整步相对常规路径从 −1.52% 到 +6.15%，A/A 从 −2.09% 到 +9.77%。回放保留了卷积、归约以及把动态输入复制到静态地址的成本，Rasterizer 仍占管线的大头。当前证据支持保留按需的调用方实验；默认路径继续使用常规 Autograd。

## 同时存活的两次前向

单个自动捕获对象按前向、反向成对调用时，换相机、换目标后损失和图像导数通过逐元素比较。六个叶梯度相对 L1 最大为 1.20×10⁻⁴，原子累加仍有顺序差异。同一捕获对象执行 A 前向、B 前向、A 反向时，A 的图像导数相对 L1 误差在 Lego 为 1.79，在 Truck 为 1.45。两次调用复用固定地址，第二次前向覆盖第一次反向所需的中间量。把一个按形状建的全局图透明塞入 `fused_ssim` 会破坏 gswarp 已支持的多活跃图契约。[SSIM 的训练计划所有权](../gswarp/_internal/backends/warp/ssim.py) · [PyTorch CUDA Graph 的地址与生命周期约束](https://docs.pytorch.org/docs/2.7/notes/cuda.html#cuda-graphs)

另做了固定随机输入的 A 前向、B 前向、B 反向、A 反向，给两次反向不同的上游权重。共用一个捕获对象时，两版本的 A 梯度相对 L1 都为 1.265，B 正确。给两次活跃调用各自分配一个独立捕获对象后，A、B 两个梯度与常规执行的最大逐元素差均为零。独立对象需要各自的静态地址和显存。适合使用捕获的调用方需要掌握并发图数、尺寸和生存期。

训练器若已保证单流、固定形状和每次前向紧跟一次反向，可以在调用边界显式选择自动捕获。基准中的 `objective` 接受 CHW 的 RGB 和 NCHW 的目标图；输入设备、dtype 及 `requires_grad` 应与样本一致。

```python
sample_rgb = rgb.detach().clone().requires_grad_()
sample_target = target.detach().clone()
graphed_loss = torch.cuda.make_graphed_callables(objective, (sample_rgb, sample_target))

for camera, target in training_views:
    rgb = render(camera)
    graphed_loss(rgb, target).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
```

## 固定拓扑的优化器

单独捕获训练器拥有的六组稠密 Adam 更新与清梯度。梯度缓冲地址固定，位置学习率放在可变的设备标量里，每步仍执行原有的衰减。用 12 组不同梯度和学习率核验参数、一阶矩、二阶矩与步数，捕获与同配置常规提交逐项一致，与普通 Adam 的最大绝对差为 9.54×10⁻⁷。这项数值检查覆盖两个代表性张量形状；完整耗时测试使用真实的六组训练参数。[优化器捕获与数值核验](../benchmarks/adam_graph.py)

Warp 1.20、Truck，同八个训练相机，每种实现四块，共 32 次连续普通步。保留训练日志的标量同步，整块末尾才等待最后一次 Adam 完成。表中单位为整块墙钟摊到每步的毫秒，A/A 是再次执行同一个普通实现。

| 阶段 | 普通 Adam | A/A | 固定梯度、设备学习率，常规提交 | 相同配置，图回放 | 捕获配置初始化 |
|---|---:|---:|---:|---:|---:|
| SH1，44.1 万点 | 77.52 | 79.86 | 74.30 | 73.38 | 156 ms |
| SH3，206.3 万点 | 253.32 | 263.57 | 279.26 | 265.71 | 183 ms |

44.1 万点时，捕获相对普通实现快 5.3%，相对相同缓冲策略的常规提交只快 1.2%；这个阶段每 100 步都有参数替换，替换后需要重建捕获。206.3 万点时，捕获比普通 Adam 慢 4.9%，晚期有捕获块开始时 CUDA 报告的可用显存为零。Adam 仍要读写整组参数、梯度和两个矩。两个规模均不足以支持 gswarp 在默认路径中接管优化器或启用自动图缓存。

## 复现

使用与[点云回放](checkpoint_replay.md)相同的仓库根、tests、Warp、Torch、Pillow、plyfile 环境。将捕获失败实验各自放在独立进程，以免失效的 CUDA capture 干扰后续测量。

```text
python benchmarks/photometric_graph.py --whole-raster --register-warp --output registered.json
python benchmarks/photometric_graph.py --whole-raster --register-warp --torch-sort --output torch-sort.json
python benchmarks/photometric_graph.py --automatic --checkpoint CHECKPOINT --data DATA --blocks 8 --repeats 2 --seed 319 --output automatic.json
python benchmarks/photometric_graph.py --checkpoint CHECKPOINT --data DATA --output manual.json
python benchmarks/photometric_graph.py --live-graphs --output interleaved.json
python benchmarks/photometric_graph.py --automatic --checkpoint LEGO --data LEGO_DATA --sample-points 16384 --max-width 320 --views 4 --blocks 12 --repeats 3 --seed 127 --cuda-package CUDA_PACKAGE --cuda-ssim CUDA_SSIM --output small.json
```

在[阶段采样](training_time_projection.md)的普通步命令中加 `--compare-adam-graph --phase-starts 1000 22000 --blocks 4` 可复测优化器；移除 `--engine` 让基准轮换四种实现。

小显存的完整普通步在同一普通步命令中使用 `--compare-loss-graph --point-limit 16384 --phase-starts 22000 --max-width 320 --views 4 --blocks 8 --seed 511 --consecutive --upload-opaque-mask --isolate-allocator`。改为 65536 即可复现第二种规模。
