# 用多视角图像拟合一份 3DGS 模型

## 在 Forge CUDA 上按批训练 RGB

初始化 Forge CUDA 后，`gswarp.forge.RGBTraining` 接受同卡 Torch CUDA 张量。工作区负责多个相机的标准 RGB 光栅、分箱和反向。训练可调用 `l1_loss(cameras, targets, means, colors, opacity, scales, rotations)`，Torch 在设备图像上计算 L1 并写入像素梯度。自定义损失可调用同参数顺序的 `render(cameras, means, colors, opacity, scales, rotations)` 获取每视图独立的 CUDA 图像。Adam 由调用方执行。固定拓扑、FP32 和常量相机等输入约束与 Vulkan RGB 接口一致。

```python
import taichi_forge as ti
from gswarp.forge import RGBTraining

ti.init(arch=ti.cuda, enable_fallback=False)
with RGBTraining(pair_capacity=131072) as renderer:
    optimizer.zero_grad(set_to_none=True)
    loss = renderer.l1_loss(cameras, targets, means, colors, opacity, scales, rotations)
    loss.backward()
    optimizer.step()
```

CUDA 借用连续模型张量到本次反传结束，非连续布局按需整理。相机矩阵和背景保留快照。原生排序复用发射、填充、基数排序和区间写出的 Forge Graph。需要核实容量时，整批计数用固定页内存和 CUDA event 回读。溢出只重做受影响的视图。非默认 Torch 流在整个批次边界与 Forge 的默认 CUDA 流排序。

训练示例通过 `--backend forge-cuda --cuda-rgb-batch` 开启该路径。追加 `--rgb-adjoint-graph`（Python 接口 `RGBTraining(..., adjoint_graph=True)`）可重放整批 L1 反向。CUDA 会为每个在途批次预留 56 字节/点的模型缓冲，每次 `l1_loss` 将五个 FP32 模型张量复制进去。Forge 通过 DLPack 一次绑定这些固定地址，供后续步骤重用。`render()` 仍可直接借用连续 CUDA 模型。Vulkan 复用已有共享模型缓冲，同一开关也可写作 `--vulkan-adjoint-graph`。[单卡整步与一致性实测](single_device_performance.md#forge-cuda-多视图-rgb-训练)

训练示例加 `--time-phases` 后，`metrics.json` 的 `completed_update_phases` 分别给出首次完成更新、第 2–5 步均值和第 6 步起的稳态均值。三段均覆盖前向、L1、反向与 Adam，在分段边界等待设备完成。少于六步时稳态均值为 `null`。`train_wall_s` 覆盖整段训练，首次评估在训练计时之前完成。

## 在主机验证配对计数前提交设备工作

`VulkanRGBTraining` 在最后一个待查视角的扫描结束时，立即提交整批 64 位计数快照。排序和区间导出继续使用有容量保护的设备缓冲。数学上能证明容量充足的视角可以直接光栅化。其余视角复用同一视角槽位上次验证过的前向内核。新分配的槽位先取真实计数，内核发生切换后，连续两次选择一致才恢复提前光栅化。

整批视角都已排入光栅时，复用正常的 Vulkan → CUDA 分组移交，提前提交图像克隆或逐视角 L1 和像素梯度。结果暂存在本次前向私有的张量与缓冲中。主机拿到计数后选定真实的前、反向内核。容量不足的视角扩容后重新分桶，前向内核不匹配的视角重新光栅化，随后只替换受影响视角的结果。多视角的像素梯度始终按原始批大小归一化。检查成功后才向调用方返回图像或损失，优化器仍由调用方驱动。

**RTX 5090 实测。** Chair，800×800，65,536 个高斯，单视角，294,912 个配对槽位。两个版本各记录 48 步，每步前向均有 9 次物理队列提交。排序返回与主机读取计数之间的提交从 0 次变为 3 次。Nsight 的 32 个验证区间中，有 12 帧能关联到光栅提交的 GPU 时间戳。新版有 9 帧在验证返回前已经开始执行该提交，旧版为 0 帧。新版在验证前还发出了 160 次 CUDA 内核启动，其中 5 帧观察到 CUDA 内核执行与主机验证直接重叠。

| Chair 配置 | 两轮进程内交叉测量，完整更新步中位数，旧版 → 新版 |
| --- | --- |
| 800×800，1 视角，294,912 槽位 | 4.334 → 3.854 ms / 3.830 → 3.550 ms |
| 800×800，1 视角，400,000 槽位 | 6.855 → 7.125 ms / 3.438 → 3.299 ms |
| 192×192，4 视角，32,768 槽位 | 13.731 → 13.863 ms / 9.530 → 8.866 ms |

另用四个独立进程按旧、新、新、旧的顺序续训 1,000 步。294,912 槽位的训练循环均值为 5.561 → 5.533 s，完整进程为 15.944 → 14.767 s，四次留出 PSNR 为 29.72436–29.72484 dB。四视角的训练循环为 9.874 → 9.915 s，完整进程为 18.106 → 18.197 s，四次留出 PSNR 为 32.553–32.589 dB。测试时有并行 CPU 负载，单视角热步出现的收益在完整训练中明显缩小，额外容量和四视角均未呈现稳定加速。运行版本、提交统计、SSIM 和每次计时见[原始测量摘要](../benchmarks/results/forge-early-submit-rtx5090.json)。

### 是否在每次光栅后调用 `ti.runtime.submit_pending()`

RTX 5090 上，常规训练继续使用现有的 Vulkan → CUDA 分组移交。普通单视图步将目标图像预存在 CUDA，渲染后要马上用图像计算损失。原版 3DGS 默认使用单视图、三阶球谐、30,000 次优化更新，超过 1,600 像素宽的输入默认缩小到这个宽度。光栅对每个像素遍历所在 tile 的候选高斯，达到透射率阈值可以提早结束。[参考训练配置](https://github.com/graphdeco-inria/gaussian-splatting) · [参考光栅实现](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/cuda_rasterizer/forward.cu)

每个检查点取 12 个训练相机，用独立诊断 kernel 重放逐像素遍历，49,536,000 个像素的最后贡献者位置全部匹配。GPU 时间取隔离光栅前向的 Vulkan 时间戳。对照用的合成变换在 144、4,096、32,768 次循环时分别占用 0.013、0.279、2.208 ms。

| 场景和检查点 | 分辨率 | 高斯数 | 平均候选访问数/像素 | 访问至少 4,096 个候选的像素 | 光栅前向中位数 |
| --- | --- | ---: | ---: | ---: | ---: |
| Chair 30k | 800×800 | 460,534 | 259 | 0.193% | 2.684 ms |
| Lego 30k | 800×800 | 322,494 | 208 | 0.019% | 2.159 ms |
| Tanks and Temples Train 7k | 1600×890 | 747,182 | 257 | 0.009% | 2.335 ms |
| Tanks and Temples Train 30k | 1600×890 | 1,094,123 | 234 | 0.030% | 2.625 ms |

以下热步读取真实相机和监督图，使用完整点集、可微三阶球谐颜色、0.8 L1 + 0.2 D-SSIM、反向和 fused Adam。各进程从同一 PLY 启动，固定拓扑并新建优化器状态。每项按原有移交、显式提前、显式提前、原有移交启动四次，取每 12 步墙钟均值的进程中位数，再对同策略两次结果取均值。两种策略均保留 Forge 的冷 JIT 提交。

| 30k 检查点 | 预载监督图，原有 → 显式提前 | 每步在提交线程解码下一张图，原有 → 显式提前 |
| --- | ---: | ---: |
| Chair | 20.267 → 20.065 ms | 31.133 → 29.363 ms |
| Lego | 15.272 → 15.883 ms | 27.433 → 28.431 ms |
| Train | 44.185 → 44.348 ms | 58.302 → 56.842 ms |

Train 常规步在光栅录制返回后约 2.7 μs 就进入已有的分组移交。另用两个进程在同一条训练轨迹中交错策略，预载图像时，Chair、Lego、Train 的配对耗时缩短中位数依次为 −0.11%、+1.18%、+0.36%，在提交线程解码时为 +0.64%、−0.24%、−0.72%。将 Train 的配对容量从 8,388,608 减至 4,194,304，预载图像的差异为 +0.06%。四视图 Chair 在每个视角后都发出提示时，两轮同进程对照的整步中位数均变慢。

Nsight Systems 对 Train 的两种流式方案各捕获 48 步，各有 29 步匹配到光栅提交的设备时间戳。原有移交下，0/29 与下一张图的 CPU 解码重叠。显式提交下，29/29 出现重叠，中位数为 2.90 ms。这种加载器具备应用提前提交的条件，但整步收益随运行而波动。常规训练保留已有移交，仅在提交线程承担独立准备工作且整步对照稳定获益时启用额外提示。[逐相机计数、配对实验与训练损失差异](../benchmarks/results/forge-submit-policy-rtx5090.json)

## 单视图训练的 Forge Graph 与外部算子

不同排序在同一份配对键、完整分桶和续训中的对照见 [RTX 5090 瓦片排序实测](forge_tile_sort_comparison.md)。

Forge CUDA 和 Vulkan 的训练入口默认使用原生稳定基数排序，按 64 位的瓦片与深度组合键排列点 ID。工作区复用固定容量计划，尾部填充最大键，只导出有效区间。Vulkan 共享显存入口将配对发射、填充、原生排序及区间写出录入同一张 Graph，单视图和多视图都可使用。两端可用 `--forge-sort prefix` 显式选择前缀归并，Python 共享显存入口对应 `VulkanRGBTraining(capacity, sort_provider="prefix")`。

从 Chair 第 40,000 步恢复，在同一张 RTX 5090 上用 65,536 个点、800×800、每步单视图、294,912 个配对槽位续训 1,000 步。直接运行训练器，用默认参数与 `--forge-sort prefix` 正反序各测一次。两个数字依次为正序和反序的训练墙钟，完整进程包含两次 200 视图评估与保存。

| 训练后端 | 默认原生排序，s | 前缀归并，s | 完整进程均值，原生 / 归并，s |
| --- | ---: | ---: | ---: |
| Forge CUDA | 2.805 / 3.008 | 2.918 / 2.844 | 11.04 / 11.12 |
| Forge Vulkan + Torch CUDA | 3.714 / 3.851 | 3.595 / 3.734 | 12.94 / 13.09 |

这八次训练的留出 PSNR 为 29.64351–29.64380 dB。CUDA 两轮训练耗时的排名互换。Vulkan 原生路径两轮均多用约 0.12 s。

在 `forge-vulkan-cuda` 上，Torch CUDA 消费 RGB、计算 L1 并更新参数。Vulkan 端的两个 Graph 可以分别启用。

- `--vulkan-adjoint-graph` 将整个 RGB L1 批次的梯度清零、光栅反向、投影反向、协方差反向及跨视图参数梯度累加录入一个 Forge Graph。每个视图可以使用不同的分辨率和内参。任一视图的内参、缩放系数或配对缓冲改变时重新绑定。任意 Torch 图像损失仍通过 `render()` 反传。
- `--vulkan-sort-dxc PATH` 指定可输出 SPIR-V 的 DXC。对于需要检查容量的单视图，Graph 录入配对发射、两次 FidelityFX Parallel Sort 和 tile 区间写出。先按深度位排序，再按 tile 稳定排序，可保持原有 64 位键及相等键的顺序。固定容量的外部计划随工作区扩容重建。扫描生成的 64 位计数在排序前提交回读，到检查溢出时才消费。
- `--cuda-device-count` 用于 `forge-cuda`。默认 CUDA 流先把两个真实计数异步复制到固定页内存，继续提交带有效长度的排序和区间写出，再等待该次复制的事件。容量不足会重试。其他流沿用已有的流间排序。这个选项适合已掌握配对数上界的工作负载。

在 Python 中，FidelityFX 与反向 Graph 的组合入口为 `VulkanRGBTraining(pair_capacity, adjoint_graph=True, sort_compiler_path=dxc)`。CUDA 延后读取计数并使用原生排序时可用 `tile_sort_workspace(pair_capacity, provider="device_native")`。训练器默认并行解码、按输入清单顺序上传相机和图像，并在 CUDA 设备上使用 fused Adam，包括恢复旧优化器状态。

**RTX 5090 上的 Chair 续训。** 从第 40,000 步检查点恢复，固定 65,536 个高斯，800×800，每步一张训练图，训练前后各评估全部 200 张测试图。下表的两项时间分别来自正序和反序独立进程。基线已经使用并行解码、fused Adam 和 Vulkan 提前回读。容量均为 294,912 个配对槽位。

| 实验 | 基线热步 → 开启后，ms | 基线完整进程 → 开启后，s |
| --- | --- | --- |
| Vulkan 反向 Graph，1,000 步 | 3.188 → 3.014 / 3.204 → 3.062 | 12.51 → 12.10 / 12.46 → 12.12 |
| Vulkan 反向 Graph + FidelityFX，5,000 步 | 3.221 → 3.098 / 3.245 → 3.091 | 25.73 → 24.35 / 25.02 → 24.30 |
| Forge CUDA 设备端有效长度，1,000 步 | 2.335 → 2.195 / 2.298 → 2.133 | 10.54 → 10.21 / 10.84 → 10.31 |

单开 FidelityFX 的两轮 1,000 步完整进程分别多用 1.10 s 和 0.15 s。Vulkan 从 131,072 槽位开始扩容时，两个 Graph 同开的完整进程多用 1.79 s 和 2.23 s，尽管热步有所缩短。只开反向 Graph 的 5,000 步完整进程一轮慢 1.03 s，另一轮快 0.99 s。各选项均保留显式选择。

CUDA 工作区设为 131,072 槽位时，Chair 的视图需要重试。设备端计数路径两轮完整进程均比原路径多用约 1.48 s。这个工作负载适合在已有容量估计时尝试 294,912 槽位。

第 32 个更新的 Nsight Systems 记录中，Vulkan 两图同开将前向含 L1 的主机区间从 3.096 降到 2.665 ms，反向阶段从 0.839 降到 0.650 ms。该更新的描述符集分配从 14 次降到 7 次，缓冲创建从 12 次降到 7 次，队列提交从 11 次增至 13 次，两者均有一次 fence 等待。Forge CUDA 的两种路径都回读 16 字节。打开设备端有效长度后，捕获中两次流同步变成一次流同步和一次计数事件等待。

等深度、空画面、溢出重试和多视图回退均逐项对照了有效排序 ID 和 tile 区间。三个 Vulkan Graph 配置的 RGB 和 L1 都与对照完全相同，五组梯度最大相对 L2 差低于 8.8×10⁻⁵。全部 5,000 步实验在同一 200 张测试图上的 PSNR 为 29.69505–29.69527 dB。[逐组耗时、质量和 Nsight 数据](../benchmarks/results/forge-training-graphs-rtx5090.json)

两图同开的 PowerShell 复现参数如下，`$scene` 和 `$checkpoint` 分别指向 Chair 数据目录和对应第 40,000 步的训练检查点。

```powershell
python examples/fit_multiview.py $scene runs/chair-graph --backend forge-vulkan-cuda --width 800 --batch 1 --train-views 100 --test-views 200 --points 262144 --seed-cap 65536 --seed 64 --resume $checkpoint --steps 5000 --pair-capacity 294912 --vulkan-adjoint-graph --vulkan-sort-dxc (Get-Command dxc.exe).Source
```

## 多视图拟合

已有固定拓扑 RGB 检查点可以用 Vulkan 定向四边形或八边形生成留出图像，交给 Torch CUDA 计算指标。三个 800×800 检查点的图像误差、完整前向时间和显存见[硬件光栅评估](forge_graphics_evaluation.md)。

[`examples/fit_multiview.py`](../examples/fit_multiview.py) 读取 NeRF Synthetic 的 `transforms_train.json`、`transforms_test.json` 和 RGB(A) 图像。它按 Blender 相机约定生成视图与投影矩阵，将透明背景合成白色，保持图像宽高比。默认从单位立方体内的 8192 个高斯出发，用多台相机的 RGB L1 损失共同训练位置、颜色、尺度、旋转和不透明度。模型采用固定点数和与视角无关的颜色，适合检查设备切换、梯度累积和断点续训。成熟训练器中的球谐外观、自适应增密和 L1/SSIM 损失可分别加入对照。[Graphdeco 参考实现](https://github.com/graphdeco-inria/gaussian-splatting) · [gsplat 训练器](https://github.com/nerfstudio-project/gsplat/blob/main/examples/simple_trainer.py)

在装有本分支、Pillow、NumPy 和匹配的 Forge 运行时的 Python 3.14 环境中，从仓库根目录运行。每次使用一个新的输出目录。

省略 `--backend` 时，示例沿用 `GSWARP_DSL` 与 `GSWARP_ARCH`。两个变量均未设置时，默认选择 Warp，在 CUDA 可用时使用 CUDA，其余情况使用 CPU。可用 `--backend warp-cpu` 或 `forge-cpu` 对照 CPU 上的完整训练，GPU 路径在一张卡上运行。

```powershell
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-default
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-cpu --backend forge-cpu
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-vk --backend forge-vulkan
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-shared --backend forge-vulkan-cuda
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-next --backend forge-vulkan --resume runs/lego-vk/model.pt --steps 64
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-cu --backend forge-cuda
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-wp --backend warp-cuda
```

默认每次更新只计算一次参数激活，四台相机共用模型，四张图的平均 L1 做一次 backward 和一次 Adam 更新。训练视图按确定顺序轮换。留出视图只参加训练前后的评估。输出包含可续训的模型和 Adam 状态 `model.pt`、第一张留出视图的重建 `heldout.png`，以及逐步耗时、训练损失和留出 PSNR `metrics.json`。恢复时会校验训练相机清单和采样后的目标像素，并从保存的更新次数继续选相机。模型和优化器状态支持按当前 Torch 设备加载。

## Vulkan 光栅与 Torch CUDA 训练

训练图像提供透明度通道时，可以在拟合前用轮廓选择初始高斯。两种选点预算、同卡 CUDA 对照和原始分辨率评估见[轮廓初始化实验](forge_silhouette_training.md)。

`forge-vulkan-cuda` 使用 Forge 的可导出显存和外部信号量。已有 Vulkan Program 需要支持成组交接、可共享内存，并与 CUDA 设备具有相同的 UUID。Windows 本机选择 Vulkan 设备的环境变量为 `TI_VISIBLE_DEVICE=1`。运行结果在 `metrics.json` 中记录实际设备身份。[NVIDIA 外部内存与信号量接口](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html)

```python
from gswarp.forge import VulkanRGBTraining

with VulkanRGBTraining(pair_capacity=131072) as renderer:
    optimizer.zero_grad(set_to_none=True)
    loss = renderer.l1_loss(cameras, targets, means, rgb, opacity, scales, rotations)
    loss.backward()
    optimizer.step()
```

这里的 `means`、颜色、不透明度、正尺度和归一化的 wxyz 四元数都是 FP32 CUDA 张量。相机矩阵、背景和目标图像位于同一 CUDA 设备。在这条固定点数的标准 RGB 路径中，投影、分桶、稳定排序、光栅及其伴随使用 gswarp 的 Forge DSL kernel。专用 L1 在当前 Torch CUDA 流上读取 Vulkan 写出的 RGB，将像素梯度写回同一分配，并向调用者返回 CUDA 损失标量。普通 Torch 模型到共享分配有设备内拷贝，反向返回 Torch 自有的五组参数梯度。多张图共享一次参数交付和一次梯度交付。

自定义损失可用 `renderer.render(cameras, means, rgb, opacity, scales, rotations)` 取得独立 CUDA 图像并使用普通 Torch 自动微分。每张图有一次设备内快照。两种入口都支持多个活图、保留图和非默认 eager CUDA 流。每个活图独占其前向状态，工作区缓存一个空闲批次，已退出工作区的活图可以继续反传。重置 Forge Program 会使仍在设备上的计算图失效，可从持久化模型与 Adam 状态继续训练。该接口支持一阶模型梯度。

每视图的容量以高斯–tile 配对数计。四视图默认一次回读四个 64 位计数，溢出的视图按实需扩容后重新生成配对。当容量覆盖 `点数 × 当前视图 tile 数` 时，该视图可以跳过计数回读。容量同时决定排序 scratch 和每个活视图的 ID 列表大小。

可用下面的命令采集一个预热后的更新。采集区间覆盖反向、Adam 和完成等待。

```powershell
nsys profile --trace=cuda,vulkan,nvtx --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop -o training-step python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/profile --backend forge-vulkan-cuda --steps 14 --profile-step 12
```

### 四视图端到端实测

同一张 RTX 5090、Python 3.14.3、Torch 2.11.0+cu130 和 Forge `d710abe01`，使用 Lego 的 16 个训练视图及 4 个留出视图。各后端从相同的 8192 个点开始，分辨率 192×192，每次更新做四视图 L1 和一次 Adam。耗时覆盖激活、投影、分桶、光栅、损失、全部反向、Adam 和设备完成等待。每个进程运行 64 步，舍去前五步，表中给出各进程中位数的中位数。

| 光栅与 Torch 端点 | ms/四视图更新 | 各进程中位数范围 | 进程数 |
| --- | ---: | ---: | ---: |
| Forge Vulkan，Torch CPU | 23.40 | 23.33–23.63 | 4 |
| Forge Vulkan，Torch CUDA 共享显存 | **6.66** | 6.63–6.75 | 4 |
| Forge CUDA，Torch CUDA | 7.33 | 7.07–7.41 | 4 |
| Warp CUDA，Torch CUDA | 6.17 | 6.08–6.27 | 2 |

共享路径在这项训练任务中把 Vulkan 整步用时减少了 71.5%。它将四个视图的模型交付、L1 像素梯度和参数梯度分别合批。普通 CUDA 入口逐视图调用光栅 API。这些差异都计入表中的整步。各路线的平均留出 PSNR 从 10.73 升至 19.58 dB。首步五组参数梯度的最大绝对差，相对 Vulkan CPU 端点为 `2.19e-10`，相对 Forge CUDA 为 `1.79e-7`，相对 Warp CUDA 为 `1.56e-7`（均向上取整）。共享路径续训到第八步与连续八步的参数最大绝对差为 `2.74e-6`。[原始耗时、逐参数误差与设备身份](../benchmarks/results/forge-vulkan-torch-training-rtx5090.json)

Nsight Systems 2026.1.2 对第 12 步的采样记录了 3 次外部信号量等待和 3 次发信，CUDA memcpy 全部为设备内拷贝，共 17 次、459312 字节，恰好对应五个模型输入及四组相机矩阵和背景。Vulkan 侧默认容量 131072 时仍合批回读 32 字节配对计数。将容量提高至理论上界 1179648 后可省去该回读。额外两轮交错复测分别为默认容量 6.60、6.90 ms，上界容量 6.54、6.52 ms。后者每个活视图的 i32 点列表额外占 4 MiB，排序临时空间也随容量增加。

## 早期分视图反传的 RTX 5090 基线

在同一块 RTX 5090 上使用 Python 3.14.3、Torch 2.11.0+cu130 和 Forge `d710abe01`。Lego 采用 192×192 分辨率、16 个训练视图、4 个留出视图和 64 次更新。每次计时从梯度清零开始，覆盖四次前向、L1、四次反向、Adam 和设备完成等待。图像加载和留出集评估在计时区间外。剔除每个进程的前五次更新，再取各进程中位数的中位数。Vulkan 使用 CPU Torch 端点，CUDA 使用 GPU Torch 端点。

| 后端 | 独立进程数 | ms/四视图更新 | 各进程中位数范围 |
| --- | ---: | ---: | ---: |
| Forge Vulkan，原路径 `35f613f` | 4 | 30.69 | 29.63–31.14 |
| Forge Vulkan，投影驻留 `e257b03` | 4 | 26.47 | 25.95–26.72 |
| Forge CUDA | 2 | 8.46 | 8.31–8.62 |
| Warp CUDA | 1 | 9.53 | 9.53 |

在显式 `device_prefix` 工作区内，投影、配对生成和光栅复用同一份投影数据。公开的半径、投影中心和两个二次型与图像、计数合批交给 Torch。每个活图可私有持有逐点深度和由尺度生成的协方差。8192 个点的这两项共 224 KiB，正常训练可省去每视图一次前向主机观察及这部分回读。自定义 stage 提前读取字段时会取得真实可修改的 Torch 张量。预计算协方差继续由调用方持有。容量不足时沿用既有的精确大小重试。

四视图整步的 Vulkan 用时减少 13.7%，仍为 Forge CUDA 的 3.13 倍。三个后端从约 10.73 dB 达到约 19.58 dB。首步 Vulkan 对两种 CUDA 后端的五组参数梯度最大绝对差均小于 `1.8e-7`。在 Vulkan 上，保存首步并续训到第八步，与连续八步的参数最大绝对差为 `3.3e-6`。逐步样本、设备 UUID、逐参数误差见[测量记录](../benchmarks/results/forge-multiview-lego-rtx5090.json)。
