# RTX 5090 上供 CUDA 训练使用的 Vulkan 纹理与混合

一张可学习的 RGBA 特征表在同一次更新里供多组坐标读取时，Vulkan 的纹理过滤能节省时间。对同一张 1024×1024 的表，四组各 1,048,576 个不同位置，手写四邻域前向耗时 0.507 ms，纹理前向耗时 0.425 ms，包含一次更新纹理和等待整张图完成。图形管线也能累加特征表梯度。在实测的均匀和热点分布下，Forge Vulkan 原生 FP32 原子加完成反向更快。[逐进程结果与设备能力](../benchmarks/results/forge-atlas-hardware-rtx5090.json)

## 四组读取何时有收益

两种图都读同样的源数组，每组拥有自己的坐标和输出，各自核对 CPU FP64。每次纹理图都先从数组刷新一次 RGBA32F 图像，再消费四组坐标。手写图直接读数组。每组坐标固定，可复用编译和绑定。下表单位为毫秒，取三个新进程中位数的中位数。每个进程有 31 轮，每轮打乱次序。GPU 数据来自另一轮 Forge 整图时间戳采样，插入计时标记会改变提交路径。墙钟时间包含主机提交与等待。

| 表大小 × 每组采样点数 | 手写 GPU | 纹理 GPU | 手写墙钟 | 纹理墙钟 |
| --- | ---: | ---: | ---: | ---: |
| 128² × 65,536 | 0.0307 | 0.0217 | 0.186 | 0.317 |
| 1024² × 1,048,576 | 0.3326 | 0.1319 | 0.507 | 0.425 |

大工作量下三个进程的手写墙钟为 0.498–0.516 ms，纹理为 0.409–0.433 ms，四份纹理输出中最大绝对误差为 `4.50e-7`。两个规模同时改变了特征表与采样点数，尚不能由此推导固定的切换阈值。这个用例适合具有共享外观特征平面或校正网格的模型。现有 gswarp 的球谐颜色也有独立的计算与梯度公式。

## 训练和反向

用 Lego 的首张训练图监督二维 RGBA 表，参数初值和上游梯度均可取正负。CUDA 上的 Torch 负责 MSE、Autograd 和 Adam。表内坐标固定，比较更新的是特征值。每个 Vulkan 训练步骤经同卡共享缓冲传入模型和像素梯度，独立的设备内快照保存 autograd 所需的输出和梯度。CUDA 对照采用预先生成的相同坐标和 `torch.nn.functional.grid_sample`。此实验衡量二维特征表训练；原有 3DGS 多视图整步结果另有记录。[3DGS 训练入口和数据](forge_multiview.md)

| 完整步骤，ms | 128² 均匀，65,536 点 | 128² 热点，65,536 点 |
| --- | ---: | ---: |
| Torch CUDA | 0.705 | 0.657 |
| Vulkan 手写插值、原子反向 + CUDA Adam | 1.369 | 1.399 |
| Vulkan 纹理插值、原子反向 + CUDA Adam | 1.404 | 1.456 |
| Vulkan 手写插值、混合反向 + CUDA Adam | 1.673 | 1.685 |
| Vulkan 纹理插值、混合反向 + CUDA Adam | 1.713 | 1.696 |

热点分布将采样位置集中到每条轴中心的 8% 范围，另放置四个边角样本。五种路径从同一初值各做 36 次 Adam 更新。均匀分布 MSE 从 0.53280 降至 0.14826，最大参数差为 `1.08e-6`。热点分布 MSE 从 0.91920 降至 0.30221，最大参数差为 `6.56e-7`。与 CPU FP64 对照，带符号梯度最大差分别为 `1.46e-6` 和 `7.31e-5`，重复测试交替翻转模型与上游梯度的符号。

点混合把每个样本展开为覆盖四个邻居的四个点，用颜色附件的 FP32 加法把带权梯度累加到对应格点，再解包回共享梯度数组。初版由图形阶段直接读取计算队列从 CUDA 取得的缓冲，曾得到全零梯度。测量版先在 Forge 计算队列上复制到图形所读的私有缓冲，建立可追踪的生产者依赖。这次复制、清除、绘制和解包都计入反向。65,536 个均匀点的整段 GPU 时间为 0.0305 ms（原子）和 0.1277 ms（混合），1,048,576 点分别为 0.2108 和 0.5164 ms。点散射和混合可用于直方图的成熟做法也适用于带权归约；成本取决于原子替代、资源布局和交接方式。[Scheuermann 与 Hensley 的 GPU 直方图](https://shaderwrangler.com/publications/histogram/) · [Vulkan 混合规范](https://docs.vulkan.org/spec/latest/chapters/framebuffer.html)

Nsight Systems 2026.1.2 对一次预热后的纹理加混合训练步骤记录了 4 次 CUDA 外部信号量等待、4 次发信、5 次设备内复制（共 3,670,016 字节）及 13 次 Vulkan 队列提交。这组记录用于核对整步交接。表中的 GPU 时间来自 Forge，采集范围没有纹理与混合单元的独立利用率计数。

## 采样精度

这张卡报告 `subTexelPrecisionBits=8`，RGBA32F 最优平铺支持线性采样、存储及颜色附件混合。把浮点表直接用一次双线性采样读取，即使坐标落在 1/32 texel 上，均匀分布的最大绝对误差仍有 0.01618。分两次沿行做硬件线性过滤，再以 FP32 组合两行，同一输入误差为 `4.07e-7` 以内。额外检查了 1/16 网格上的一次过滤，以及 97×63、1/256 网格、边界和非整数位置。非二次幂大小时，Torch 的归一化坐标会引入另外的舍入，测试同时核对像素坐标公式。任意连续坐标、坐标梯度与二阶导数还需要独立验证。[Khronos 采样定义](https://docs.vulkan.org/spec/latest/chapters/textures.html) · [nvdiffrast 的可微纹理接口](https://github.com/NVlabs/nvdiffrast/blob/main/nvdiffrast/torch/ops.py)

## 值得在现有 gswarp 算子上继续检验的能力

| 机制 | 对应算子或应用 | 做决定所需的实验 |
| --- | --- | --- |
| RT Core 的 BVH 包围盒遍历 | 精确三近邻 `distCUDA2`。由已有三个候选给出查询半径上界，遍历保守候选集并算真实距离，排除自身，保留重合的其他点。 | 本卡有 ray query 及 acceleration structure。Forge 当前 Python 接口提供三角形 BLAS；需要过程 AABB 几何和 shader 侧候选访问。按点数、密度和复用次数测构建、更新、查询、CUDA 交接总和，对齐现有 Morton 和 sweep 结果。 |
| 采样器逐分量 MIN/MAX | 在 GPU 已经持有的 tile 误差图或占用图上构造 2×2 归约金字塔，供视图调度或保守剪枝复用。 | 本卡 RGBA32F 格式含 FILTER_MINMAX。Forge 需要对采样器暴露 reduction mode，2×2 块中心应让四个权重都非零。先测奇数边界、稀疏图、金字塔构建和实际减少的后续工作。 |
| 深度比较配合 ID 附件 | 每像素最近有效贡献者，用于独立的可见性监督或拾取。CUDA 按选出的 ID 收集特征和梯度。 | 用同一有效覆盖条件，明确定义等深度 ID 次序。标准有序半透明 3DGS 仍需累积多个贡献者，最近 ID 只服务这一项辅助目标。 |

RTNN 已用专用遍历硬件实现邻域搜索，其速度需要在本机 Vulkan 路线重新测量。Khronos 定义了过程包围盒和带非零权重的逐分量 MIN/MAX。NVIDIA 的 3DGS 示例可以对照图形管线的数据流以及显示端的计时边界。[RTNN](https://arxiv.org/abs/2201.01366) · [Khronos AABB 几何](https://docs.vulkan.org/refpages/latest/refpages/source/VkAccelerationStructureGeometryAabbsDataKHR.html) · [Khronos 归约模式](https://docs.vulkan.org/refpages/latest/refpages/source/VkSamplerReductionMode.html) · [NVIDIA Vulkan 3DGS](https://github.com/nvpro-samples/vk_gaussian_splatting)

## 复现

使用 Python 3.14.3、Torch 2.11.0+cu130、Forge `d710abe01`、驱动 610.88。混合路径需要 Vulkan SDK 的 `glslangValidator`。本机 Vulkan 序号 1 和 CUDA 序号 0 的 UUID 相同，脚本启动时核对。省略 `--target` 时使用确定性的合成目标。

```powershell
$env:TI_VISIBLE_DEVICE = '1'
python benchmarks/forge_atlas_hardware.py --target D:/new_test_gswarp/data/lego/train/r_0.png --repeats 31 --output uniform.json
python benchmarks/forge_atlas_hardware.py --distribution hot --target D:/new_test_gswarp/data/lego/train/r_0.png --repeats 31 --output hot.json
python benchmarks/forge_atlas_hardware.py --route manual-atomic --width 1024 --height 1024 --samples 1048576 --reuse-views 4 --gpu-timestamps --repeats 31 --output reuse.json
nsys profile --trace=cuda,vulkan,nvtx --vulkan-gpu-workload=individual --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o blend python benchmarks/forge_atlas_hardware.py --route texture-blend --profile --repeats 7 --output profile.json
```

用 `--order-seed 174`、`23`、`4201` 各启动一次进程可复查时序波动。GPU 时间戳在墙钟测量之后采集。报告保留各次独立进程的中位数与正确性结果；单次运行的 `--output` 还包含逐轮墙钟样本。
