# RTX 5090 上用 Vulkan 图形管线评估 3DGS 检查点

固定拓扑、视角无关 RGB 的检查点可以直接用定向四边形或八边形渲染。Torch CUDA 收到独立的 FP32 图像，原有留出评估继续计算整图、前景与轮廓边缘指标并保存预览。RTX 5090 的三个检查点上，四边形的完整前向比现有 Vulkan 有桶入口快 1.15–1.31 倍。反向训练仍由有桶入口提供。[逐模型结果及输入摘要](../benchmarks/results/forge-graphics-evaluation-rtx5090.json)

## 运行

在 Python 3.14 环境中安装本分支，使用具有 Vulkan 图形管线、间接绘制、GPU 排序和 Torch CUDA 外部内存支持的 Forge。本次使用本地 Forge `252fc5e37`。Vulkan 与 Torch 的设备 UUID 必须匹配。评估目录应为新目录，检查点路径指向已有训练输出。

```powershell
python examples/evaluate_multiview.py data/chair runs/chair-quad runs/chair-trained --renderer vulkan-quad
python examples/evaluate_multiview.py data/chair runs/chair-octagon runs/chair-trained --renderer vulkan-octagon --ssim vulkan-texture
python benchmarks/forge_graphics_splats.py data/chair runs/chair-trained/model.pt paired.json --mode paired --seed 64
```

同一个评估命令可选 `warp-cuda`、`forge-cuda`、`vulkan-tiled`、`vulkan-quad`、`vulkan-octagon`。默认使用 Warp CUDA 和 Torch SSIM。Forge CUDA 渲染配合 Torch SSIM，因为同一进程使用一个 Forge 运行时架构。Python 入口为 `gswarp.forge.VulkanGraphicsRGB(sides=4)` 和 `VulkanTextureSSIM(height, width, device)`，两者均使用上下文管理器。输入继续采用训练器的激活后 FP32 CUDA 张量，参数带梯度时请在 `torch.no_grad()` 中评估。

## 从检查点到 CUDA 图像

投影复用 Forge DSL 的协方差、裁剪和 tile 边界。GPU 将有效高斯按正相机深度稳定排序，等深时保留输入顺序。不可见项排在末尾，GPU 生成间接绘制的实例数。顶点着色器按屏幕空间协方差定向外切多边形，每个四边形用两个三角形，八边形用六个。片元着色器使用原始二次型、tile 边界、`1/255` alpha 阈值和 `0.99` 上限。

RGBA32F 附件将剩余透射率保存在 A 通道，初值为 1。每个有效片元累加 `T * alpha * RGB`，并将 T 乘以 `1 - alpha`。最后一次 DSL 计算加上透过背景的颜色，经同卡共享内存和信号量交给 Torch，并在调用方 CUDA 流上生成独立快照。模型、相机和图像交接都计入前向时间。着色器源码与 SPIR-V 随 wheel 分发，修改后用 `glslangValidator -V splat.vert -o splat.vert.spv` 和对应片元命令重建，再用 `spirv-val` 检查。[NVIDIA 的 Vulkan 3DGS 查看器](https://github.com/nvpro-samples/vk_gaussian_splatting) · [Khronos 混合公式](https://docs.vulkan.org/spec/latest/chapters/framebuffer.html)

## 完整前向耗时

三个检查点各选择官方 test 集里均匀分布的 16 张 800×800 图。每个进程先预热全部相机，再对每张相机交错测三种 Vulkan 路径，各重复 5 次，等待 CUDA 和 Vulkan 完成。表内毫秒数取三个新进程中位数的中位数。配对倍率先在每个进程中用有桶耗时除以四边形耗时，再取中位数。两个 CUDA 对照使用相同相机和固定模型，以独立进程计时，未计入文件加载、指标或 PNG 写盘。Forge Vulkan 有桶调用现有的 `VulkanRGBTraining.render` 前向入口。

| 检查点 | Warp CUDA，ms | Forge CUDA，ms | Vulkan 有桶，ms | Vulkan 四边形，ms | Vulkan 八边形，ms | 四边形配对倍率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chair，8,192 点，30k 步 | 1.34 | 1.45 | 2.12 | 1.62 | 1.69 | 1.31× |
| Chair，65,536 点，40k 步 | 0.91 | 2.62 | 2.58 | 2.24 | 2.33 | 1.15× |
| Lego，8,192 点，30k 步 | 0.76 | 1.37 | 1.77 | 1.48 | 1.51 | 1.21× |

显存按 Windows 进程 Dedicated Usage 采样。每条路径启动独立进程，从载入 16 张图和模型后，到 16 次渲染完成时取差值。Chair 8,192 点时，有桶增加 66.9 MiB，四边形和八边形各增加 76.6 MiB。65,536 点时为 149.3 MiB 和 87.7 MiB。该数值包含分配器缓存，记录的是预热后驻留增量。瞬时峰值需要另一种测量。

## 留出集质量

每份检查点的五种渲染器都消费官方全部 200 张 test 图，使用相同的白背景、相机和 SHA-256 匹配的目标图，统一以 Torch 比较各渲染输出。两个 Chair 模型以原图训练。Lego 以 192×192 训练，此处在 800×800 渲染。

| 检查点 | Warp CUDA PSNR | Forge CUDA PSNR | Vulkan 有桶 PSNR | 四边形 PSNR | 四边形边缘 PSNR | 四边形 SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chair，8,192 点 | 27.52198 | 27.52198 | 27.52198 | 27.52188 | 20.28940 | 0.909555 |
| Chair，65,536 点 | 29.63057 | 29.63057 | 29.63057 | 29.63050 | 23.03248 | 0.939604 |
| Lego，8,192 点 | 22.18906 | 22.18906 | 22.18906 | 22.18883 | 13.27696 | 0.834767 |

有桶版本在下一次贡献会让透射率低于 `1e-4` 时提前结束，固定功能混合会累加阈值内的全部贡献。200 张图中，四边形与有桶的单视图整图 PSNR 差最大为 0.00109 dB，边缘 PSNR 差最大为 0.00103 dB。直接比较每个检查点的 16 张 FP32 图像，最大单通道误差为 0.00999（颜色范围 0–1），单图 RMSE 最大为 0.000160。硬件回归覆盖了等深度顺序、特意跨过早停阈值的遮挡、全裁剪、空输入、非默认 CUDA 流和图像快照的独立性。

## 用纹理采样器计算 SSIM

可选的 `--ssim vulkan-texture` 将两张输入图的四组矩打包进 RGBA32F。沿每个方向将 11 个高斯权重组合为五对线性采样和一个单点，保留原来的有效窗口、数据范围和稳定项。在最后一次 CUDA 访问中求平均，每视图返回一个标量。任一维小于 11 时，评估器沿用原有 Torch 自适应窗口。

同一四边形输出上，三份检查点共 600 张图逐张对照，SSIM 标量的最大绝对差为 0.0000361。16 张 Chair 图的独立计时包括打包、纹理中间结果、交接和读取标量。8,192 点模型的 Torch / 纹理耗时中位数为 0.97 / 1.01 ms，65,536 点模型为 0.83 / 0.64 ms。两组评估图像均为 800×800，SSIM 的工作量由像素数决定，此差异不足以制定按模型点数切换的规则。计时可用同一个 benchmark 的 `--mode ssim` 复现，CUDA 对照分别用 `--mode warp-cuda` 和 `--mode forge-cuda`。

这些时间覆盖 RGB 前向或单独的 SSIM 求值。训练反向、Adam、持续显示和整套评估吞吐有各自的时间边界。[多视角训练及反向对照](forge_multiview.md)
