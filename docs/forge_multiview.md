# 用多视角图像拟合一份 3DGS 模型

[`examples/fit_multiview.py`](../examples/fit_multiview.py) 读取 NeRF Synthetic 的 `transforms_train.json`、`transforms_test.json` 和 RGB(A) 图像。它按 Blender 相机约定生成视图与投影矩阵，将透明背景合成白色，保持图像宽高比。默认从单位立方体内的 8192 个高斯出发，用多台相机的 RGB L1 损失共同训练位置、颜色、尺度、旋转和不透明度。模型采用固定点数和与视角无关的颜色，适合检查设备切换、梯度累积和断点续训。成熟训练器中的球谐外观、自适应增密和 L1/SSIM 损失可分别加入对照。[Graphdeco 参考实现](https://github.com/graphdeco-inria/gaussian-splatting) · [gsplat 训练器](https://github.com/nerfstudio-project/gsplat/blob/main/examples/simple_trainer.py)

在装有本分支、Pillow、NumPy 和匹配的 Forge 运行时的 Python 3.14 环境中，从仓库根目录运行。每次使用一个新的输出目录。

```powershell
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-vk --backend forge-vulkan
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-next --backend forge-vulkan --resume runs/lego-vk/model.pt --steps 64
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-cu --backend forge-cuda
python examples/fit_multiview.py D:/new_test_gswarp/data/lego runs/lego-wp --backend warp-cuda
```

默认每次更新先渲染四台相机，再逆序反传，最后由 Adam 更新一次共享参数。训练视图按确定顺序轮换。留出视图只参加训练前后的评估。输出包含可续训的模型和 Adam 状态 `model.pt`、第一张留出视图的重建 `heldout.png`，以及逐步耗时、训练损失和留出 PSNR `metrics.json`。恢复时会校验训练相机清单和采样后的目标像素，并从保存的更新次数继续选相机。模型和优化器状态支持按当前 Torch 设备加载。

## RTX 5090 实测

在同一块 RTX 5090 上使用 Python 3.14.3、Torch 2.11.0+cu130 和 Forge `d710abe01`。Lego 采用 192×192 分辨率、16 个训练视图、4 个留出视图和 64 次更新。每次计时从梯度清零开始，覆盖四次前向、L1、四次反向、Adam 和设备完成等待。图像加载和留出集评估在计时区间外。剔除每个进程的前五次更新，再取各进程中位数的中位数。Vulkan 使用 CPU Torch 端点，CUDA 使用 GPU Torch 端点。

| 后端 | 独立进程数 | ms/四视图更新 | 各进程中位数范围 |
| --- | ---: | ---: | ---: |
| Forge Vulkan，原路径 `35f613f` | 4 | 30.69 | 29.63–31.14 |
| Forge Vulkan，投影驻留 `e257b03` | 4 | 26.47 | 25.95–26.72 |
| Forge CUDA | 2 | 8.46 | 8.31–8.62 |
| Warp CUDA | 1 | 9.53 | 9.53 |

在显式 `device_prefix` 工作区内，投影、配对生成和光栅复用同一份投影数据。公开的半径、投影中心和两个二次型与图像、计数合批交给 Torch。每个活图可私有持有逐点深度和由尺度生成的协方差。8192 个点的这两项共 224 KiB，正常训练可省去每视图一次前向主机观察及这部分回读。自定义 stage 提前读取字段时会取得真实可修改的 Torch 张量。预计算协方差继续由调用方持有。容量不足时沿用既有的精确大小重试。

四视图整步的 Vulkan 用时减少 13.7%，仍为 Forge CUDA 的 3.13 倍。三个后端从约 10.73 dB 达到约 19.58 dB。首步 Vulkan 对两种 CUDA 后端的五组参数梯度最大绝对差均小于 `1.8e-7`。在 Vulkan 上，保存首步并续训到第八步，与连续八步的参数最大绝对差为 `3.3e-6`。逐步样本、设备 UUID、逐参数误差见[测量记录](../benchmarks/results/forge-multiview-lego-rtx5090.json)。
