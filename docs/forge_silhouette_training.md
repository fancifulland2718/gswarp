# 用训练轮廓选择 3DGS 初始点

`gswarp.forge.silhouette_seed_mask` 接收世界坐标候选点、每台训练相机的行向量 world-to-clip 矩阵和原始 HW uint8 alpha 图，按输入顺序返回布尔掩码。相机采用正向深度和 Vulkan 的 0..w 裁剪区间。示例用所得索引同时选择位置、初始颜色、尺度、旋转和不透明度，再创建 Adam。训练中的梯度和各点的更新均来自实际多视图渲染。

每个候选点代表半宽为 `half_extent` 的世界坐标立方体。用 FP64 区间计算投影矩形，向外取整后选择足够覆盖它的 mip 单元。每个矩形至多查询四个单元。框完全落在视锥内，且某个训练视图的覆盖单元全部透明时，才删除该点。跨越视锥边界的框在该视图中保留为未知；任何非零 alpha 都算占用。较粗的单元可以多保留点。这个保证针对初始化时的有限立方体，高斯的尾部以及优化后移动的高斯另计。

Vulkan 用 `VulkanSpdPlan(reduction="max", boundary="clamp")` 处理 alpha，根据实际矩形读取对应 LOD。相同尺寸的训练视图复用纹理和 plan，保留位在设备上跨视图求交，最终一次取回选点结果。支持着色器 FP64 时，所有候选位置驻留在设备上，投影与占用查询合在一个 DSL kernel 中，训练掩码分批上传。其他设备沿用主机 FP64 投影。Torch 对照在原图建立整型积分图，计算相同覆盖区域内的非零像素数。

`fit_multiview.py` 对指定了 `--seed-cap` 且候选更多的新模型默认采用 `--seed-selection auto`。每张训练图都要有显式、非空的前景 alpha，至少一张含全透明背景，才启用轮廓筛选。如果保留点数不足预算，自动模式采用原候选顺序的均匀组，并在 `metrics.json` 记录筛选所得点数和原因。显式 `silhouette` 可得到较小的模型，`all` 可复现均匀对照。恢复旧检查点时自动模式沿用保存的选择。在 Vulkan 路线上同时提供 `--spd-source` 和 `--glslang` 会选用 SPD，其他默认配置使用 Torch 积分图。

## RTX 5090 训练对照

固定点数的 30,000 步实验、直接在原图上训练的 Chair 对照，以及新版选择器和训练整步的配对计时见[长训练结果](forge_silhouette_long.md)。以下展示 512 步时的质量和点数取舍。

在 [NeRF Synthetic](https://www.matthewtancik.com/nerf) 的 Chair 和 Lego 上，各用全部 100 张训练图，留出集为官方 test 的 200 张。轮廓使用训练集原始 800×800 alpha。模型在白背景 192×192 RGB 上训练，每步四个视角的平均 L1、一次反传和一次 Adam 更新。使用定点数、与视角无关的 RGB，关闭自适应增密。测试图只用于评估。PSNR、SSIM 均先按单张图计算，再等权平均。SSIM 使用数据范围 1 和 11×11 有效高斯窗。原图重渲染统一使用 Warp CUDA，比较保存的模型。

### 相同的 8,192 点模型预算

两条路线从同一批 32,768 个候选及同一批初始属性出发。均匀组取前 8,192 个，轮廓组选通过筛选的前 8,192 个。原始候选顺序是随机的。下表使用种子 64，均由 Forge Vulkan 光栅、Torch CUDA Adam 训练 512 步。

| 对象和初始化 | 192 PSNR (dB) | 192 SSIM | 800 PSNR (dB) | 800 SSIM | ms/更新 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chair 均匀 | 28.37 | 0.9349 | 25.21 | 0.8791 | 7.10 |
| Chair 轮廓 | 29.58 | 0.9504 | 25.66 | 0.8852 | 7.74 |
| Lego 均匀 | 25.42 | 0.8771 | 22.78 | 0.8212 | 7.17 |
| Lego 轮廓 | 26.15 | 0.8942 | 22.97 | 0.8283 | 7.68 |

重复种子 91 并反转运行顺序后，800 分辨率的 PSNR 增益为 Chair +0.39 dB、Lego +0.28 dB。两个种子下，每个对象的 200 张原图均提高了整图 PSNR。原图前景 PSNR 同向改善。以真实 alpha 轮廓两侧各两像素计，Chair 的边缘 PSNR 变化为 −0.065 和 −0.027 dB，Lego 为 +0.002 和 +0.102 dB。

种子 64 的额外 320 步轮廓检查点，Chair 在 192 分辨率达到 28.38 dB，Lego 达到 25.33 dB。均匀组 512 步分别是 28.37 和 25.42 dB。自读取训练及测试数据至模型和预览写出，320 步轮廓组分别耗时 8.14、8.62 秒，512 步均匀组为 8.85、9.35 秒。该口径含初始和最终评估，起点在后端初始化之后；单次检查点无法定位首次达到目标质量的步数。

### 使用较少的点

从 8,192 个相同候选出发，不补点。种子 64 的 Vulkan MAX 与 Torch CUDA 积分图选出完全相同的有序索引。下表为 512 步后的 192 分辨率平均留出 PSNR。

| 对象 | 保留点数 | 均匀 8,192 点 | 随机保留相同点数 | Vulkan 轮廓 | Forge CUDA 轮廓 | Warp CUDA 轮廓 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chair | 4,031 | 28.40 | 27.06 | 28.28 | 28.28 | 28.29 |
| Lego | 4,598 | 25.41 | 24.53 | 25.35 | 25.36 | 25.36 |

上述 512 步实验使用主机投影的旧版选择器。对 32,768 个候选，种子 64 下 Vulkan 与 Torch CUDA 初始化耗时分别为 Chair 800/528 ms、Lego 777/516 ms。计时包括 CPU 投影、上传掩码和最终选点，首轮 Vulkan 时间还包括 plan 和 JIT 准备。两种方法得到相同索引。选择只在创建模型时运行一次。

相同已训练检查点上另取四台训练相机，对比五组参数的一阶梯度。相对 Warp CUDA，Forge Vulkan 的最大分组相对 L2 误差为 Chair 0.053%、Lego 0.028%，Forge CUDA 为 0.473% 和 0.032%。Chair 上 Forge Vulkan 有 3 个 RGB 通道值绝对差超过 `1e-4`，共 442,368 个值，最大差 0.00323。使用统一像素上游梯度的复核、逐参数误差、种子索引摘要、更新时间及留出指标见[完整数值](../benchmarks/results/forge-silhouette-training-rtx5090.json)。

## 复现

本次使用 Python 3.14.3、Torch 2.11.0+cu130、Warp 1.12.1、Forge `252fc5e37`、RTX 5090 和驱动 610.88。Vulkan SPD 的生产端需要 [standalone FidelityFX SPD v2.0](https://github.com/GPUOpen-Effects/FidelityFX-SPD/tree/v2.0) 和 `glslangValidator`。本机 Vulkan 设备 1 和 CUDA 设备 0 的 UUID 相同。

```powershell
$env:TI_VISIBLE_DEVICE = '1'
$scene = 'D:/new_test_gswarp/data/chair'
$common = @('--backend','forge-vulkan-cuda','--train-views','100','--test-views','200','--width','192','--steps','512','--points','32768','--seed-cap','8192')
python examples/fit_multiview.py $scene runs/chair-all @common --seed-selection all
python examples/fit_multiview.py $scene runs/chair-spd @common --seed-selection silhouette --mask-provider vulkan-spd --spd-source C:/sdk/FidelityFX-SPD/ffx-spd --glslang (Get-Command glslangValidator).Source
python examples/fit_multiview.py $scene runs/chair-integral @common --seed-selection silhouette --mask-provider torch-integral
python examples/evaluate_multiview.py $scene runs/chair-native runs/chair-all runs/chair-spd runs/chair-integral
```

用 `--points 8192` 并省略 `--seed-cap` 可以复测少点组；`--seed-selection matched-random` 从原始候选中随机抽取同样数目的点。续训时传入 `--resume model.pt` 和相同训练配置。模型与 Adam 从检查点恢复，训练 alpha 摘要参与输入校验，选点阶段只在首次初始化运行。
