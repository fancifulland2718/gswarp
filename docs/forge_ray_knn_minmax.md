# 在 RTX 5090 上复用 Vulkan 遍历与采样硬件

gswarp 的公开 `distCUDA2` 已有可选的 Vulkan RT 实现。Forge 提供设备 AABB 和采样器 MIN/MAX 两个独立能力。这里测量的是三近邻初始化、误差金字塔和稀疏查询的算子成本。数据来自一张 RTX 5090，Vulkan 设备 1 与 Torch CUDA 设备 0 的 UUID 相同。环境为 Windows、Python 3.14.3、Torch 2.11.0+cu130、Warp 1.12.1、驱动 610.88。[逐进程结果](../benchmarks/results/forge-ray-knn-minmax-rtx5090.json)

## 公开三近邻入口

两列点云都取 32,768 个 FP32 XYZ。均匀点从单位立方体生成。Truck 从同一份 COLMAP 重建的 136,029 个顶点中固定抽取 32,768 个。每个结果取三个独立进程中位数的中位数，单位为毫秒。每个进程预热 4 轮，再测 15 轮，入口与出口同步。RT 工作区每次上传新点、重建 BLAS 与 TLAS、查询并返回独立结果张量。CPU 行含 CPU 与 GPU 的往返。

| 实现 | Torch 输入及输出 | 均匀点 ms | Truck ms |
| --- | --- | ---: | ---: |
| Forge Vulkan RT，复用工作区 | CUDA | 1.906 | 3.564 |
| Forge CUDA sweep | CUDA | 0.747 | 3.751 |
| Forge CUDA Morton | CUDA | 1.405 | 1.833 |
| Warp CUDA Morton | CUDA | 3.391 | 5.114 |
| 独立 simple_knn CUDA 扩展 | CUDA | 4.922 | 5.987 |
| Forge Vulkan RT，复用工作区 | CPU | 2.241 | 3.979 |
| Forge Vulkan sweep | CPU | 4.365 | 7.728 |
| Forge Vulkan Morton | CPU | 7.769 | 8.487 |

**工作区的生命周期决定是否值得用 RT。** 均匀点的 CUDA 张量调用在预热后每次新建并销毁资源为 60.52 ms。首次调用为 1.31 s（独立进程已导入 Torch 并初始化 CUDA）。有连续点云更新时可复用固定大小的存储及已准备好的管线。一次性初始化或全程 CUDA 的训练可以直接使用表中的 CUDA 路径。

```powershell
$env:GSWARP_DSL = 'forge'
$env:GSWARP_FORGE_ARCH = 'vulkan'
$env:GSWARP_FORGE_KNN = 'ray'
```

```python
from gswarp import distCUDA2
from gswarp.forge import ray_knn_workspace

with ray_knn_workspace():
    for points in clouds:
        mean_squared_distance = distCUDA2(points)
```

普通调用也可用。只复用当前点数、设备及运行时对应的资源，大小改变时替换它们，退出作用域释放。输入可以是非连续 Torch FP32 张量。需要同卡 Torch CUDA 与 Vulkan 外部资源互操作、可编程光追管线、ray query 和过程 AABB。gswarp 默认 KNN 策略仍为 `sweep`。

## 候选、完整性及分布

每个点对应一个略大于搜索半径的 AABB。从查询点发出短射线，枚举候选图元 ID，按真实欧氏距离保留三个不同索引，排除自身。任一半径严格以内的点，它的盒子都包含射线起点。若当前第三近距离严格小于半径，未访问的点不可能改善结果。否则按该查询重扫全云，并在支持 32 路 shuffle 的设备上用子组分摊。重复坐标只要索引不同就能计入，盒子的保守扩大只会增加候选。[RTNN 的邻域搜索方法](https://arxiv.org/abs/2201.01366) · [Khronos 过程 AABB](https://docs.vulkan.org/refpages/latest/refpages/source/VkAccelerationStructureGeometryAabbsDataKHR.html) · [Khronos 光线遍历](https://docs.vulkan.org/spec/latest/chapters/raytraversal.html)

全局跨度能很好地估计均匀点的半径，在 Truck 上则让平均每点遇到 19,631 个候选。公开实现对至少 1,024 点的输入沿点序等距取最多 512 个样本，按三轴四分位距计算中心区域的半径。全局估计超过中心估计四倍时采用中心半径。Truck 的候选降到 42.37 个，需补算的行从 41 个升到 11,089 个。CUDA 张量的工作区总时间从 17.24 ms 降到 3.56 ms。均匀点仍用外包盒，CUDA 张量的工作区从 1.76 ms 增至 1.91 ms。平均 43.30 个候选，5 行需要补算。如今估计半径的额外成本也计入上表。采样顺序、密度、离群点都会影响成本，完整性判定适用于两种半径。

固定全局半径时，均匀点的原生 AABB 驻留查询为 0.578 ms，三角形代理为 0.756 ms。两者的完整重建和查询分别为 1.662 与 1.999 ms，原生 AABB 的完整 refit 路径为 1.427 ms。驻留查询复用已建好的 BVH，包含精确补算，计时采用两端同步的墙钟。额外一次 AABB 重建测出 8.062 ms，该次缺少并行负载记录，原因未定。重编译同一实现后，另一个进程测得 1.626 ms，测前测后均记录到 GPU 空闲。所有这些记录都保留在 JSON 中。

FP64 参考对每个被检查的查询点和所有输入点求距离，最多固定抽查 512 行。小于 512 行时逐行核对。32,768 个均匀点最大绝对差为 `2.94e-10`，Truck 为 `2.16e-6`，统一阈值为 `rtol=3e-6, atol=1e-12`。另外检查了全重合、重复点、共面、共线、大坐标平移、聚簇加离群点、65,536 点及换序移动后重建和 refit。公开算子测试还覆盖了更换工作区大小、非连续存储、非默认 CUDA stream，以及 CPU、CUDA 返回设备。

## MIN/MAX 采样器

Forge 的 `ti.hardware.sampling.SamplerConfig(reduction_mode="min")` 或 `"max"` 在设备能力及纹理格式通过检查后可用。在 R32F 图像上用线性过滤取 2×2 块中心，四个非零权重参与极值归约。边界按 clamp-to-edge 处理，奇数尺寸向上取整。手写对照显式读取四个 texel。数据取本机 Lego 训练图相邻列的有符号亮度差，加两个边缘极值。两种实现均逐元素核对每层值。MIN 另外通过了 1×1003 单列及 193×257 随机图。[Khronos 采样器归约语义](https://docs.vulkan.org/refpages/latest/refpages/source/VkSamplerReductionMode.html)

| 2049×1537，MAX | 手写四读 ms | 采样器 ms | Torch CUDA ms |
| --- | ---: | ---: | ---: |
| 12 层完整金字塔，GPU 时间戳 | 0.06013 | 0.05997 | — |
| 12 层，CUDA 张量输入并取回顶层，墙钟 | 0.9280 | 0.9126 | 0.1955 |
| 已驻留图像，1,048,576 个随机 2×2 界，GPU 时间戳 | 0.02317 | 0.02157 | — |
| 同一批稀疏查询，同步墙钟 | 0.2113 | 0.2131 | — |

257×193 的九层金字塔，手写和采样器 GPU 时间分别是 0.04125 与 0.04138 ms。较大图像的稀疏查询在 GPU 阶段节省约 6.9%，墙钟耗时没有同向改善。由 CUDA 张量开始构建完整金字塔时，Torch CUDA 的耗时更低。适用的消费方是已经在 Vulkan 持有误差图、可以在同一图中直接使用局部极值的后续算子。实际节省的剪枝或训练工作仍需由该消费方测量。GPU 时间戳来自独立的一轮 whole-ticket 采样，未采集独立的纹理或 RT 单元利用率。

## 复测

本次原生功能来自 Forge `61f55ec42`，本地 `master` 的 `a1bb904af` 另含 AOT 导出、独立 runtime、借用 runtime 的回归测试。三近邻用 Forge 活动运行时管理的 AABB 与 TLAS，独立 AOT 几何重建仍要求三角形。公开 gswarp wheel 内含已验证的 SPIR-V。编译基准中的三角形代理等实验变体需要 Vulkan SDK 的 `glslangValidator`。读取本机 Truck PLY 时需要 `plyfile`。

```powershell
$env:TI_VISIBLE_DEVICE = '1'
python benchmarks/forge_ray_knn.py --route public-ray --endpoint cuda --n 32768 --order-seed 174 --output rt.json
python benchmarks/forge_ray_knn.py --route public-ray --endpoint cpu --n 32768 --order-seed 174 --output rt-cpu.json
python benchmarks/forge_ray_knn.py --route rt --n 32768 --ply D:/new_test_gswarp/data/tandt_db/tandt/truck/sparse/0/points3D.ply --output truck.json
python benchmarks/forge_minmax_pyramid.py --target D:/new_test_gswarp/data/lego/train/r_0.png --width 2049 --height 1537 --queries 1048576 --mode max --output pool.json
```

顺序种子取 `174`、`23` 和 `4201`，各启一个进程。使用 `--route rt --global-radius` 复测全局跨度控制组，`--geometry triangle` 运行三角形代理。`forge-cuda` 和 `forge-vulkan` 各测 sweep 及 Morton，`warp-cuda` 测 Warp Morton，`simple-knn` 使用本机独立 CUDA 扩展。完整脚本保留逐轮耗时，仓库 JSON 汇总各进程中位数、环境、输入校验和与正确性结果。
