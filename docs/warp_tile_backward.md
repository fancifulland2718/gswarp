# 旧版 Rasterizer 限制在 Warp 1.20 上的复测

**标准 3DGS 现在可以在同一设备、同一构建上重复得到逐位相同的反向梯度。** 需要比较微小的 kernel 改动、定位舍入差异或建立可重复的梯度基准时，选择 Warp 1.20 的 advanced 后端，并使用现有的逐调用设置。常规训练继续用默认 warp32 反向。在本机四档输入的轮换对照中，可重复模式的公开反向耗时是普通反向的 1.65–2.57 倍。[完整数据](warp_tile_backward_evidence.json)

```python
import os
os.environ["GSWARP_WARP_BACKEND"] = "advanced"
# settings 是标准 3DGS 的 GaussianRasterizationSettings。
settings = settings._replace(backward_mode="deterministic")
```

## 从历史记录到当前代码

早期内部 `WARP_BACKEND_README_zh.md` 的 C2 实验记录了每个 Gaussian 需要 10 次标量原子加的实现。仓库 `aa6b62e` 的 Rasterizer 文档随后记录了 256 线程反向的归约屏障、相对 warp32 的 2–3 倍退化、向量 tile 原子操作受限，以及跨次反向梯度的差异。开始本轮工作时，`0b13c11` 已对 XY、conic/opacity、RGB 分别调用 vec2、vec4、vec3 的 tile reduce 和 tile atomic，深度使用标量。历史标量限制已经过时。仍可复现的是跨 warp、跨 tile 向同一粒子累加时的舍入顺序差异。[历史限制](https://github.com/fancifulland2718/gswarp/blob/aa6b62e/docs/rasterizer.md#L595-L659)

Warp 1.20 的 `RUN_TO_RUN` 能处理普通 `wp.atomic_add`，上游在重写目标中显式排除了 `tile_atomic_add`。因此直接给原 render kernel 设置该选项无法覆盖竞争写入。我们在真实反向中比较了两种可以覆盖这次竞争的做法。[Warp 的确定性原子重写](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/deterministic.py)

- 两者都复用渲染的解析导数和逐像素反向递推。一个 256 线程块负责一个 16×16 像素 tile，归约后将每条引用写入独占的槽位。此时不同块的到达顺序不会影响该槽的值。
- 通用方案用四个普通原子操作向最终输出 scatter，并为这个独立的 kernel 选择 Warp 的 `RUN_TO_RUN`。上游需保存 scatter 记录、读取记录数并排序归约。300K、高覆盖时，独立进程测试的 Host / event 为 **51.83 / 54.21 ms**，Warp 内存池进程高水位 **620 MiB**。
- 接入方案用 `wp.utils.radix_sort_pairs(..., end_bit=...)` 一次稳定排序，把 tile 顺序的引用按 Gaussian ID 分组。排序位数从输入点数直接得到。每组由一个线程按原顺序读取四类梯度并写出，一条引用含 10 个 FP32 分量。相同筛选轮的 Host / event 为 **1.40 / 22.24 ms**，Warp 池高水位 **45.9 MiB**。这一实现没有给反向引入新的 Host 计数回读。单个大粒子覆盖很多 tile 时，组内串行累加会限制吞吐。[Warp 发布版 radix 实现](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/utils.py)

反向临时区显式分配每条引用 40 B 的部分和，加上键与序号的双缓冲 16 B。在 2,466,304 条引用时约为 **131.7 MiB**，另有排序库工作区。整个反向还要生成 SH 等梯度，Torch 的整段峰值与 Warp 池高水位不能相加当作该特性的增量。重复使用同一 autograd 图时，首轮反向后照常释放 typed state；随后用图冻结的选项重放同一前向。各向异性的测试曾在重放时发现均值梯度最低几位不同，原因是旧 fallback 把计算协方差拆成另一个 kernel。沿用同一融合预处理后，保留图的两次反向也逐位一致。这种重放会给同一图的第二次反向增加一个前向的工作量。

## 与 Graphdeco CUDA 的直接对照

RTX 4060 Laptop 8 GiB，驱动 610.62，CPython 3.11.15，Torch 2.7.0+cu126，Warp 1.20.0 默认 wheel。原版 CUDA Rasterizer 来自 Graphdeco `gaussian-splatting@54c035f` 的子模块 `9c5c202`，为相同 Python / Torch ABI 和 sm_89 编译。固定相机、FP32、800×800、SH3 和随机 RGB 上游梯度，65,536 点取同一 300K 输入前缀。CUDA 和 gswarp 有各自的 tile 覆盖筛选，表中给出两侧真实引用数。均对 RGB 求导，未把不同语义的深度输出加入跨实现的 loss。[CUDA 构建与覆盖说明](binning_readback.md)

每档输入在同一个进程运行三条路径的全部六种排列，每块先预热 3 次、测量 6 次。每次先排空前向，再从 autograd 调用前的 CUDA event 计至返回后的 event。表中给出六个块中位数的中位数，单位 ms；event 区间包含等待 Host 提交的空档。两个 gswarp 模式共用 advanced 前向，只改变反向累加。这里的“普通”指默认的 `backward_mode="manual"`。

| 粒子 / 尺度 | 引用数 CUDA / gswarp | Graphdeco CUDA | gswarp 普通 | gswarp 可重复 |
|---|---:|---:|---:|---:|
| 65,536 / ×5 | 182,729 / 128,935 | 48.79 | 26.25 | 43.27 |
| 300,000 / ×1 | 117,039 / 98,028 | 9.34 | 15.17 | 36.31 |
| 300,000 / ×5 | 843,002 / 595,028 | 46.02 | 27.42 | 57.07 |
| 300,000 / ×12 | 3,749,099 / 2,466,304 | 89.76 | 42.13 | 108.48 |

本机绝对计时波动大。例如 300K / ×12 筛选轮测得 CUDA / 普通 / 有序归约为 24.50 / 12.16 / 22.24 ms；最终同进程轮换得到表中结果。两轮的可重复模式均比普通模式慢，不宜用分进程测试中 gswarp 与 CUDA 的名次声明跨实现速度优势。最终轮换中的 300K / ×12 Host 提交时间依次为 0.57 / 1.24 / 1.82 ms。与本轮变更前的 `0b13c11` 普通反向也做了独立进程核查，数值与 CUDA 的误差量级一致，时间记录随运行批次明显变化。[各块数值与独立进程对照](warp_tile_backward_evidence.json)

四档输入分别预热 4 次、测量 12 次。逐个比较均值 3D、屏幕均值、SH、opacity、scale、rotation 六个 FP32 梯度张量的位模式。接入模式每档均有 **0 个变化值**。单次冻结输入并不让普通 Warp 或 Graphdeco CUDA 的梯度逐位重复。为区分逐位一致与数值正确性，轮换测试另外保存三条路径的梯度。全部 case / 张量中，接入模式对普通 gswarp 的最大绝对差为 2.62e-10，最大的相对 L1 为 4.23e-07；对 Graphdeco 分别为 1.87e-06、1.26e-03。相对 L1 按每个张量分别计算。

## 为什么前向只删了 ID 广播

现有前向每次先用 Gaussian ID 在全局内存加载字段，内层只消费字段。删去无消费者的 ID tile 后，Warp 1.20、sm_89 的 SASS 从 **14 个静态 BAR 位置、859 条指令**降为 **12 个、848 条**。再把四个字段装进 struct 做一次 tile 广播，可以降至 **6 个、816 条**。这三个版本在三档 300K 输入下的公开前向输出均逐位相同。静态指令位置和每个粒子实际执行的动态屏障次数是两种度量。

复用真实前向的同一组输入、输出缓冲与记录的 launch，在六种轮换顺序中每块连续发射 8 次。原版 / 删 ID / struct 三种 kernel 的 event 中位数分别为：×1 的 0.493 / 0.455 / 0.500 ms，×5 的 1.013 / 1.011 / 1.025 ms，×12 的 1.239 / 1.270 / 1.204 ms。公开调用的 Nsight 时间线也保存在数据文件中。struct 的屏障减少最明显，×5 的隔离测量却略慢于删 ID 版本。分支里仅移除冗余 ID tile，无需新的布局、版本开关或最低依赖。[反汇编与原始样本](warp_tile_backward_evidence.json)

## 使用边界和复现

- 选项只用于 standard 3DGS 的 advanced provider。Python 3.10 的常规训练、低版本 Warp 及其他方法族继续使用已有模式。未要求全局启用 Torch 或 Warp 确定性。本次验证范围是固定设备、软件、输入、stream 依赖和上游梯度；跨 GPU、跨编译器和整个训练过程的逐位一致性未验证。
- 1.20 默认与 CUDA 12 wheel 各发现 76 项回归测试，通过 75 项，单卡跳过双 GPU 测试。1.12 和 1.8.1 各通过 73 项，另外跳过两项需要 bounded radix 的检查。侧流用例覆盖空输入、单粒子、各向异性粒子、非完整 tile、深度开关、两种反向模式同时建图、反向逆序和保留图。Compute Sanitizer 在侧流回归上报告 0 个错误，启用了 stream-ordered race 检查。
- 既有 binning 精确计数回读仍然适用。该读回是否值得移除取决于前驱工作和 GPU 空档；有序归约只处理反向已有的有效列表。[前向回读时间线](binning_readback.md)

在仓库根目录运行，CUDA_PACKAGE_ROOT 指向已为当前 Torch 编译的 Graphdeco Python 包的父目录。输出 JSON 包含原生扩展哈希、各模式实际引用数、每块 Host/event 以及逐张量误差。

```text
python benchmarks/backward_repeatability.py --mode paired --cuda-package-root CUDA_PACKAGE_ROOT --points 300000 --scale 12 --warmups 3 --repeats 6 --output paired.json
python benchmarks/backward_repeatability.py --mode deterministic --points 65536 --scale 5 --warmups 4 --repeats 12 --output repeat.json
```
