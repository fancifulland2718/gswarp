# 何时在 gswarp 中启用 Warp 的可选接口

下表的 stable / advanced 对照用于判定开关的增量收益。与原生 3DGS 的直接性能比较使用同机重新编译的 Graphdeco CUDA Rasterizer。[CUDA 基准与精确计数时间线](binning_readback.md)

在 RTX 4060 Laptop 上，**300K 粒子、约 247 万条 tile 引用的标准 3DGS 前向适合试用 bounded radix**。默认两阶段排序的末次 radix 从 0.583 降至 0.318 ms，公开前向从 4.106 降至 3.467 ms。同一输入换成 64 位 packed key，排序也变快，公开前向却没有稳定收益。对 SSIM，**在 1.20 上使用 same padding 训练时，可单独试用 80 寄存器上限**。本机两个图像尺寸的完整 SSIM loss 前反向均有改善。两项设置都保留显式选择。

| 要运行的路径 | 启用条件 | 选择 |
|---|---|---|
| 常规训练与性能对照 | 已验证的 Warp 1.12.0，支持 Python 3.10 | 使用默认配置 |
| Standard 或 flow 3DGS 的 tile 排序 | Warp ≥1.20、公开 radix 接口暴露 `end_bit` | `GSWARP_WARP_BACKEND=advanced`。支持两种 Warp sort mode；显式 `torch` 使用原有 Torch 路径 |
| Standard 3DGS 逐位重复的反向 | Warp ≥1.20，advanced 后端 | 在现有设置中设 `backward_mode="deterministic"`，适用于梯度对照。[代价和覆盖范围](warp_tile_backward.md) |
| Same-padding SSIM 的垂直训练 kernel | Warp 的 `@wp.kernel` 暴露 `cuda_max_registers`（自 1.17），编译 Toolkit ≥12.4；性能验证使用 1.20 | **首次调用 Warp SSIM 前**设置 `GSWARP_SSIM_REGISTER_CAP=80`，默认 `auto` |

Rasterizer 的 `auto` 和 `stable` 都保留全宽排序。显式 `advanced` 只对已接入的 standard、flow 方法族生效，其他方法族或不满足版本条件的安装会报明原因。1.19 已有位区间形参，但 1.20 同时修复了原生工具的侧流资源生命周期和设备选择问题，因此将这条 gswarp 路径验证在 1.20 上。Python 3.10、最低依赖、GPU 架构及默认 wheel 与 CUDA 12 wheel 的安装策略沿用首轮结论。1.8.0 是元数据下界，1.8.1 是这台机器上通过 Rasterizer 的最低补丁版。[版本与安装报告](warp_version_selection.md) · [Warp 1.20 排序实现](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/utils.py#L331-L445) · [设备修复 GH-2262](https://github.com/NVIDIA/warp/issues/2262)

## 从历史 binning 实验到当前执行路径

内部的 `binning_optimization_session_2026-03-16.md` 记录了从一次 64 位排序改为“先按深度排粒子，再按 tile 稳定排引用”的实验。4,096 点时 binning 从 0.574 增至 0.917 ms，16,384 点时从 3.095 降至 2.626 ms，32,768 点时从 6.256 降至 5.217 ms。不同规模还改变了分辨率。`scalar_allocator_profile_2026-03-18.md` 中后续的排序交叉点也有摆动，且逐次分配 Warp 输出、再包装为 Torch 张量曾导致回退。当前实现已复用双缓冲排序区。重做那次缓存优化，或按点数设置自动阈值，都缺少依据。

当前发射 kernel 先把 tile 坐标裁到网格，写出 `tile_y * grid_x + tile_x`。800×800、16×16 tile 时共有 2,500 个 tile，编号仅用 12 位。两阶段算法保留对 300K 粒子的完整深度排序，只将后面的稳定排序缩短为 12 位。packed 算法从 64 位缩短为 44 位，低 32 位仍是完整的 FP32 深度位模式。一个 tile 时，第二遍的范围是空区间，输入次序已经满足要求。实现只用网格尺寸推导上界，无需在 GPU 上求最大编号。

两个独立进程各跑一次 stable / advanced / advanced / stable。每块预热 10 次、测量 30 次。固定设备、FP32、300K 粒子、输入种子、SH3、相机和分辨率，分别将高斯尺度乘以 1、5、12。表中为四个块中位数再取中位数，单位为 ms，每格从 stable 指向 advanced。末次 radix 和 binning 来自插桩运行，公开前向来自独立的无插桩运行。CUDA event 跨越调用边界，可能含 GPU 等待 Host 提交的空档。[各块 Host / event 原始值](warp_optional_evidence.json)

| tile 引用数 | 排序模式 | 末次 radix | binning | 公开前向 |
|---:|---|---:|---:|---:|
| 98,028 | 两阶段 | 0.105 → 0.048 | 0.689 → 0.529 | 1.971 → 1.936 |
| 595,028 | 两阶段 | 0.188 → 0.111 | 0.699 → 0.628 | 2.807 → 2.461 |
| 2,466,304 | 两阶段 | 0.583 → 0.318 | 1.487 → 1.293 | 4.106 → 3.467 |
| 98,028 | packed | 0.146 → 0.150 | 0.462 → 0.679 | 1.907 → 1.945 |
| 595,028 | packed | 0.315 → 0.248 | 0.744 → 0.685 | 2.793 → 2.695 |
| 2,466,304 | packed | 1.929 → 1.438 | 2.692 → 2.193 | 5.186 → 5.236 |

最密输入的两阶段末次 radix 在所有块中分别落在 0.582–0.619 与 0.317–0.319 ms，公开前向则是 3.630–4.973 与 3.284–3.681 ms。后者有交叠，不能将两组前向中位数的全部差额归因于 radix。packed 路径在最密输入上节省约 0.49 ms 排序，完整前向的波动足以盖过这笔收益。相同 595K 引用在 1.20 +cu12 的非默认流上也得到相同结果和更短的末次 radix；该短测只用于验证设备与流路径。精确引用数仍由 scan 后的 `.item()` 回读，后续 launch 的 count 与图私有 point list 的有效长度都用到它。缩短键宽无法消除这个同步点。

## 被排序基准暴露的图生命周期问题

在启用梯度时反复运行标准公开前向并丢弃输出，试跑一度逼近 8 GiB 显存。独立探针在 1.20 stable 下保留输入与缓存，每次丢弃所有返回值，对 `color.grad_fn` 留弱引用，执行 `gc.collect()` 和 CUDA 同步，再读 `torch.cuda.memory_allocated()`。这是 Torch 活跃分配，单位 MiB。

| 丢弃前向的累计次数 | 1 | 2 | 5 | 10 |
|---|---:|---:|---:|---:|
| 修复前 | 122 | 149 | 271 | 475 |
| 修复后 | 122 | 71 | 71 | 71 |

修复前四个检查点的节点都仍存活，修复后均已释放。自定义 Autograd forward 返回了反向状态也持有的张量对象，PyTorch 随后给该对象附上了指向同一个节点的梯度边。首次 recorded launch 也可能持有输出描述符。现在 standard、flow 及复用相同返回契约的前端向 PyTorch 交付独立的 tensor 对象，底层 storage 仍共享。保留的图仍可反向，释放图也无需清空整个缓存。标准与 flow 回归直接检查丢弃后的节点弱引用。排序表全部使用修复后的代码。旧报告中反复只做 forward 的插桩部分对这一现象敏感。

## SSIM 的寄存器预算

在同一 1.20 默认 wheel 上，以默认 / 80 / 80 / 默认为顺序启动四个进程。两次默认编译的垂直训练前向、反向分别使用 112、92 个寄存器，启用选项后驱动读数均为 80。每次每个尺寸预热 15 次、测量 50 次。下表保留两轮热运行的中位数，单位 ms。混合 loss 为 0.8 L1 + 0.2 (1 − SSIM)，包括对输入求梯度。[上游 per-kernel 选项 GH-1671](https://github.com/NVIDIA/warp/issues/1671)

| 工作负载 | 默认两轮 | 80 寄存器两轮 |
|---|---:|---:|
| 800×800，SSIM loss 前反向 | 1.620 / 1.672 | 1.518 / 1.433 |
| 800×800，混合 loss 前反向 | 2.031 / 1.944 | 1.765 / 1.709 |
| 545×980，SSIM loss 前反向 | 1.258 / 1.277 | 1.116 / 1.152 |
| 545×980，混合 loss 前反向 | 1.647 / 1.483 | 1.397 / 1.351 |

这定位到编译器可调的一项成本。驱动寄存器读数与执行时间均发生变化，尚无 occupancy、spill 流量等计数器来区分具体原因。首轮 800×800 的改善较弱，64 寄存器也曾退化，因此保留默认编译策略。四遍算法、私有 workspace、valid padding 与 inference kernel 均沿用原路径。545×980 匹配历史训练图片尺寸，像素为固定种子生成。本实验测量单步 loss，不能推算完整 3DGS 训练增益。

## 验证与复现

- 输出比对包含逐项相等的 point list、tile ranges、图像、radii 和所有标准 metadata。两种排序、三个重叠度及 +cu12 侧流的公开颜色反向，六类输入梯度全部满足 `rtol=2e-4, atol=5e-6`，最大绝对差为 4.66e-9。另覆盖等深、异色粒子在单 tile 与 3×3 非二次幂网格上的 standard / flow 前反向。SSIM score 与逐像素梯度对照原固定参考，满足 `rtol=2e-4, atol=1e-10`。
- 74 项全套在 1.20 两种 wheel 各通过 73 项，单 GPU 跳过双卡用例。1.12 与原生 Python 3.10 的 1.8.1 各通过 72 项，另跳过需要新版 bounded radix 的用例。强制 advanced 和寄存器上限时，Rasterizer / SSIM 合同测试 35 项通过 34 项，含多个活跃图、缓存扩容与非默认流。1.12 上显式要求寄存器上限会在内核声明时提示缺少的接口。
- 1.20 默认 wheel 同时打开两个选项，用 Compute Sanitizer 的 `memcheck --track-stream-ordered-races all` 跑 Rasterizer 双流前反向、侧流缓存扩容和 SSIM 双流梯度三项检查，得到 0 errors。
- 修复后，在同一输入与原参考张量上重跑 1.12 / 1.20 stable。300K Rasterizer backward event 为 5.796 / 5.546 ms，800×800 默认 SSIM loss 前反向为 1.225 / 1.484 ms，545×980 为 1.038 / 1.254 ms。保留 1.12 作为普通训练性能基线。新版首编、架构范围和双 GPU 的证据边界见[首轮报告](warp_version_selection.md)。

从仓库根目录执行以下命令；两个环境使用相同的 Torch、设备与参考文件。将寄存器选项在独立进程的环境中切换，再运行 `warp_versions.py` 即可比较 SSIM 训练路径。

```text
python -m unittest discover -s tests
python benchmarks/warp_radix_range.py --output range.json
python benchmarks/warp_radix_range.py --output side.json --side-stream --scales 5
python benchmarks/warp_versions.py --output baseline.json --save-reference ref.pt
python benchmarks/warp_versions.py --output candidate.json --reference ref.pt
```
