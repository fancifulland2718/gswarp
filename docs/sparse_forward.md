# 像素何时可以退出同一批 tile 引用

已用训练完成的 31.3 万和 206 万点云重放本页的前向改动，并与原生 Graphdeco rasterizer + CUDA fused-SSIM 对照。Lego 的主要差距落在像素反向；相同的梯度写回策略在 Truck 上收益反向。[真实点云、A/A 对照和两种反向消融](checkpoint_replay.md)

本地提交 `09e196b` 修改了标准 3DGS 使用的协作渲染前向。一个 16×16 tile 的 256 个线程仍共同装入一批高斯。像素一旦达到原有透射率阈值，就退出这一批的内层循环；到了下一批，它仍参与整个线程块的结束投票和协作加载。这保留了共享内存同步点，也保留了排序、透明度递推、最后贡献者编号和全部反向导数。该改动同样适用于使用这一前向的 Mip 路径。[实现](../gswarp/_internal/backends/warp/render_kernels.py) · [跨三批引用的回归](../tests/test_rasterizer_cuda_contracts.py)

## 公开接口与 Graphdeco CUDA

RTX 4060 Laptop 8 GiB、Windows WDDM、Python 3.11.15、Torch 2.7.0+cu126。使用 800×800、SH3、FP32，六类输入都求导。旧版为 `25c2d95`，对照是直接进入已提交代码的 `current` 和本机编译的 Graphdeco CUDA 3DGS。每个 Warp 版本使用独立进程，每两轮反转场景和后端顺序，六轮、每块 14 步。前向列连续渲染直到块尾同步，光度步另测公开前向、L1 + fused SSIM 和反向。表中各值为块中位数，单位 ms。[基准脚本](../benchmarks/sparse_forward.py) · [CUDA 版本与构建](binning_readback.md) · [逐块计时、二进制摘要和误差](sparse_forward_evidence.jsonl)

| 粒子 / 可见，尺度 | gswarp 引用数 | Warp 1.20 渲染 kernel 旧 → 新 | 公开前向旧 → 新 / CUDA | 光度步旧 → 新 / CUDA |
|---|---:|---:|---:|---:|
| 65,536 / 36,842，×5 | 595,028 | 0.846 → 0.599 | 1.571 → 1.309 / 1.157 | 8.286 → 7.874 / 13.789 |
| 300K / 36,842，×1 | 98,028 | 0.367 → 0.299 | 1.518 → 1.437 / 0.627 | 5.900 → 5.961 / 5.351 |
| 300K / 36,842，×5 | 595,028 | 0.825 → 0.587 | 2.013 → 1.852 / 1.269 | 9.103 → 8.829 / 14.866 |
| 300K / 36,842，×12 | 2,466,304 | 1.185 → 0.845 | 3.336 → 2.952 / 4.703 | 12.405 → 12.170 / 26.531 |
| 300K / 300K，×1 | 800,581 | 2.580 → 2.010 | 4.052 → 3.408 / 2.750 | 20.353 → 19.815 / 17.015 |
| 300K / 300K，×5 | 4,846,789 | 1.347 → 1.001 | 4.839 → 4.456 / 8.247 | 15.926 → 15.330 / 28.214 |

在 1.12 和 1.20 的六种输入、各六轮里，渲染 kernel 的 72 个配对都更快。按每组内的配对中位数比较，缩短约 18%–30%。1.12 的 300K 部分可见 ×5 公开前向为 1.992 → 1.770 ms，光度步为 8.905 → 8.547 ms。部分可见 ×1 只省约 0.07 ms 的 kernel 时间，两版都没有稳健的整步收益。每行的 CUDA 使用相同叶张量和 RGB 目标，保留其自身的 tile 覆盖与附加输出；两种实现的内部引用数可以不同。

## 提前退出解释了多少

原实现每处理一个引用，都在 `if done == 0` 下执行像素计算。新实现让完成的像素直接 `break`。同一 warp 内还有活跃像素时，硬件仍可能执行这条循环；仅从源代码数跳过的迭代，无法预测所省的 GPU 时间。

为区分结束条件和编译结果，重放同一份前向保存的排序列表与几何，另做一组禁用提前终止的输入。若最长 tile 列表长度为 $L$，将每个高斯的不透明度限制到 $1-10^{-3/L}$ 以下，则遍历完最长列表后的透射率仍至少约为 $10^{-3}$，高于 $10^{-4}$ 停止阈值。这个对照只在计时外改写 opacity 并保留原覆盖列表，用于测试循环机制。每个条件内旧、新输出逐位一致。[固定列表重放](../benchmarks/sparse_exit_control.py)

| 300K 输入，Warp 1.20 | 正常 opacity，旧 / 新 ms | 禁止提前终止，旧 / 新 ms | 禁止提前终止，旧循环强制 64 个寄存器 ms |
|---|---:|---:|---:|
| 部分可见 ×1 | 0.458 / 0.370 | 0.408 / 0.347 | 0.414 |
| 部分可见 ×5 | 0.975 / 0.688 | 2.376 / 1.813 | 2.227 |
| 部分可见 ×12 | 1.395 / 0.924 | 8.417 / 6.569 | 8.194 |
| 全可见 ×1 | 2.754 / 2.250 | 2.934 / 2.318 | 2.857 |

没有像素能够提前结束时，新循环仍更快。检查 sm_89 的前向 cubin，旧编译结果每线程使用 72 个寄存器，新结果使用 64 个；两者每块均用 1,072 B 静态和 10,256 B 动态共享内存。CUDA Driver 按实际 256 线程块计算的每 SM 最大驻留块数从 3 增至 4。这是驻留上限，实际执行期间的占用率未采样。对旧循环强制 64 寄存器后也能驻留 4 块，但报告每线程 40 B local memory，旧、新自然编译均为 0 B。限寄存器只收回部分时间；现有测量不足以把剩余改善分配给指令调度、分支或访存。仓库采用了循环改动，两版 Warp 均可编译。

## 哪些稀疏路径没进入默认执行

标准 3DGS 的 `auto` 覆盖先取得 SnugBox，再沿短轴做 AccuTile 扫描。这条既有路径已经缩小了 tile 引用集。物理仿真里按网格单元组织活动交互的思路，可以进一步用在引用填充、局部分组或像素停止条件上。这三处的成本不同。[gswarp 覆盖策略](../gswarp/_internal/coverage.py) · [Speedy-Splat 作者对 AccuTile 的说明](https://speedysplat.github.io/) · [NVIDIA 的网格碰撞宽阶段](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-32-broad-phase-collision-detection-cuda)

- **跳过空粒子和已知满矩形。** 已有相邻前缀和之差给出每个粒子的确切引用数。若等于矩形面积，可以直接枚举矩形。小足迹下，36,842 个活跃粒子中有 27,772 个满足这一条件，覆盖了 98,028 条引用中的 78,017 条。实际填充 kernel 却是 0.0203 → 0.0206 ms。大足迹只有 29 个满矩形。另一条仅检查空区间的分支在大足迹下将填充从 0.391 降到 0.367 ms，全可见 ×5 则为 0.701 → 0.700 ms。六组排序后的 tile 和点 ID 都逐项核对；单独填充占用的预算太小。[填充计数与重放](../benchmarks/sparse_fill_work.py)
- **按实际引用数选排序。** 在现有精确计数处，用 “引用数不超过输入粒子数” 选择直接排序 packed tile/depth key，稠密时用原两阶段排序。这要求先扫描原始顺序，稠密分支还要扫描深度排序后的顺序。×1 分箱阶段从 0.498 降到 0.414 ms，连续步的配对中位差为 +0.011 ms。×12 公开前向 event 从 3.475 增至 3.960 ms。继续保留已有显式排序模式。
- **短列表和较小线程组。** 在 ×1 的 1,156 个非空 tile 中，有 1,155 个至多含 128 条引用。但改走逐像素直接读取后，短列表分支将渲染从 0.372 增至 0.664 ms；部分结果出现浮点差异，RGB 最大绝对差约 0.00080。把协作组改成 64 或 128 线程能缩短部分场景，但全可见 ×1 的结果受分组影响，收益也小于已采用的循环改动。首批省略一次投票、尾批只装入有效 lane 及指数计算前的保守阈值检查，也没有稳定改善整步。
- **同次前向复用描述符。** 在融合预处理后将已有的八次视图包装调用替换为同图引用。五种输入中，分箱 Host 的配对中位数分别省 0.034–0.107 ms。部分可见 300K ×1 的连续步差为 +0.003 ms，全可见 ×5 为 −0.026 ms。这个量级不足以让常规状态再携带一组描述符。逐帧可见性预裁剪沿用前次结论。[预裁剪与读回对照](raster_visibility_cost.md)

## 正确性与复现

在两个 Warp 版本的六组集成输入上，对旧实现的 RGB、深度、alpha、radii、每像素最后贡献者编号、tile 范围及排序点列表均逐项相等。用包含 RGB、深度和 alpha 的标量损失检查六类输入导数，最大逐张量相对 L1 为 1.36e-7。新增解析用例在一个 15×13 边缘 tile 放入 600 个相同足迹，覆盖无贡献、首批终止、第二批终止和遍历至第三批，并检查中心像素的颜色导数。

Warp 1.20 默认与 CUDA 12 wheel 各完成 88 项回归，87 通过，单卡跳过双 GPU 用例。1.12 和 1.8.1 各通过 85 项，另跳过两项版本限定测试。在 1.12 和 1.20 分别用 Compute Sanitizer 检查三批终止和侧流上有存活图的两项用例，synccheck、memcheck（含 stream-ordered race）均为零错误，racecheck 为零 hazard。这些结果来自一张 RTX 4060 Laptop。

在本提交的仓库根目录运行，`CUDA_PACKAGE_ROOT` 指向已有 Graphdeco Python 扩展的包父目录。实验变体只在独立 benchmark 进程中加载，基线源码来自本地 Git 对象 `25c2d95`。

```text
python benchmarks/sparse_forward.py --cuda-package CUDA_PACKAGE_ROOT --output integrated.json --blocks 6 --steps 14 --cases small mixed wide high_small high mixed65
python benchmarks/sparse_forward.py --cuda-package CUDA_PACKAGE_ROOT --output sorting.json --modes base packed adaptive cuda
python benchmarks/sparse_forward.py --cuda-package CUDA_PACKAGE_ROOT --output fill.json --modes base zero full both cuda
python benchmarks/sparse_fill_work.py --output fill-replay.json
python benchmarks/sparse_exit_control.py --output no-stop.json --register-control
```
