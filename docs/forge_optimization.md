# Forge CUDA 性能与数值对照

在 RTX 5090 上，4,096 点、128×128 的公开光栅前反向由 2.26–2.50 ms 降到 1.58–1.61 ms。按两轮中位数的均值计算，耗时下降 33%。固定 Warp 在同一场景为 1.39–1.40 ms。Forge 的设备 kernel 总耗时已经低于 Warp，整步仍花更多时间提交工作。测试为 Windows、驱动 610.88、Python 3.14.3、Torch 2.11.0+cu130、Warp 1.12.1、Taichi-Forge 0.7.1 build 2。优化前为 `96e6ad6`，优化后的代码和基准驱动为 `71a221d`，Warp kernel 基线为 `7213e77`。[原始计时、显存、逐张量误差及剖析指标](../benchmarks/results/forge-optimization-rtx5090.json)

## 实现

- 光栅前向为每个像素分配一个 CUDA warp，一批 32 个点并行计算 alpha。ballot 给出通过阈值的 lane，按位次序读取对应的点，沿用原来的逐贡献者透射率乘法、截断和 Flow 前 K 个贡献者顺序。
- 光栅反向从前向保存的终点遍历。每个 lane 表示一个贡献者，使用 shuffle 做五级前缀扫描，组合透射率和背景颜色的仿射递推。有效 lane 向对应 Gaussian 原子累加梯度。扫描改变了反向浮点归约次序。
- 深度优先排序的第二级只需 32 位 tile ID。将排序结果中的点编号收集与区间构建合成一次 launch。反向只清零参与累加的缓冲，投影 kernel 为不可见点写零。梯度中间量共用一次临时分配。
- SSIM 每个 256 线程块生成 32×8 的输出，把带 halo 的 18 行水平滤波结果放入共享内存，再做垂直滤波。前向和手写反向各用一个 Forge kernel，训练仍为当前 Autograd 图保存局部导数。
- Torch 绑定缓存已验证的参数布局和 JIT 特化键。动态长度沿用特化，每次调用重新绑定当前设备指针和形状，重置 Forge 后重新查找或编译。非默认 Torch stream 继续使用事件和 `record_stream` 保护生命周期。42 个 Warp kernel、21 个 Warp func 的设备端对应关系继续由清单测试检查。[逐项映射](forge_operator_map.md)

## 公开接口耗时

六个进程依次运行优化前 Forge、优化后 Forge、Warp、Warp、优化后 Forge、优化前 Forge，复用已预热的磁盘缓存。每个进程对每项运行 31 次，下表给出两轮稳态中位数范围，单位 ms。光栅器使用相同点集、相机、`accutile_sweep`、`warp_depth_stable_tile` 和颜色梯度。每次计时同步结束事件。Nsight 另起进程采样。

| 操作 | 优化前 Forge | 优化后 Forge | 固定 Warp |
| --- | ---: | ---: | ---: |
| Standard，512 点，64×64，883 个 tile 引用 | 2.16–2.38 | 1.54–1.59 | 1.20–1.27 |
| Standard，4,096 点，128×128，13,050 个引用 | 2.26–2.50 | 1.58–1.61 | 1.39–1.40 |
| Standard，16,384 点，256×256，107,293 个引用 | 2.51–2.57 | 1.77–1.79 | 1.43–1.44 |
| Standard，256 点，512×512，1,730 个引用 | 2.27–2.28 | 1.56–1.61 | 1.20–1.34 |
| Flow，512 点，64×64，K=20，颜色和 alpha 损失 | 2.39–2.54 | 1.77 | 1.63–1.74 |
| SSIM，1×3×128×128，训练前反向 | 0.73–0.81 | 0.38–0.41 | 0.29–0.30 |
| 精确 KNN，4,096 点，Morton | 0.75–1.36 | 1.15–1.17 | 1.58–1.59 |
| 同一组点，Forge 的默认 x 轴扫描 | 0.43–1.05 | 0.39–0.71 | 同上 |

KNN 算法沿用上一版，两次 Forge 测量的波动较大。独立原生 CUDA rasterizer 在相同四组点上的颜色前反向单轮中位数依次为 0.489、0.690、0.988、0.586 ms。该扩展有自己的分桶策略、辅助输出和深度定义。720×1280 的三通道 `same` SSIM 前反向在 Forge、Warp、原生 CUDA 上分别为 0.599、0.365、0.197 ms。

## 设备执行、主机提交与显存

以下为 4,096 点标准场景。Nsight Systems 2026.1.2 在五步预热后捕获三步。前反向单 kernel 取三次中位数，所有设备 kernel 累计时间取每步平均。行内的设备时间均为 µs。

| 指标 | 优化前 Forge | 优化后 Forge | Warp |
| --- | ---: | ---: | ---: |
| 光栅前向并行 kernel | 152.96 | 47.10 | 57.89 |
| 光栅反向并行 kernel | 330.82 | 100.70 | 336.58 |
| 整步所有 GPU kernel 累计 | 563.55 | 205.09 | 453.33 |
| 每步 kernel 数 | 43 | 33 | 29 |

Nsight Compute 2026.1 对同一反向并行 kernel 采集 `LaunchStats` 和 `SpeedOfLight`。线程块保持 128 线程，实际 launch 从 128 块变为 8,160 块，Waves Per SM 从 0.13 增至 9.60，SM 吞吐率从 3.43% 增至 16.57%。寄存器从每线程 80 增至 94。九遍 replay 的 duration 为 378.72 和 117.34 µs。

未开启 profiler 时，优化后 Forge 的完整调用在主机侧提交耗时 1.53–1.56 ms，同一指标 Warp 为 1.20–1.23 ms。Forge 单独同步测得的前向为 0.94–0.96 ms，反向为 0.63–0.64 ms，其中前向的 binning 为 0.47–0.52 ms。两端每步各有一次变长分配所需的 DtoH。Forge 每步另有 9 次 HtoD 和 4 次 DtoD，Warp 记录到 3 次 DtoD。提交耗时包含中途等待，和设备执行会重叠。

4,096 点时两版 Forge 的 Torch allocator 峰值增量均为 1.72 MiB，Forge runtime 报告约 160.38 MiB device raw。Warp 的 Torch 峰值增量为 1.79 MiB。整卡占用只在阶段边界取样。已有磁盘缓存时，首个 512 点前反向在优化前后分别为 1.29–1.34 s 和 1.33–1.40 s，包含进程内初始化。[首次编译及资源统计口径](forge_parity.md)

## 数值边界

两种默认 DSL 各通过 90 项测试，原生 CUDA rasterizer、SSIM、KNN 均参与对照。新增用例覆盖含拒绝点的多 warp Flow 顺序、跨网格步长的后段像素及反向、Forge 重置后的重新绑定。81 点 Standard 场景中，Forge 对 Warp 的所有浮点输出最大绝对差为 4.36e-6，输入梯度最大相对 L2 为 1.65e-6。倍率 1 时，对独立 CUDA 的颜色最大绝对差为 4.18e-6。四种 Flow 开关组合的梯度最大相对 L2 为 1.49e-6。

在 4,096 和 16,384 点的实际计时输入上，优化前后 Forge 的 RGB 与深度逐元素相同，alpha 最大绝对差 2.39e-7，输入梯度最大相对 L2 为 7.92e-7。对固定 Warp，两幅图各有一个像素的 RGB 最大通道绝对差超过 1e-4，整图 RGB 相对 L2 分别为 1.03e-5 和 7.47e-6。用 Flow 逐个读取该像素的贡献者后确认，两端各有一个点落在 alpha 接受阈值 `1/255` 的两侧。例如 4,096 点场景的第 1,045 号点，使用两端保存的投影复算 alpha 得 0.0039215772 和 0.0039215661。该像素的 RGB 最大绝对差为 8.71e-4，在优化前的 Forge 已存在。四组计时场景的半径全部一致。

257×511 和 720×1280 图像的 `same`、`valid` SSIM 均对照了原生 CUDA，Forge 梯度相对 L2 低于 2.83e-7。两种精确 KNN 的距离对 Warp 和原生 CUDA 最大绝对差均为 2.39e-7。[逐输出、逐梯度及阈值像素记录](../benchmarks/results/forge-optimization-rtx5090.json)

## 复现

从安装了当前源码及可选依赖的 Python 3.14 环境运行。Nsight 命令选取单个场景，普通计时可以重复传入 `--raster-case COUNT SIZE SCALE`。比较历史版本时，可将同一份 `dsl_microbench.py` 复制到旧工作树的 `benchmarks/` 中，从对应的工作树启动并设置 `PYTHONPATH` 指向该树。

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:GSWARP_WARP_BACKEND = "stable"
$cases = @("--raster-case",512,64,1,"--raster-case",4096,128,2,"--raster-case",16384,256,2,"--raster-case",256,512,1)
python benchmarks/dsl_microbench.py --dsl forge --repeats 31 @cases --output forge.json
python benchmarks/dsl_microbench.py --dsl warp --repeats 31 @cases --output warp.json
python benchmarks/dsl_accuracy.py --output accuracy.json
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o raster-forge python benchmarks/dsl_microbench.py --dsl forge --nsight
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_size_sum raster-forge.nsys-rep
ncu --profile-from-start off --kernel-name 'regex:^backward_c.*range_for' --launch-count 1 --section SpeedOfLight --section LaunchStats -o backward-forge python benchmarks/dsl_microbench.py --dsl forge --nsight
```
