# Binning 精确计数回读与原生 CUDA 3DGS 对照

**保留精确计数回读。** 在 RTX 4060 Laptop 上，300K 粒子、中等重叠时，单独运行 gswarp 前向，Host 在 `.item()` 中耗时 49–54 µs。让上一轮 backward 留在同一条流上，这一行变为 7.06–7.20 ms。用固定输入的精确计数跳过回读，连续前反向每步只缩短 0.35–0.47 ms。新版 Warp 的 scan 临时区接口确实消除了分配调用，提前向 pinned 主存拷贝也改变了提交顺序，两者都没有给连续训练步带来可重复的收益。

## 与哪一个 CUDA 实现比较

直接参照 Graphdeco 官方 `gaussian-splatting` 的 `54c035f` 及其 CUDA Rasterizer 子模块 `9c5c202`。从本机源码为 sm_89 重新编译，核对实际加载的扩展路径和 SHA-256。CUDA 计算源码与该 revision 一致，本地 setup 追加了 Windows 编译器兼容参数。CUDA 与 gswarp 共用 CPython 3.11.15、Torch 2.7.0+cu126、驱动 610.62 和同一张卡。原生扩展使用 NVCC 12.6.77，gswarp 主测 Warp 1.20.0 默认 wheel。1.12 只作版本内对照。[Graphdeco 上层仓库](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) · [CUDA forward 源码](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0/cuda_rasterizer/rasterizer_impl.cu#L280-L319)

复用 800×800、SH3、FP32 的固定种子输入。65,536 点取同一批张量的前缀，300K 三档仅将粒子尺度乘以 1、5、12。两边都用公开 autograd 前向，反向都对同一个 RGB 上游梯度求导。原生路径仍产生 inverse depth，gswarp 仍产生加权深度和 metadata，这些附加输出未进 loss。下面是各自原实现的成本，包含其覆盖筛选、排序和输出契约。

| 粒子 / 尺度 | 可见粒子 | CUDA / gswarp 引用数 | CUDA / gswarp 前向 ms | CUDA / gswarp 反向 ms |
|---|---:|---:|---:|---:|
| 65,536 / ×5 | 7,964 | 182,729 / 128,935 | 0.874 / 2.148 | 9.098 / 5.056 |
| 300K / ×1 | 36,842 | 117,039 / 98,028 | 0.820 / 2.568 | 3.559 / 6.049 |
| 300K / ×5 | 36,842 | 843,002 / 595,028 | 1.457 / 3.362 | 12.069 / 8.537 |
| 300K / ×12 | 36,842 | 3,749,099 / 2,466,304 | 5.030 / 4.074 | 20.770 / 10.897 |

表中 gswarp 采用默认 stable 两阶段排序。每个进程预热 10 次、记录 30 次，表中取两个独立进程 event 中位数的均值，前后边界各排空一次。原生 CUDA 按几何半径展开 tile 并排序 packed key。gswarp 默认将几何矩形裁到含像素余量的 SnugBox，再做深度排序与稳定 tile 排序。四组的 radii 逐项相等，RGB 相对 L1 误差最高 9.56e-7，最大单元素绝对差 0.00111，六类输入梯度中最高相对 L1 误差 5.21e-5。最密输入下 gswarp 前向反超时，它也少处理了约 128 万条引用。跨实现的总差额不能全部记到同步或 Warp 版本上。[逐轮 Host、event、误差与计数](binning_readback_evidence.json)

## Host 等什么，GPU 在哪里空下来

两条路径都是先 inclusive scan，再回读最后一个 offset 的 4 字节，取到精确 count 后才发射后续工作。CUDA 使用同步 `cudaMemcpy`。gswarp 的默认路径在 scan 之前还有一次对所有粒子的深度排序，在读回前已经穿插了分配 ranges 和准备 Warp 描述符的工作。3 月 16 日的内部 `binning_optimization_session_2026-03-16.md` 第 325、332 行提出用高水位缓存或推迟取值缩短关键路径。这一轮分别测量了 CPU 等待、复制完成后的 GPU 空档和实际吞吐。

**无 profiler 的 Host 墙钟**。gswarp 在标量调用两侧读取高精度时钟，两轮各 50 次排空或 40 次连续迭代。CUDA 在单独的诊断构建中仅用 `steady_clock` 包住同一条 `cudaMemcpy`，每种情况 50 次。性能主表使用未加探针的 CUDA 二进制。

| 工作负载 | CUDA 排空后 µs | gswarp 排空后 µs，两轮 | CUDA 连续前反向 ms | gswarp 连续前反向 ms，两轮 |
|---|---:|---:|---:|---:|
| 65,536 / ×5 | 53 | 38 / 39 | 8.23 | 3.46 / 4.09 |
| 300K / ×1 | 199 | 68 / 141 | 2.72 | — |
| 300K / ×5 | 203 | 49 / 54 | 12.27 | 7.06 / 7.20 |
| 300K / ×12 | 222 | 56 / 54 | 24.57 | 10.02 / 10.37 |

**Nsight Systems 同流时间线**。每组另取 15 个热前向；按 Host 提交的 correlation ID 匹配同一进程、CUDA context 和 stream 的 GPU 记录。空档从 GPU 上 D2H 结束量到 duplicate kernel 开始，并扣除区间中同流的 kernel、memcpy、memset。各列独立取中位数。单位 µs。其他进程或 stream 可以使用 GPU，因此这里的空档只描述这条执行流。开启 CUDA tracing 会显著改变 Windows WDDM 的提交和等待，日常调用耗时采用上表的无 profiler 数值。

| 输入与进入前向时的队列 | 实现 | Host 回读范围 | Host 等待中同流 GPU 忙碌 | 其中本前向之前已提交 | scan kernel 合计 | 4 B D2H | 复制后至 duplicate 的同流空档 |
|---|---|---:|---:|---:|---:|---:|---:|
| 65,536 / ×5，排空 | CUDA / gswarp | 89 / 68 | 50 / 1 | 0 / 0 | 4 / 5 | 1 / 1 | 39 / 122 |
| 300K / ×1，排空 | CUDA / gswarp | 246 / 288 | 210 / 217 | 0 / 0 | 7 / 7 | 1 / 1 | 25 / 88 |
| 300K / ×5，排空 | CUDA / gswarp | 236 / 407 | 209 / 334 | 0 / 0 | 7 / 8 | 1 / 1 | 27 / 91 |
| 300K / ×12，排空 | CUDA / gswarp | 208 / 468 | 176 / 380 | 0 / 0 | 6 / 8 | 1 / 1 | 29 / 115 |
| 300K / ×5，上一轮 backward 已入队 | CUDA / gswarp | 14,476 / 10,174 | 14,244 / 9,886 | 13,887 / 9,086 | 7 / 7 | 1 / 1 | 103 / 241 |

中等重叠、排空时，gswarp 从 Host 读回返回到提交 duplicate 的中位数为 56.5 µs，CUDA 为 4.7 µs。这解释了一部分复制后空档。连续运行时，在 gswarp 约 9.89 ms 的同流忙碌中，有 9.09 ms 的工作是在当前前向入口以前提交的。CPU 在计数处追上了这条队列，GPU 仍在执行前序工作。复测 1.12 的相同排空用例，正常 Host 读回为 60.5 µs，时间线上的复制后空档为 95.5 µs；升级到 1.20 没有消除这个边界。

## 哪些改动值得进入执行路径

- **Warp 1.20 的 scan 临时区。** 调用 `array_scan_temp_storage_size`，在同流保留 2,047 B 工作区并传给 `array_scan(..., temp_storage=...)`。在 300K 的 CUDA API trace 中，每帧一对异步分配与释放确实消失。中等重叠时 scan 约 8.0 → 7.1 µs，复制后空档约 91 → 88 µs。工作区解决了分配问题，排序长度仍取决于 CPU 上的 count。[上游 scan 接口](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/utils.py)
- **提前提交 pinned 拷贝。** scan 后立即把最后一个 offset 异步复制到可复用 pinned 标量并记录 event，在原取值处才等待。中等重叠时，D2H 后约 26 µs 就有 GPU 活动，但到 duplicate 仍需约 82 µs，其中约 81 µs 同流空闲。先启动的是准备工作；提前取数没有让依赖引用列表的 kernel 同样提前。
- **对连续前反向的实际影响。** 以 stable、scan scratch、提前拷贝的六种排列各跑一组，在同一进程、相同输入上轮换。每块预热 6 次、测量 24 次，计整段墙钟并在最后同步。300K / ×5 的三种每步耗时中位数依次为 **10.522、10.595、10.574 ms**，×12 为 **13.948、14.006、13.944 ms**。与 stable 的配对差值方向随顺序变化。两个可实施选项均留在 benchmark 内。候选与 stable 的独立数值检查中，颜色和 radii 逐项相同，梯度最大绝对差 5.59e-9。
- **诊断完全消除依赖的价值。** 对冻结的合成输入先用真实前向取一次正确计数，只在该实验中直接提供这个整数。仍执行 scan、duplicate、sort、render 和 backward。300K / ×5 连续步从 11.300 / 10.942 降至 10.828 / 10.595 ms；65,536 / ×5 从 6.411 / 5.998 降至 5.744 / 5.703 ms。300K / ×12 为 14.161 / 14.084 → 14.280 / 14.148 ms。可消除的端到端时间取决于流水重叠及后续工作，远小于最显眼的 Host 等待值。

**本次保留现有运行时。** Warp 1.20 的公开 radix sort 接受 Host 整数 count。条件 CUDA Graph 可以选择已构建的分支，现有基数排序调用仍要为各分支确定长度。高水位只保证已分配容量，未来视角可能超出容量，也可能有更短的有效前缀。用容量代替长度还需要处理多余槽的键、范围识别、溢出重试和每个活跃图私有的 point list。现有数据支持继续使用已有的可选限位排序；这次没有证据为回读单独增加新的产品开关。若未来有支持设备端有效长度的排序原语，65K 或中等重叠的连续前反向是优先重测区间。[先前的排序实验](warp_optional_paths.md)

## 复现

从 gswarp 仓库根目录启动。将 `CUDA_PACKAGE_ROOT` 替换为用当前 Torch / Python 编译的官方扩展包的**父目录**。脚本核对二进制加载位置，避免导入另一个同名 fork。两组样本使用同一 FP32 输入、相机与梯度边界。以下命令可复现公开性能、数值对照、Host 计时和同流时间线。

```text
python benchmarks/binning_readback.py --engine cuda --cuda-package-root CUDA_PACKAGE_ROOT --scale 5 --save cuda.pt --output cuda.json
python benchmarks/binning_readback.py --engine stable --scale 5 --compare cuda.pt --output gswarp.json
python benchmarks/binning_readback.py --engine stable --queued --host-probe --scale 5 --output host.json
nsys profile --trace=cuda,nvtx --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop -o stable python benchmarks/binning_readback.py --engine stable --scale 5 --trace --repeats 15 --output traced.json
nsys export --type=sqlite --output stable.sqlite stable.nsys-rep
python benchmarks/analyze_binning_readback.py stable.sqlite --output timeline.json
```

用 `--engine scratch`、`early`、`fixed-count` 运行相同诊断。后两项使用相同的 32 位安全固定输入；这些样本不会触发超大上界时的 int64 防溢出归约。CUDA 的无 profiler 局部计时使用单独构建的 `gswarp_last_count_copy_us` 探针，原始追踪包附有该处改动。全部实验均在单卡默认流上完成，连续步覆盖 Rasterizer 前反向；真实训练还会提交 SSIM、优化器等工作，不能从这一合成循环推出整场训练耗时。
