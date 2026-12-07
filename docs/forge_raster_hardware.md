# Forge 光栅的硬件分流与 CUDA/Vulkan 耗时

## RTX 5090 上的 Truck RGB 反向

在本机 30,000 步的 Truck 检查点上，Warp CUDA 默认使用 8×4 像素组处理没有深度和 alpha 上游梯度的标准光栅反向。每个 warp 用 ballot 和 popcount 计算有效 lane 数。1–4 个命中直接原子写回，更多命中先在组内归约。混合损失仍使用可计算深度和 alpha 导数的通用 kernel。[来源分支实现](https://github.com/fancifulland2718/gswarp/commit/31438b0420ef818e34704f1074b9ba260664da8f)

Forge CUDA 端保留 warp32 前向，在 RTX 5090 关闭深度通道、负载类别为 `(4096, 131072, 256)` 或 `(4096, 262144, 256)` 时自动选择 subgroup 反向。三个数分别是 tile 数、Gaussian 数和每 tile 平均配对数向上取整到二的幂。选择复用分桶已有的数量，没有增加回读。原始窗口和空间分散对照均实际记录了自动选中的前向和反向。[路由与测量脚本](../benchmarks/truck_rgb_adjoint.py)

| 稠密窗口 | Warp 通用 → RGB 专用 | Forge warp32 → 强制 subgroup | Forge warp32 → 自动路由 |
|---|---:|---:|---:|
| 000012，132,549 点 | 17.2%–17.3% | 9.4%–12.6% | 6.7%–10.0% |
| 000137，112,165 点 | 18.6%–20.6% | 19.0%–22.4% | 20.0%–23.2% |

表内为两个独立进程各自的步时降幅。每个实现、每张图、每个进程计时 8 块 × 12 步，每块预热一次，块首尾同步，以块平均墙钟耗时的中位数计算。第二进程反转相机与实现顺序，每个进程内还逐块交替正序和反序。GPU 为 RTX 5090，Python 3.14.3、Warp 1.12.1、Torch 2.11.0+cu130；Forge 使用本机 CPython 3.14 构建。完整光度步包括公开光栅前向、RGB clamp、0.8 L1 + 0.2 (1 − fused SSIM) 以及位置、屏幕位置、SH3、尺度、旋转和透明度六类梯度。模型固定，图片已驻留 GPU，计时边界在优化器更新之前。[稠密窗口正序](../benchmarks/results/truck-rgb-adjoint-5090-a.json) · [反序](../benchmarks/results/truck-rgb-adjoint-5090-b.json)

相机与来源分支相同，979×546 画布上从 (384, 192) 截取 192×160 损失窗口。本机使用 `bench30k_truck_cuda` 的 2,130,855 点模型，PLY 摘要见结果。每 65,536 点投影分桶，取 Warp 和 Forge 窗口引用的点集并集，在裁减前后对各自每个 tile 的原始 ID 列表排序后逐项比较。两种 DSL 在 000012 的窗口引用总数相差 1，两个实现均完整保留自己的引用。数值核对以各自 DSL 的通用反向为对照。切换反向时，两个窗口的 RGB 与损失逐值相同，六类梯度中最大的相对 L1 误差出现在旋转，Warp 为 2.05×10⁻⁴，Forge 自动路由为 3.21×10⁻⁴，Forge 基线重复运行为 3.22×10⁻⁴。

为检查这两类负载能否推广到整图，按每个 Gaussian 的 tile 引用数从同一检查点等量抽样，把监督范围扩至整个画面。相同点数下，Forge 的总配对数相差至多 2，自动路由完整步时下降 37.2%–44.6%。整图的 Forge 自动路由与基线相比，最大的逐张量相对 L1 为 1.25×10⁻³，基线重复运行为 8.54×10⁻⁴，均来自旋转梯度。[分散点云正序](../benchmarks/results/truck-distributed-adjoint-5090-a.json) · [反序](../benchmarks/results/truck-distributed-adjoint-5090-b.json)

复现时传入包含 `cameras.json` 和 `point_cloud/iteration_30000/point_cloud.ply` 的模型目录及 Truck 原始图像目录。第二轮加 `--reverse`，分散对照的两轮均加 `--distributed`。

```text
python benchmarks/truck_rgb_adjoint.py CHECKPOINT IMAGES --output truck-window.json
```

## 光栅前向与训练同步

RTX 5090 上，65,536 点、800×800 的 Chair 训练视图现在用一个 256 线程工作组处理一个 16×16 tile。工作组按深度顺序把最多 256 个 Gaussian 的位置、形状、透明度、颜色及可选深度装入 10 KiB 共享内存，每个像素独立执行原有的合成和提前终止。边缘像素和已终止的像素仍参与协作装载。块内在载荷就绪和复用前各设一道屏障，前向选择只使用已经可见的负载数。CUDA 和 Vulkan 共用此 DSL。[实现](../gswarp/_internal/backends/forge/tiles_shared.py)

在同一恢复步 32 的 Nsight Systems 捕获中，CUDA 光栅前向从 1.170 ms 降到 0.172–0.188 ms，Warp CUDA 为 0.189 ms。Nsight Compute 单独重放时，前向从 1.31 ms 降到 0.206 ms。L1TEX 全局读取 sector 从 390,697,448 降至 3,410,011，已执行指令从 954,127,283 降至 101,899,104，驱动报告的寄存器数两次都是 72/线程。sector 是这个层级的访问计数，DRAM 流量需另测。[原始计数与测试结果](../benchmarks/results/forge-forward-5090.json)

用 Python 3.14.3 在同一张 RTX 5090 上从相同的 40,000 步模型和 Adam 状态继续训练 1,000 步。100 个训练视角、batch 1，训练前后各评估 200 张留出图。下表使用相同的新训练器，独立进程各两次，第二轮反序。`device` 固定原前向，`auto` 按负载选择前向，反向选择与分桶相同。热步是第 6–1,000 步相邻 Torch CUDA 流事件的时间间隔，包含提交间隙。训练窗口用主机墙钟测至全部损失回传，完整进程还包括启动、数据与检查点加载、两轮评估及保存。

| 后端、前向 | 热步 ms | 训练窗口 s | 完整进程 s |
| --- | ---: | ---: | ---: |
| Forge CUDA，device | 3.49–3.50 | 3.88–3.89 | 13.59–13.95 |
| Forge CUDA，auto | 2.95–2.99 | 3.50–3.68 | 13.21–13.49 |
| Forge Vulkan，device | 4.12–4.16 | 4.51–4.63 | 15.76–16.20 |
| Forge Vulkan，auto | 4.16–4.17 | 4.59–4.77 | 15.73–16.20 |
| Warp CUDA | 2.72–2.84 | 4.67–4.77 | 13.80–14.30 |

单独在各阶段两端同步，取 16 个完整更新的中位数。CUDA 的光栅前向为 1.276 → 0.338 ms，Vulkan 为 0.887 → 0.503 ms，Warp 为 0.265 ms。两种 Forge 后端在 100 个不同训练视角都命中了共享前向。Vulkan 用共享前向时，整个反向仍需 2.39 ms，分桶 1.07 ms，Adam 0.96 ms。Vulkan 的前向改善在完整训练中没有显示出稳定的净收益。显式每步等待的诊断中，它的热步从 4.92–4.94 升至 5.08–5.18 ms。相同机器复跑上一提交 `33b4477` 的原训练器，完整进程分别为 CUDA 14.53–14.65 s、Vulkan 16.76–17.04 s。旧训练器每步等待，两代训练器的热步口径不同。

CUDA 分桶通常一次回读两个 int64，确定覆盖记录和配对长度，默认尝试每点两个记录、最多 8 MiB 的临时空间。容量不足时用已经算出的偏移按需扩容，再读取精确配对数。样本训练步在 `stage.binning` 中从两次各 8 字节回读变成一次 16 字节。训练循环把损失在设备上分块收集，训练窗口末尾才回传。流事件按块回收，`--fence-steps` 可独立测量每次更新的完成耗时。共享 Vulkan 训练保留跨 API 信号量与容量检查。该步新旧路径均记录了 12 次 Vulkan 队列提交和 3 次 fence 等待。

固定模型，在 160、320、512、800 四种宽度和 4,096、65,536 两档点数各测 16 个相同视角。同后端的自动与原前向在全部样本上 RGB 和 L1 的最大绝对差均为 0。五组梯度最大相对 L2 为 CUDA 3.81e-4、Vulkan 2.21e-4。24 次完整续训的最终留出 PSNR 为 29.64358–29.64378 dB。边界回归另检查多批候选、空区间、提前终止、非整 tile、深度与 Flow 的贡献者 ID、权重和偏移。

默认仅在这张卡已测的负载类别自动切换。160×160、65,536 点的 CUDA 驻留前向用原 warp32 为 0.248 ms，共享前向为 0.629 ms，故保留 warp32。单独指定 `GSWARP_FORGE_FORWARD=device|shared|pixel` 可以固定前向。`GSWARP_FORGE_RASTER` 的原有显式配置继续固定其算法组合。运行报告的 `last_raster_selection.forward` 和 `forward_workload` 给出最近实际选择的前向和输入，尚未观察配对数的视图可直接采用设备默认值。

```powershell
python benchmarks/forge_training_routes.py $scene $checkpoint --arch cuda --forward-only --output forward-cuda.json
python benchmarks/forge_training_routes.py $scene $checkpoint --arch vulkan --forward-only --output forward-vulkan.json
$env:GSWARP_FORGE_FORWARD = 'auto'
python examples/fit_multiview.py $scene $output --backend forge-vulkan-cuda --width 800 --batch 1 --train-views 100 --test-views 200 --points 262144 --seed-cap 65536 --seed 64 --resume $checkpoint --steps 1000
```

## 前一轮 Chair 反向优化

该轮固定前向和训练数据。Chair 800×800 的热训练步从 CUDA 6.05–6.06 ms 降至 3.93–3.94 ms，从 Vulkan 6.61–6.71 ms 降至 4.82–4.85 ms。[各阶段与负载对照](../benchmarks/results/forge-raster-routing-5090.json)

Python 3.14.3，同一张 RTX 5090，Forge CUDA 或 Vulkan 负责渲染，Torch CUDA 计算损失并更新 Adam。Warp CUDA 使用 stable 实现。每个配置在两个独立进程中从第 40,000 步的相同模型与 Adam 状态继续训练 1,000 步。固定 65,536 点、100 个训练视图、每步一张图，训练前后各评估全部 200 张留出图。第二轮反序，共用磁盘缓存。热步取第 6–1,000 步的中位数，累计包含全部更新，完整进程从启动到写完模型、预览和指标并退出。正式计时均关闭 profiler。

| 实现 | 热训练步 ms | 累计更新 s | 完整进程 s |
| --- | ---: | ---: | ---: |
| Forge CUDA 固定 warp32 | 6.05–6.06 | 6.68–6.69 | 17.11–17.13 |
| Forge CUDA 自动 | 3.93–3.94 | 4.49–4.53 | 14.91–15.14 |
| Forge Vulkan 固定逐像素 | 6.61–6.71 | 7.34–7.45 | 19.18–19.27 |
| Forge Vulkan 自动 | 4.82–4.85 | 5.53–5.55 | 17.41–17.48 |
| Warp CUDA | 3.12–3.13 | 5.16–5.21 | 14.62–14.70 |

归并反向把同一个 Gaussian 的梯度先在子组内求和，再由一个 lane 写回。默认选择保留各后端自己的前向。选择器直接使用分桶已有的有效配对数，对 tile 数、点数及平均每 tile 配对数分别向上取二次幂。四组实测组合启用归并，其他组合或尚无有效计数的视图沿用设备原有规则。训练时无需为选择额外回读或试跑。运行后可用 `gswarp.get_runtime_tuning_report()["last_raster_selection"]` 检查实际负载、候选及选择原因。调用者可用 `GSWARP_FORGE_RASTER` 显式选取实现。

在支持原生 FP32 原子加和计算子组算术的 Vulkan 设备上，设置 `GSWARP_FORGE_RASTER=subgroup_vote` 可以试验按命中数写回梯度，前向仍按负载选择。每组 1–4 个有效像素直接写回，5 个及以上先在组内归约。为单独比较反向，给 `subgroup` 和 `subgroup_vote` 显式设置相同的前向，例如 `GSWARP_FORGE_FORWARD=shared`。

RTX 5090 上从 Truck 第 5,000 步恢复四次，每次以相同相机顺序训练 101 步，包含第 5,100 步的增密。正序对照中第 5,006–5,099 步为 15.77 → 15.18 ms，反序对照为 15.65 → 19.58 ms。实际路由逐步核对；`auto` 沿用原选择。固定同一相机时 RGB 和半径逐元素相同，七组梯度的最大相对 L2 差为 1.21×10⁻⁵。[训练窗口和逐项梯度](../benchmarks/results/forge-truck-vulkan-vote-5090.json)

固定检查点，在 160、320、512、800 四种宽度和 4,096、65,536 两档点数各测 16 个视图。两个后端在 160、320 的全部样本沿用原路径，在 512、800 的全部样本选择归并。以 65,536 点为例，160 时 CUDA 强制归并为 3.52–3.56 ms，固定 warp32 为 2.27–2.29 ms。512 时归并为 2.47–2.50 ms，warp32 为 3.09–3.10 ms。此处测渲染、L1 和五组梯度，不含 Adam。512 的稀疏 CUDA 样本两者很接近。跨卡与其他负载需要单独测量。

独立在第 17–32 个更新的阶段两端同步，取各阶段完成耗时的中位数。Vulkan 通过共享缓冲训练入口消费结果。同步改变提交节奏，各列用来定位耗时，端到端结果以表中完整进程为准。

| 阶段 ms | CUDA warp32 | CUDA 自动 | Vulkan 逐像素 | Vulkan 自动 | Warp CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 投影预处理 | 0.19 | 0.19 | 0.32 | 0.36 | 0.28 |
| 分桶 | 0.76 | 0.74 | 1.00 | 1.05 | 0.71 |
| 光栅前向 | 1.24 | 1.26 | 0.87 | 0.85 | 0.29 |
| 整个反向 | 3.31 | 1.40 | 4.09 | 2.24 | 1.44 |
| Adam | 0.72 | 0.69 | 0.98 | 0.97 | 0.99 |

在相同恢复步 32 单独采集 CUDA。Nsight Systems 记录光栅反向从 2.77 ms 降至 0.81 ms，前向为 1.18 和 1.16 ms。Nsight Compute 的 kernel replay 中，反向的 L1TEX global ATOM sectors 从 171,232,407 降至 9,357,160，RED sectors 两次均为 0，每调度器可发射的 warp 从 0.11 升至 0.59。另在 Forge `19006a9e1` 请求全局 `gpu_max_reg=64`，固定 warp32 的前／反向实际寄存器由 72／92 变为 64／64，GPU 耗时由 1.18／2.77 ms 变为 1.30／3.38 ms。本轮训练使用默认无上限配置。

十次续训的最终留出 PSNR 为 29.64359–29.64379 dB。在 800×800、65,536 点的 16 个固定视角上，同后端自动与固定路径的 RGB、L1 完全一致，五组梯度的最大相对 L2 为 CUDA 6.29e-4、Vulkan 3.37e-4。与 Warp 对照时，CUDA／Vulkan 的最大 RGB 绝对差为 0.00790／0.00322，逐张逐参数组的最大梯度相对 L2 为 1.00%／0.89%。另开两个 CUDA 快速数学诊断进程，在排序前用哨兵逐槽核对点 ID 与所属前缀区间。固定反向和自动反向各 1,400 帧，分别通过 365,717,900 和 365,718,917 个配对。

在已选择目标 Vulkan 物理设备的 Python 环境中，可用同一份检查点复现。将 `$scene`、`$checkpoint` 和 `$output` 指向 Chair 数据、40,000 步检查点及新的输出目录。固定对照在调用训练器前分别设 `GSWARP_FORGE_RASTER=warp32`（CUDA）或 `pixel`（Vulkan）。自动配置使用 `auto`。

```powershell
python benchmarks/forge_training_routes.py $scene $checkpoint --arch cuda --output routes-cuda.json
python benchmarks/forge_training_routes.py $scene $checkpoint --arch vulkan --output routes-vulkan.json
python examples/fit_multiview.py $scene $output --width 800 --batch 1 --train-views 100 --test-views 200 --points 262144 --seed-cap 65536 --seed 64 --resume $checkpoint --steps 1000 --backend forge-cuda
```

## 实际设备选择

针对同一张 RTX 5090 的后续实验进一步对齐了 CPU 输入输出、共享存储、排序输入及 32-lane 遍历。[RTX 5090 CUDA/Vulkan 差距拆解](forge_gap_rtx5090.md)

| Forge 执行设备 | 运行时硬件信息 | 默认光栅路径 |
| --- | --- | --- |
| RTX 5090 CUDA | SM 120，170 个 SM，本机 Forge 编译目标为 `sm_120` | 前向按负载选 warp32、共享 tile 或逐像素，反向选 warp32 或子组归并 |
| RTX 5090 Vulkan | 默认 subgroup 32，支持 compute subgroup basic/arithmetic 和原生存储缓冲 FP32 原子加 | 前向按负载选逐像素或共享 tile，反向选逐像素或子组归并 |
| Radeon(TM) Graphics Vulkan | 默认 subgroup 64，支持 compute subgroup basic/arithmetic，Forge 报告缺少原生存储缓冲 FP32 原子加 | 逐像素前向，subgroup 归并反向 |
| Ryzen 9 9950X CPU | x64 | 逐像素前反向 |

两块 Vulkan 设备均支持 1,024 个 invocation 的一维工作组。归并反向要求至少 256 个，以一个工作组覆盖同一张 16×16 tile。各 lane 按自身保存的最后贡献位置逆序重建透射率，对同一 Gaussian 的十个梯度分量分别做 subgroup 求和，由选出的 lane 写原子加。尾部 tile 的越界像素贡献零，仍参加集体运算。公式与逐像素实现共用，代码不依赖固定 subgroup 宽度。自动选择读取 Forge 当前程序公布的算术、基本运算、工作组上限和 FP32 原子能力。Khronos 分别定义支持的 stage、操作集和默认宽度。[Khronos Vulkan Subgroups](https://docs.vulkan.org/guide/latest/subgroups.html)

RTX 5090 的 Vulkan 排序阈值来自本卡的分桶测量。39,780 对时，打包键的主机排序路径为 3.99–4.35 ms，原生路径为 2.13–2.27 ms。已有深度顺序的 tile 键在这个规模用主机更快。在 109,082 对时，有序 tile 键的主机路径为 4.32–4.76 ms，原生路径为 3.46–3.57 ms。因此本卡从 32,768 个打包键或 98,304 个有序 tile 键开始尝试原生 radix。其他设备沿用 65,536 和 262,144 的阈值，实际选用设备 radix 还要求 provider 可用。这些阈值适用于当前 Torch 张量接口、键布局与本机软件版本。

## 早期 192×192 公共接口对照

使用 Python 3.14.3、Torch 2.11.0+cu130、Forge 0.7.1 build 2。每组 8,192 个 Gaussian、192×192 图像，四个视图的配对数依次为 14,424、39,780、20,945、92,610。每个样本测四帧的公共前向和损失反向，序列末尾同步。每次进程取 9 个样本的中位数。两个 Vulkan 设备均按旧、新、新、旧的顺序单独启动进程，旧版为 `3f07dbe`。CUDA 另做两次正、反 provider 顺序测量。单位为 ms/帧，每格给出两个进程的中位数范围。

| 设备 | 旧版默认 | 当前默认 | 旧版复用 native 排序工作区 | 当前复用 native 排序工作区 |
| --- | ---: | ---: | ---: | ---: |
| RTX 5090 CUDA | — | 2.02–2.07 | — | 2.40–2.62 |
| RTX 5090 Vulkan | 12.76–13.64 | 9.10–9.26 | 11.28–11.33 | 8.17–8.88 |
| Radeon 核显 Vulkan | 82.55–104.72 | 21.14–34.46 | 81.97–104.31 | 20.04–21.65 |

## 差距在哪里

另固定第二个视图，比较输入已经放在设备上的渲染 kernel 和公共接口。驻留计时每个样本提交同一 kernel 八次、同步一次，包含 CPU 提交成本。反向累加目标在每个样本开始前清零并同步。公共整步单独测量，预热后每个样本连续运行四帧。下表为七个样本的中位数，单位 ms。

| 固定视图 | 驻留光栅前向 | 驻留光栅反向 | 公共整步 |
| --- | ---: | ---: | ---: |
| RTX 5090 CUDA，逐像素 | 0.174 | 0.398 | 1.58 |
| RTX 5090 CUDA，自动 warp32 | 0.178 | 0.267 | 2.21 |
| RTX 5090 Vulkan，逐像素，external 缓冲 | 0.302 | 0.434 | 11.88 |
| RTX 5090 Vulkan，逐像素，设备缓冲 | 0.293 | 0.434 | 8.84 |
| RTX 5090 Vulkan，强制 subgroup，设备缓冲 | 0.294 | 0.472 | 8.56 |
| Radeon Vulkan，逐像素，external 缓冲 | 3.698 | 89.071 | 106.74 |
| Radeon Vulkan，subgroup，external 缓冲 | 4.083 | 13.137 | 29.22 |
| Radeon Vulkan，自动 subgroup，设备缓冲 | 2.587 | 9.664 | 26.73 |

RTX 的两种 API 跑相同逐像素反向，只相差约 0.04 ms。公开 CUDA 接口可直接借用 CUDA Torch 张量。公开 Vulkan 接口接收 CPU Torch 张量，前向要向 Torch 交付投影和图像，分桶要读取动态配对数，反向要返回可见梯度。新实现以设备本地内存承接输出，按阶段批量回读，并将光栅、投影、协方差和 SH 反向之间的中间梯度留在 Vulkan。独立地在各阶段两端同步时，RTX Vulkan 的投影、分桶、渲染和完整反向分别为 1.36、2.16、2.00、3.23 ms，CUDA 自动路径为 0.30、0.85、0.32、0.53 ms。阶段计时会改变提交节奏，和整步分别解读。

Nsight Systems 2026.1.2 单独追踪 RTX Vulkan 的相同 12 帧，固定逐像素实现及自动排序，仅切换缓冲方式。external 到设备缓冲使 `vkQueueSubmit` 从 171 降至 128 次，`vkWaitForFences` 从 171 降至 121 次，等待调用的累计 CPU 时间从 37.59 降至 26.88 ms。当前仍有约 10 次等待/帧。主机分桶、前向状态的公开张量和返回梯度仍有跨边界成本。这份 API trace 能定位同步次数及等待时间，单独归因到实际 DMA 还需要逐传输测量。

## 正确性与复现

两块 Vulkan 设备分别对 stable Warp CUDA 验证了 12 个算子用例，覆盖 Standard、Generated、Mip、Flow、surfel、SSIM 和精确 KNN。3DGS 浮点前向最大绝对误差为 3.82e-6，输入梯度最大相对 L2 误差为 8.04e-7。所有整数输出完全一致。固定视图及 63×63 边缘 tile 另对同设备逐像素 external 路径逐元素检查。数据文件包含每个输出的误差与每个性能样本。

在仓库根目录选择设备，`TI_VISIBLE_DEVICE` 对应本机 Vulkan 枚举序号。一个 Python 进程使用一个 Forge 架构。在调用 gswarp 或初始化 Forge 后，`gswarp.get_runtime_tuning_report()` 会列出已选光栅实现。Vulkan 还报告物理设备标识、subgroup 宽度、原子能力、原生排序可用性、阈值与输出存储模式。CUDA 报告物理设备与实际编译目标。

```powershell
$env:GSWARP_DSL = 'forge'
$env:TI_VISIBLE_DEVICE = '1'
python benchmarks/forge_raster_hardware.py --arch vulkan --mode auto --io device --output vk.json
python benchmarks/forge_raster_hardware.py --arch vulkan --mode pixel --io external --output external.json
python benchmarks/forge_raster_hardware.py --arch cuda --mode pixel --output cuda.json
python benchmarks/forge_dynamic_binning.py --arch vulkan --sort warp_radix --providers ordinary native --repeats 9 --output views.json
python benchmarks/dsl_devices.py --devices warp-cuda forge-vulkan --repeats 2 --output parity.json
nsys profile --trace=vulkan,nvtx --sample=none --cpuctxsw=none -o queue python benchmarks/forge_raster_hardware.py --arch vulkan --mode pixel --io device --samples 3 --nvtx --output trace.json
```

把设备序号换成另一块卡重复运行。公共 API 用 `GSWARP_FORGE_RASTER=auto|pixel|warp32|subgroup|subgroup_vote` 和 `GSWARP_FORGE_VULKAN_IO=device|external` 可执行相同的对照。显式要求 subgroup 时会检查设备能力。Nsight SQLite 中取 NVTX 的 `gswarp.public_steps` 范围，只统计起止时间都落在该范围内的 `VULKAN_API` 记录。


## 长 tile 的分段反向实验

在 Truck 第 5,000 步的 Forge CUDA RGB 反向中，对至少有 1,024 个候选的 tile，每 32 个 splat 保存一次前向 RGB 与透射率，由一个 warp 负责一段。固定相机有 452 个长 tile，实际分派 22,696 段。96 MiB 预算下，Torch 固定相机峰值增加 96.20 MiB。减至 4 MiB 时有 25 个 tile 入选，427 个走原有反向。两个预算的 RGB 和半径均逐元素一致，梯度最大相对 L2 差为 8.88×10⁻⁶。[分段算法来源](https://humansensinglab.github.io/taming-3dgs/docs/paper_lite.pdf)

固定相机的反向从 2.042 降至 1.881 ms，前向从 0.593 升至 0.767 ms，布局另耗 0.008 ms。真实 101 步续训的两组常态对照为 9.01 → 9.19 ms 和 9.07 → 9.31 ms。保留原有 CUDA 生产路由。[窗口、显存与核计时](../benchmarks/results/forge-truck-segmented-adjoint-5090.json)
