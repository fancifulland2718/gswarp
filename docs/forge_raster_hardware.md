# Forge 光栅的硬件分流与 CUDA/Vulkan 耗时

在同一张 RTX 5090 上，四个快速迭代视图的 Vulkan 默认整步从 12.76–13.64 降到 9.10–9.26 ms/帧，Forge CUDA 为 2.02–2.07 ms/帧。两次独立进程中位数取平均，当前 Vulkan 耗时仍是 CUDA 的 4.49 倍。同一场景的 Radeon 核显主要受反向梯度原子累加限制。这两处耗时对应不同的改动。[各进程样本与逐项误差](../benchmarks/results/forge-raster-hardware.json)

## 实际设备选择

针对同一张 RTX 5090 的后续实验进一步对齐了 CPU 输入输出、共享存储、排序输入及 32-lane 遍历。[RTX 5090 CUDA/Vulkan 差距拆解](forge_gap_rtx5090.md)

| Forge 执行设备 | 运行时硬件信息 | 自动光栅路径 |
| --- | --- | --- |
| RTX 5090 CUDA | SM 120，170 个 SM，本机 Forge 编译目标为 `sm_120` | 32 个 lane 协作遍历一个像素，使用 ballot、shuffle |
| RTX 5090 Vulkan | 默认 subgroup 32，支持 compute subgroup basic/arithmetic 和原生存储缓冲 FP32 原子加 | 逐像素前反向 |
| Radeon(TM) Graphics Vulkan | 默认 subgroup 64，支持 compute subgroup basic/arithmetic，Forge 报告缺少原生存储缓冲 FP32 原子加 | 逐像素前向，subgroup 归并反向 |
| Ryzen 9 9950X CPU | x64 | 逐像素前反向 |

两块 Vulkan 设备均支持 1,024 个 invocation 的一维工作组。归并反向要求至少 256 个，以一个工作组覆盖同一张 16×16 tile。各 lane 按自身保存的最后贡献位置逆序重建透射率，对同一 Gaussian 的十个梯度分量分别做 subgroup 求和，由选出的 lane 写原子加。尾部 tile 的越界像素贡献零，仍参加集体运算。公式与逐像素实现共用，代码不依赖固定 subgroup 宽度。自动选择读取 Forge 当前程序公布的算术、基本运算、工作组上限和 FP32 原子能力。Khronos 分别定义支持的 stage、操作集和默认宽度。[Khronos Vulkan Subgroups](https://docs.vulkan.org/guide/latest/subgroups.html)

RTX 5090 的 Vulkan 排序阈值来自本卡的分桶测量。39,780 对时，打包键的主机排序路径为 3.99–4.35 ms，原生路径为 2.13–2.27 ms。已有深度顺序的 tile 键在这个规模用主机更快。在 109,082 对时，有序 tile 键的主机路径为 4.32–4.76 ms，原生路径为 3.46–3.57 ms。因此本卡从 32,768 个打包键或 98,304 个有序 tile 键开始尝试原生 radix。其他设备沿用 65,536 和 262,144 的阈值，实际选用设备 radix 还要求 provider 可用。这些阈值适用于当前 Torch 张量接口、键布局与本机软件版本。

## 同一输入的整步对照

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

把设备序号换成另一块卡重复运行。公共 API 用 `GSWARP_FORGE_RASTER=auto|pixel|subgroup` 和 `GSWARP_FORGE_VULKAN_IO=device|external` 可执行相同的对照。显式要求 subgroup 时会检查设备能力。Nsight SQLite 中取 NVTX 的 `gswarp.public_steps` 范围，只统计起止时间都落在该范围内的 `VULKAN_API` 记录。
