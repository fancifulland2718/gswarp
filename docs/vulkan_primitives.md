# Vulkan 分桶、排序与前缀和

本轮在同一台 Windows 主机对照 AMD 核显和 NVIDIA 独显。上版 gswarp 为 `bf4c6b7`，环境为 Python 3.14.3、Torch 2.11.0+cu130、NumPy 2.4.4、Warp 1.12.1、Taichi-Forge 0.7.1 build 2（`b9dafb2a`）。计时使用 CPU Torch 张量，Vulkan 光栅整步包含传输和颜色损失反向。[逐项测量](../benchmarks/results/vulkan-primitives.json)

## 执行路径

普通 Forge CUDA 与 Vulkan 分桶在设备支持时默认使用原生基数排序，小视图也走这条路径。下表的配对数适用于 Vulkan 无工作区的显式 `GSWARP_FORGE_VULKAN_SORT=auto` 阈值策略。在该策略下，RTX 5090 从 32,768 个打包键或 98,304 个有序 tile 键开始选择原生 radix。[分流依据与复现方法](forge_raster_hardware.md)

| 操作 | 当前实现及选择条件 |
| --- | --- |
| `torch`、`warp_radix` 等打包键配置 | 键为 64 位（高位 tile ID，低位深度位模式），payload 为 32 位点 ID。Vulkan 配对数达到 65,536 且 Forge radix 可用时，由同一发射 kernel 直接写入设备数组，原生稳定排序后导出区间和 ID。主机路径使用 Torch 稳定排序。配置名沿用 gswarp 的分桶策略。 |
| `warp_depth_stable_tile` | 先按深度稳定排列点，再按 tile 分组。对 CPU 张量直接查看深度的有符号整数位并收集计数，省去两次设备提交。主机排序把 **tile 和发射位置** 编成唯一的 64 位键，数值排序即可保留 tile 内原始次序，随后收集 ID 并填写非空区间。Forge CPU 和使用 CPU 张量的 Vulkan 共用这条路径。Vulkan 从 262,144 对起尝试原生 32 位稳定排序。 |
| 变长缓冲的前缀和 | 对 Torch 中的计数做 64 位 inclusive scan，再检查点列表的 32 位索引上限。两个 Vulkan 设备都支持 Forge 的 64 位原生 scan。当前数据位于主机，而且调用方要读取总数并使用全部偏移，实测保留主机扫描更快。 |
| SSIM 与 KNN | SSIM 仍使用三个 Forge 设备共用的块共享内存卷积。KNN 的坐标排序与精确近邻搜索保留既有实现。tile 的唯一键编码依赖离散的 tile ID 和发射次序，适用范围限于这段分桶。 |

`GSWARP_FORGE_VULKAN_SORT=auto` 使用上表的阈值。设为 `host` 或 `native` 可对相同的分桶策略强制比较。自动模式在设备缺少原生 radix 时选择主机；显式要求 native 时会报告能力缺失。两块实测设备都有该 provider，测试另行强制主机路径并模拟 provider 缺失。主机排序借用已经回写的 CPU 张量，另分配排序键和收集后的 ID。原生排序在设备数组中处理键值，只回写最终区间和 ID。

## 两块 GPU 的能力

用 `vulkaninfo --summary` 确认设备编号，分别导出 Khronos Vulkan Profiles 格式的 JSON。每个测量进程还记录 **Forge 实际使用的设备名、UUID 和 subgroup 信息**，两份来源按 UUID 对齐。[Khronos VulkanInfo](https://github.com/KhronosGroup/Vulkan-Tools/blob/main/vulkaninfo/vulkaninfo.md) · [Khronos Vulkan Profiles](https://github.com/KhronosGroup/Vulkan-Profiles)

| 属性 | AMD Radeon(TM) Graphics | NVIDIA GeForce RTX 5090 |
| --- | ---: | ---: |
| Vulkan 设备 API / 驱动 | 1.4.315 / 26.10.1 | 1.4.341 / 610.88 |
| 默认 subgroup 宽度 / 最小–最大 | 64 / 32–64 | 32 / 32–32 |
| 每工作组最大共享内存 | 32 KiB | 48 KiB |
| 每工作组最大 invocation 数 | 1,024 | 1,024 |
| compute subgroup arithmetic、ballot、shuffle；shaderInt64 | 均支持 | 均支持 |

Khronos 将 subgroup 默认宽度、支持的 shader stage 和操作集合分别列出。在编写依赖 ballot 或 shuffle 的变体时应查询对应字段。gswarp 的通用 Vulkan 光栅不假设 32 个 lane，原生排序按 Forge 当前程序的能力选择。两块卡都能执行同一算法，其最快策略随输入规模而变化。[Vulkan Guide 的 subgroup 指南](https://docs.vulkan.org/guide/latest/subgroups.html) · [VkPhysicalDeviceSubgroupProperties](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceSubgroupProperties.html)

## 实测的替代方案

**FidelityFX Parallel Sort。** Forge wheel 包含 AMD v1.1.1 的源码和 Vulkan 计划接口。基准使用显式 DXC 将其编译为 SPIR-V，测量常规、融合前缀两种计划，并与 `PreparedSortPlan` 对照。三种方式都在每轮恢复相同的乱序输入，逐元素核对重复键的顺序和打乱过的 payload。此入口处理 32 位无符号键及 payload。AMD 描述了按每轮 4 位进行计数、扫描和 scatter 的算法；Khronos 规范定义 Vulkan 的同步与可见性要求。[AMD 算法说明](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/parallel-sort/) · [Khronos 同步规范](https://docs.vulkan.org/spec/latest/chapters/synchronization.html)

107,293 条、256 个 tile 键，三次预热后 21 次中位数，单位 ms。下表的执行时间包含 CPU 提交和等待设备完成，输入、输出均已在设备。准备列单独统计本进程为该长度和存储创建新计划的时间。

| 设备 | 原生 radix | FidelityFX 常规 | FidelityFX 融合前缀 | 准备时间，原生 / 常规 / 融合 |
| --- | ---: | ---: | ---: | ---: |
| Radeon 核显 | 0.864 | 1.983 | 2.075 | 0.31 / 162.64 / 110.85 |
| RTX 5090 | 0.232 | 0.251 | 0.235 | 0.33 / 278.37 / 206.40 |

固定长度、固定数组的调用可以复用 FidelityFX 计划。默认 eager 光栅随视图确定数组长度。连续视图也可显式开启有界工作区，在同一组数组上使用动态前缀或硬件计划；FidelityFX 准备时需要指定 DXC。[变长光栅的使用方式与测量](forge_dynamic_binning.md)

**64 位扫描。** 针对 16,384 个 int32 计数，故意构造总和 `2147624714`，逐项检查 int64 偏移。Radeon 的 Torch 主机扫描、Forge 设备驻留扫描、含上传与完整回读的扫描分别为 0.011、0.149、0.481 ms；RTX 分别为 0.011、0.207、0.864 ms。数据所有权若改为全程驻留设备，应按新的上下游边界重新测量。

**整步光栅。** 固定 CPU 种子，16,384 点、256×256、109,082 对，每八个点取相同深度。每进程预热三次后测 15 次。原始 JSON 包含基线的两次运行、分流实验和正式选择；分别记录 binning 与整步。RTX 上 `warp_radix` 从主机的 10.24–10.26 ms 分桶、27.23–27.37 ms 整步，最终复验为 4.06 ms 分桶、21.02 ms 整步。Radeon 上有序 tile 路径由 6.46–7.91 ms 分桶降至 3.33 ms，整步在独立进程间波动较大。Forge CPU 的同一有序路径由 4.85 降至 2.79 ms（每配置 11 次中位数）。

分流阈值在半径数值修正前标定。额外用 10.9 万、36.9 万和约 55.3 万配对交错测量两条有序路径。RTX 在约 55.3 万对时主机分桶为 21.10–21.41 ms，原生设备分桶为 10.45–11.39 ms。Radeon 同规模的主机与设备结果有重叠。这些默认阈值来自本机样本，可用 `--provider` 在其他机器重新测量。

## 排序稳定性与投影边界

同一设备上，按 512、4,096、16,384 个 Gaussian 和三种排序配置保存完整 RGB、辅助输出、点 ID、tile 区间和六个输入梯度，分别用 auto／host／native 对上版做 54 次完整快照比较。各项前向输出、点列表和区间均完全一致，梯度最大绝对差为 6.52e-9 以内。两块 Vulkan 设备对 stable Warp CUDA 的公共 3DGS 矩阵中，浮点前向最大绝对差为 3.82e-6 以内，输入梯度最大相对 L2 误差为 8.04e-7 以内。Forge、Warp 为默认后端的完整回归各通过 95 项，另复验了独立 CUDA raster、SSIM、KNN 参考。

49,152 点、384×384 的较大用例发现一处投影取整分歧。输入索引 9823 的对称二维协方差在求特征值时，旧式 `mid² − det` 消去了两个接近的数。float64 参考半径为 14.00000635，旧 AMD 路径输出 14，RTX 和 Warp CUDA 输出 15。单独渲染该点的 RGB 最大差约 0.00783。通用 Forge 投影改用等价的 `((a − c)/2)² + b²` 表达特征值判别式，保留已有的下限和向上取整。复验两块卡上全部 49,152 个半径、矩形和每点配对数完全一致，总配对数均为 553,023。单点 RGB 相对 Warp CUDA 的最大绝对差低于 `1.20e-7`。该用例已加入跨设备回归。

## 复现

在仓库根目录使用安装了本分支及两种 DSL 的 Python 3.14 环境。`TI_VISIBLE_DEVICE` 使用本次枚举的编号；请先查看本机设备列表。以下命令分别验证一个物理设备的算子合同、排序 provider 和实际光栅调用。

```powershell
vulkaninfo --summary
vulkaninfo --json=0 -o device-0.json
$env:TI_VISIBLE_DEVICE = '0'
python benchmarks/dsl_devices.py --devices warp-cuda forge-vulkan --repeats 3 --output matrix.json
python benchmarks/vulkan_primitives.py --compiler (Get-Command dxc).Source --output primitives.json
python benchmarks/vulkan_binning.py --provider host --sort torch warp_radix warp_depth_stable_tile --snapshots reference --output host.json
python benchmarks/vulkan_binning.py --provider native --sort torch warp_radix warp_depth_stable_tile --compare reference --output native.json
```

把设备编号改为另一块 GPU 后在新进程中重复。省略 `--compiler` 可单独运行 Forge 原生排序和扫描测量。使用 `--raster-case 49152 384 2` 可复现较大的光栅用例。
