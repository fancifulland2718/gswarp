# Taichi-Forge 后端（Alpha 测试）

**当前状态：Alpha 测试，可选启用，默认后端仍为 Warp。** 本分支面向 Taichi-Forge 0.7.2。近期验证使用 Windows、Python 3.14 与单张 RTX 5090，覆盖 Forge CUDA/Vulkan 的固定模型对照和指定阶段训练短批；CPU 有独立回归。gswarp 保持 Python 3.10–3.14 的接口目标，但本轮没有完成这五个 Python 版本的运行矩阵，也没有新增 30,000 步全量训练验收。验证范围与已知限制见[阶段结果](forge_stage_optimization_results.md)；历史报告保留其原始软件版本，不代表当前版本的全面验收。

公开的光栅、SSIM 和 KNN 入口兼容 gswarp 1.0.5 至 1.1.0。导入 `gswarp` 只加载公共接口。首次计算时，`GSWARP_DSL` 选择 Warp（默认）或 Taichi-Forge，`GSWARP_ARCH` 选择计算架构。每次调用只使用所选 DSL。Torch 负责调用方张量、梯度以及与所选运行时的互操作。

光栅前向按方法名绑定阶段，记录计算架构、可直接绑定的 Torch 设备和本次渲染选项。反向与保留图重放复用这份记录，并在提交时绑定调用方的当前流。Warp 管理自己的 launch 描述符与重放，Forge 管理保存的 Torch 张量与 Vulkan 设备检查点。两个后端可以独立选择数据布局和优化策略。

## 安装和复现

可以用同一份带位姿的图像比较 Forge Vulkan、Forge CUDA 和 Warp CUDA 的多视图训练。选用 `forge-vulkan-cuda` 时，Vulkan 光栅把图像直接交给同卡的 Torch CUDA 损失和优化器。[训练示例、共享显存入口与 RTX 5090 实测](forge_multiview.md)

可学习特征表实验比较了 Vulkan 纹理过滤、点光栅加法混合和 Torch CUDA，并测量了多组坐标共用特征表的收益范围。[RTX 5090 图形硬件与 CUDA 训练](forge_graphics_training.md)

连续视图可以用 Forge 工作区复用 tile 排序计划。Vulkan 根据设备原生 FP32 原子加和 compute subgroup 能力选择光栅反向。[变长排序工作区](forge_dynamic_binning.md) · [硬件分流与 CUDA/Vulkan 整步对照](forge_raster_hardware.md)

使用主机交接张量时，Vulkan 默认让每个前向持有自己的设备光栅状态，供 Autograd 反向直接消费。原生排序还能把点列表与 tile 区间留在设备上。Torch 仍拥有公开张量，使用 saved-tensor hooks 时可取得完整的张量检查点。[RTX 5090 同卡耗时、等待次数与 Forge 接口需求](forge_vulkan_checkpoint.md)

标准 3DGS 及其 Generated、Mip 和 Flow 变体可显式选择 `binning_sort_mode="global_depth"`，每个像素直接遍历全局深度顺序。[无桶路径的结果一致性与性能](forge_global_depth.md)

当前可选依赖固定为 `taichi-forge==0.7.2`，其前端与 `taichi-forge-runtime==0.7.2` 必须配套。本轮使用本地开发构建验证，正式 wheel 的可用状态以 [Forge 发行页](https://github.com/fancifulland2718/taichi-forge/releases)为准。正式包可用后，直接安装 `.[forge]`；此前应先安装同一源码构建、与当前 Python 版本匹配的两个本地 wheel，再运行下面的命令。

在分支工作树和已有 CUDA Torch 的 Python 3.14 环境中运行以下命令。选项 `.[forge]` 声明额外依赖，源码使用 `import taichi_forge`。

```powershell
python -m pip install -e ".[forge]"

$env:GSWARP_DSL = "forge"
python -c "import torch, gswarp; print(gswarp.distCUDA2(torch.rand(8, 3, device='cuda')))"
Remove-Item Env:GSWARP_DSL
python -m unittest discover -s tests -v
python benchmarks/dsl_accuracy.py --output parity-accuracy.json
python benchmarks/dsl_microbench.py --dsl warp --repeats 20 --profile-gpu --output warp.json
python benchmarks/dsl_microbench.py --dsl forge --repeats 20 --profile-gpu --output forge.json
```

原生 CUDA 对照通过当前环境中的 `diff_gaussian_rasterization._C`、`fused_ssim_cuda` 和 `simple_knn._C` 执行。缺少对应扩展时，测试输出会标记跳过。本次验收三种扩展均已加载。计时请使用独立进程。可将 `WARP_CACHE_PATH` 与 `TI_OFFLINE_CACHE_FILE_PATH` 指向新的目录做首次调用测量，再用相同目录启动新进程测量磁盘缓存复用。

## 球谐颜色训练的显存选项

标准光栅器接受分开的 SH 常数项和高阶项。通过 `rasterizer(dc=dc, shs=rest, **geometry)` 传参时，Forge 可直接计算两组参数及其梯度。Vulkan 训练器还可在创建 Adam 前，通过 `gswarp.forge.vulkan_sh_parameters` 建立能与 Torch 共享显存的参数。[Truck 实测和训练器接入示例](forge_full_scene_training.md#标准-truck-的分离-sh零拷贝和-graph)

在标准 3DGS 的 Forge CUDA 路径上，可设置 `GSWARP_FORGE_PACK_RGB_MASK=1`。球谐颜色和梯度使用 FP32，前向把各颜色通道是否允许梯度通过存为每点一个字节。默认保存每点三个 FP32。预计算 RGB 和 CPU 张量沿用已有路径。

RTX 5090 上，213 万点、979×546 的成熟 Truck 场景中，该选项使 Torch 训练峰值显存减少约 22 MiB，完整光度训练步的配对耗时中位数增加约 4%。适合显存受限的训练。

## 实现和支持范围

- **Standard 3DGS**。Forge kernels 处理可见性、投影、协方差变换、RGB 或 0–3 阶 SH、16×16 tile 展开、区间构建、颜色／深度／alpha 合成及手写反向。支持预计算协方差、尺度／四元数、屏幕坐标梯度代理和现有投影／conic 辅助输出。Torch 在输入设备上计算前缀和并读取配对数以分配变长缓冲。Forge Vulkan 根据键宽、配对数和运行时能力选择设备 radix 或主机排序。两种路径均保留等深度的输入次序。[当前排序策略与硬件验证](vulkan_primitives.md)
- **SSIM**。11-tap 可分离卷积支持 `same` 和 `valid`。训练模式保存当前图的导数，只向第一幅图像返回梯度。推理模式仅计算分数。
- **KNN**。按跨度最大的坐标轴稳定排序，每个点双向扫描，利用轴向距离下界剪枝，输出三个最近邻的平均平方距离。重合点按不同点处理。大量相同坐标仍可导致二次复杂度。
- **资源与流**。Torch 拥有公开输入、输出和 Autograd 保存的张量。CPU/CUDA 的连续张量借用原存储，非连续输入在输入设备转为连续布局。CUDA kernel 在 legacy default stream 执行，调用方使用其他流时，通过事件双向排序并用 `record_stream` 保护存储。Vulkan 在同卡 CUDA 输入上自动探测外部显存与成组信号量。成功时，普通 Torch 张量在卡内与共享缓冲交换数据，连续反向 kernel 直接复用缓冲内的结果。DSSIM 的分数图由 Torch 在同一块显存上求均值。暂存缓冲只在运行时内复用，空闲缓存上限为 2 GiB。CPU 输入或互操作不可用时仍支持设备中间量和批量回读。原生排序的临时键值也在设备上。每张 Autograd 图保存前向的执行目标和所需张量，支持多个活图和 `retain_graph=True`。
- **方法与策略**。Generated 使用已有生成参数适配器并复用标准 3DGS 计算阶段，Mip 在有效投影上添加屏幕空间协方差滤波。Flow 支持逐像素前 K 个成功贡献者、权重、偏移和现有的梯度开关。2DGS 在两种选择下共享基线的 PyTorch surfel 实现，Forge 提供可见性入口。支持三种 tile 覆盖合同与三种排序配置。具体数据布局、分支和验证见[算子对应表](forge_operator_map.md)。
- **设备**。用 `GSWARP_ARCH` 为 Forge 选择 CPU、CUDA 或 Vulkan。每个进程初始化一个 Forge 架构。普通算子接受同一设备上的 Torch CPU 或 CUDA 张量，按需在算子边界搬运，输出和梯度返回调用方设备。普通光栅、DSSIM、KNN 与专用 RGB 工作区均可使用同卡显存。计算后可从 `gswarp.get_runtime_tuning_report()["tensor_transport"]` 查看最近一次普通算子的 `cuda_pointer`、`vulkan_shared`、`vulkan_host` 或 `cpu`。当前约束包括预滤波输入 `prefiltered=True` 和 CUDA Graph capture。[选择设备与实测数据](forge_devices.md)
- **精确 KNN 策略**。默认 `GSWARP_FORGE_KNN=sweep`，也可选择 `morton`，通过十位坐标交织、稳定排序、每 1,024 点的 AABB、种子半径及包围盒下界计算同一个三近邻距离。在支持过程 AABB 与 Torch CUDA 互操作的 Vulkan 设备上也可选 `ray`，并通过工作区复用管线及存储。[RTX 5090 实测与用法](forge_ray_knn_minmax.md)

## 全量算子对照

以 `7213e77` 为参照，原有 42 个 Warp kernel 和 21 个 Warp func 均有 Forge 对应，后来添加的两个 Warp CPU 光栅 kernel 也已纳入。每项映射指向具体的设备定义。[逐项映射](forge_operator_map.md) · [CUDA 算子、资源与精度](forge_parity.md) · [跨设备验证](forge_devices.md)

## 第一阶段数值结果（f653d93）

本节及后续第一阶段性能数据使用 Windows、CPython 3.14.3、PyTorch 2.11.0+cu130、Warp 1.12.1、RTX 5090 和驱动 610.88。数值基线为本地 `main` 的 `7213e77`，选择 stable Warp；Forge 为 0.7.1 build 2（前端 `b9dafb2a`、LLVM 20.1.7）。这些是历史记录，不是当前 Alpha 后端的安装要求。

81 个 Gaussian、35×49 像素的基准使用非平凡相机旋转、透视除法、非单位尺度倍率，并包含近裁剪面后的点和屏外点。对 RGB／三阶 SH 与两种协方差输入的四种组合，Forge 对 Warp 的半径差异均为零，图像及全部浮点辅助输出最大绝对差为 `4.36e-6` 以内，各输入梯度张量相对 L2 误差均小于 `1.8e-6`。另有空场景、全部裁剪、同深度高遮挡、关闭深度、非连续布局、侧流和活图寿命回归。

独立 CUDA rasterizer 导出累积逆深度，gswarp 导出累积视空间深度。CUDA 对照比较颜色、半径及颜色损失的梯度，gswarp 辅助输出逐项对 Warp 验证。倍率为 1 时，RGB 和 SH 的原生颜色损失反向对照均通过。倍率为 1.2 时，Forge 和 Warp 的 scales 梯度包含链式法则中的倍率，实测相对本机原生 CUDA 尺度梯度高 20%。独立像素 alpha 的中心有限差分验证了 gswarp 的尺度导数。高遮挡下保存前向终点透射率，可避免用接近 1 的累积 alpha 反推小透射率时的消减误差。

对独立 CUDA，SSIM 标量绝对差至多 `1.50e-8`，第一幅图像梯度绝对差至多 `2.10e-9`。1,029 个随机点的 KNN 最大绝对差为 `2.39e-7`，另用含重合点、非连续输入和全距离矩阵验证了最近邻定义。

## 第一阶段耗时与显存（f653d93）

四次原始测量、逐项误差以及实际加载的原生库 SHA-256 随分支保存。[原始数据](../benchmarks/results/forge-cuda-rtx5090.json)

下表给出 RTX 5090 上两次独立进程各自 20 次稳态调用的中位数范围，单位为毫秒。进程顺序为 Forge、Warp、Warp、Forge。光栅器的计时包含公共 API 前向及颜色梯度反向，SSIM 计时包含前反向。CUPTI 在另一轮调用中采样，未计入表中耗时。

| 输入 | Warp | Forge |
| --- | ---: | ---: |
| 64 点，64×64 光栅 | 1.20–3.88 | 2.21–2.31 |
| 512 点，64×64 光栅 | 1.33–1.38 | 2.47–2.68 |
| 4,096 点，128×128 光栅，尺度加倍 | 1.55–1.71 | 2.51–2.55 |
| 1×3×128×128，SSIM | 0.26–0.34 | 0.81–0.84 |
| 4,096 个均匀随机点，精确 KNN | 1.63–1.96 | 0.46–0.47 |

64 点 Warp 的两次结果波动较大。4,096 点时两轮的 Forge 前向为 1.32–1.36 ms，反向为 1.10–1.16 ms。CUPTI 实测整步 GPU kernel 时间总和约为 Forge 0.614 ms、Warp 0.458 ms。Forge 使用 snugbox 展开 15,180 对，Warp 默认用更紧的覆盖展开 13,050 对。Forge 的逐像素反向原子累加、额外候选遍历和逐 kernel 的 Python／原生绑定都计入了完整 API 的差距。设备 kernel 时间与 host 提交可重叠，两者不能直接相加。KNN 的收益对应表中的均匀随机点分布。

首次 64 点完整调用包含运行时加载和 JIT。空 DSL 磁盘缓存时 Forge 1.99 秒、Warp 12.52 秒，复用磁盘缓存的新进程为 1.55 秒、3.67 秒。4,096 点时 Torch 分配器测得的峰值增量为 Forge 1,772 KiB、Warp 1,828 KiB。Forge 原生 telemetry 另报告约 160.4 MiB device raw，首次调用前后设备空闲量减少约 196 MiB。Warp 同一输入的持久工作区报告约 252 KiB。原生 raw、设备空闲量变化、工作区字节和 Torch 峰值口径各异，设备全进程显存峰值未单独采样。

### 张量所有权的实测差异

此前用 Forge 0.7.1 的 eager kernel 直接接收 Torch Tensor 时，绑定器会创建 managed DLPack view。该版本在本机 4,096 点前反向循环中，Torch 同步后仍每步多持有约 1.88 MB，显式 `ti.sync()` 后下降。

Forge 开发提交 `44a4e36d7` 加入了按 CUDA 流完成情况释放临时持有者的机制。用本地 `270846d4` 在 RTX 5090 上复测 4,096 点、192 次前反向，每 16 次等 Torch 流完成后采样，公开 eager 入口比热身基线多持有的 Torch 显存稳定在 688 KiB，借用入口为 0。结束时显式排空，两者都回到基线。两条路径在循环内的 Forge 程序同步和凭据等待计数增量均为 0。

绑定开销仍会影响完整调用。另一次 256 点、64×48、非默认 CUDA 流的正反序对照中，含损失和反向的耗时中位数为借用入口 2.31–2.79 ms、公开 eager 入口 7.74–7.90 ms、公开入口复用 8 个 DLPack view 时 6.61–6.76 ms。更换入口时应同时复核原位更新、存储替换、非默认流上的梯度和整步耗时。

本分支复用 Forge 的 JIT 类型检查与编译入口，并在一处绑定借用的连续 Torch 存储。它将生命周期交还给本来就拥有这些分配的 Torch stream allocator。回归测试在释放计算图后检查重复运行的显存，快速迭代无需在每次 kernel 后同步整个设备。该适配使用版本相关的 launch context 接口；早期实验固定为 0.7.1，当前 Alpha 分支要求配套的 0.7.2 前端与 runtime。


## SH 前向的 Produce、Prepare、Perform

训练器和导出器使用 `gswarp._internal.backends.forge.appearance_forward` 的同一组数值定义。模块定义 SH 公式、数组的 dtype、rank 与固定元素宽度。训练器负责决定哪些输入需要求导，以及 Torch 和 Vulkan 如何共享存储。

- **Produce** 在构建进程中调用 `ti.aot.export_package(appearance_forward, output, artifact_format="unified-bitcode-library")`。包包含打包和分离 SH 各自的普通前向及掩码前向，共四个入口。使用新的输出目录。当前实测包为 34,491 字节，两次构建的三个文件逐字节相同。
- **Prepare** 在应用选定设备并绑定实际数组后建立执行计划。对于同一个 Graph，用 `graph.prepare(args, mutable_parameters=("count",))` 绑定数组、声明可变 SH 系数数目，再调用 `initialize()`。训练集的相机、点值和梯度缓冲地址不进入产物身份。
- **Perform** 在当前流或队列提交这份计划。输入数组的内容可以更新；用 `prepared.submit(values={"count": n})` 改变活动系数数目，返回的凭据可交给消费端。需要另一组数组时，基于同一份产物重新绑定。训练中的共享梯度还检查上一份借出的存储是否仍有引用。

独立 Runtime 进程在 x64、RTX 5090 CUDA 和同卡 Vulkan 上实际执行了 `evaluate_split`，覆盖 31 和 277 个点。分别把 16、4 个活动系数切换到 1 并恢复，三端对普通 JIT 的最大绝对差为 7.16×10⁻⁷。该测试验证分离 SH 前向；前述 Truck 端到端训练数据来自 JIT。生产、准备、首个完成调用与常态调用分别计时。[逐设备测量](../benchmarks/results/forge-sh-definition-package-5090.json) · [独立消费测试](../tests/test_forge_sh_package.py)


动态增密训练可显式使用 `gswarp.forge.VulkanSHStorage` 管理 SH 参数和 Adam 状态的容量与寿命。
SH 参数保留容量，Adam 矩默认使用普通 Torch 存储；`share_rest_gradient=True` 可另行复用共享梯度，
保留的旧梯度或原生视图会阻止覆盖。动态存储及共享梯度保持显式接入；参见
[接口约定与连续 Truck 实测](forge_full_scene_training.md#动态点数的共享-sh-存储)。

标准 Vulkan 光栅在同卡 Torch CUDA、大规模原生分桶且使用完整标准阶段时，默认保留前向
中间值供反向消费，公开输出成组发布。动态长度复用相容容量，特殊阶段和不满足条件的输入
使用原传输路径。子组浮点归约由 32-lane 与 relative-shuffle 能力决定；通用归约保留回退。
[接口范围、首步成本及完整训练对照](forge_full_scene_training.md#vulkan-中间值驻留与子组归约2026-12-08)。


共享容量编辑还支持 `storage.rewrite(mask, tensors)`：先选旧行，再追加新行，只构建
一个新代际。它与依次 `select(mask)`、`append(tensors)` 的最终参数/Adam 状态等价，
但只发布一次；旧视图仍有效，空编辑同样生成新的无梯度叶子。
Graphdeco 的策略组合示例见 `benchmarks/_densification.py`，该应用层规则不属于后端协议。

确认停止增密后，可在训练阶段边界调用一次 `storage.retire_point_scratch()`，退役标准驻留路径中该模型已不匹配当前点数容量的闲置中间缓冲。标准训练 benchmark 默认在 `densify_until_iter` 边界调用；`--no-retire-point-scratch` 用于对照。它保留当前工作集、其他模型及相机相关缓存；活跃旧前向仍持有原缓冲，归还后才退役。后续再次增密或裁剪会恢复正常缓存使用。调用返回字节、对象数和耗时，底层关闭可能等待已有工作，应放在阶段边界。详见[显存与性能验证](forge_private_memory.md)。
