# Forge 后端与固定 Warp 基线的对照

本报告保留首次完成全量算子对照时的测量。后续 SIMT 光栅、共享内存 SSIM 及同机复测见[CUDA 优化报告](forge_optimization.md)。

在 Windows、RTX 5090、驱动 610.88 和 Python 3.14.3 上验证。运行代码为本地提交 `002ff9a`，参照实现为 `7213e77` 的 stable Warp，环境为 Torch 2.11.0+cu130、Warp 1.12.1、Taichi-Forge 及其原生 runtime 0.7.1 build 2。

扫描 `gswarp/` 得到 42 个 Warp kernel 和 21 个 Warp func。逐项对照固定提交的 AST 后，63 个定义均相同。每一项都已关联到实际的 Forge kernel 或 func，共引用 45 个不同的 Forge 设备定义。一个 Forge kernel 可通过编译期参数承担多个 Warp 变体，一项手写反向也可拆成多个 Forge kernel。清单检查核验符号，对照测试单独核验行为。[逐项对应表](forge_operator_map.md)

## 公开入口与中间结果

- `GSWARP_DSL=forge` 支持 Standard、Generated、Mip 和 Flow 的前反向。Generated 复用标准投影，Mip 在原投影有效的点上扩大协方差并重新计算半径和覆盖。Flow 记录每像素按合成次序最先接受的 K 个点，输出 ID、权重和中心偏移。其梯度开关沿用 Warp 对投影和 conic 梯度的累加合同。2DGS 在两种配置下共享原有可微 PyTorch surfel 几何和渲染。
- 预处理对照包括视空间深度、NDC、近裁剪面掩码、基于协方差或尺度的保守剔除，以及外部指定掩码、坐标和深度的独立预处理。尺度／旋转的正常前向通过 Gram 矩阵同时生成屏幕协方差及反向所需的三维协方差。
- `snugbox`、`accutile_sweep`、`conic_rect` 与 `torch`、`warp_radix`、`warp_depth_stable_tile` 交叉形成九种组合。在包含同深度、倾斜、屏外和跨多个 tile 的场景中，排序后点 ID 和 tile 区间与 Warp 完全相同。Forge 使用 Torch CUDA 的稳定排序，历史配置名选择打包键或深度优先的二阶段排序。小 conic 矩形在发射时复算交点。
- 精确 KNN 默认双向 x 轴扫描。设置 `GSWARP_FORGE_KNN=morton` 可执行 Morton 编码、排序、向量点收集、1,024 点 AABB 和带种子的剪枝搜索。测试直接检查交织位编码，另与包含重复点、退化轴、非连续布局和尾箱的暴力距离矩阵对照。
- CUDA eager 模式下的普通输入直接绑定 Torch 存储。每次前向固定后端及反向状态，Flow 和 Mip 复用同一 Autograd 桥接层。Torch 图分别拥有保存的张量。`prefiltered=True`、CUDA Graph capture 和多设备执行超出已验证范围。

## 数值与梯度

表内为对应一组小场景中的最大值。标准场景使用 81 个点、35×49 像素、非平凡相机、RGB／三阶 SH 和两种协方差输入。Flow 包含四个辅助输出／梯度开关组合，K=3。Generated、Mip 使用 31 个含各向异性尺度的点。参考张量最大绝对值不超过 1e-7 时仅报告绝对误差。[逐张量误差、梯度余弦和原始计时](../benchmarks/results/forge-parity-rtx5090.json)

| Forge 对 Warp | 浮点输出最大绝对差 | 输入梯度最大绝对差 | 输入梯度最大相对 L2 |
| --- | ---: | ---: | ---: |
| Standard 3DGS | 4.36e-6 | 8.09e-4 | 1.66e-6 |
| Generated | 1.91e-6 | 3.53e-5 | 1.19e-6 |
| Mip，滤波方差 1.25 | 9.54e-7 | 6.04e-6 | 1.11e-5 |
| Flow | 4.18e-6 | 9.92e-4 | 1.49e-6 |
| 共享 2DGS | 0 | 0 | 0 |

各场景的整数半径和 Flow 贡献者 ID 完全相同。倍率 1 下还用独立原生 CUDA 对照了 Standard 的 RGB、SH、半径和颜色损失反向。原生 CUDA 和 gswarp 的深度定义不同，深度及其梯度按 gswarp 合同与 Warp 对照。原生 CUDA 尺度梯度在非单位倍率下的差异及有限差分结果见[安装与第一阶段报告](forge_backend.md)。

SSIM 训练在 `same` 和 `valid` 下对原生 CUDA 的标量最大绝对差为 1.50e-8，第一幅图像梯度为 2.10e-9。两种 Forge KNN 对 Warp 和原生 CUDA 的最大绝对差均为 2.39e-7。整套测试分别以 Warp 和 Forge 为默认后端运行，每次 87 项通过。检查 Warp launch、计划复用和工作区驱逐的测试会明确选择对应的运行时。

## 耗时、编译与资源

下表采用四个独立进程，次序为 Forge、Warp、Warp、Forge，同一 DSL 复用磁盘缓存。每个数值范围来自两轮各 20 次的稳态中位数，单位 ms。光栅器统一使用 `accutile_sweep` 和 `warp_depth_stable_tile`。Flow 使用 K=20，计入前向及颜色和 alpha 损失反向。SSIM 含第一幅图像的反向。

| 操作 | Warp | Forge |
| --- | ---: | ---: |
| Standard，64 点，64×64 | 1.26–1.30 | 2.27–2.32 |
| Standard，512 点，64×64 | 1.28–1.38 | 2.40–2.77 |
| Standard，4,096 点，128×128，尺度加倍 | 1.47–1.63 | 2.46–2.57 |
| Flow，512 点，64×64 | 1.76–1.81 | 2.65–3.49 |
| SSIM，1×3×128×128 | 0.35–0.36 | 0.78–0.95 |
| 精确 KNN，4,096 点，Morton | 1.63–1.67 | 0.78–1.36 |
| 精确 KNN，4,096 点，Forge 默认 x 扫描 | 同上 | 0.44–0.83 |

4,096 点时两端均生成 13,050 个 tile 引用。独立计时的 Forge 前向为 1.55–1.61 ms，反向为 0.98–0.99 ms，Warp 分别为 0.88–0.95 和 0.65 ms。单独用 CUPTI 采样时，Forge 每步 43 个 kernel，设备 kernel 总时间约 0.57 ms。Warp 每步 29 个，约 0.46 ms。Forge 的 binning 和 render 阶段在这两轮中都比 Warp 耗时长，主机提交也占整步时间的大部分。单独同步的阶段时间不宜相加还原整步。

另一组方法基准使用 32×32 图像、3 次预热、10 次调用，每次含构造输入、前向、损失和反向。64 点 Generated 为 Warp 1.93 ms、Forge 3.01 ms。64 点 Mip、滤波方差 0.25 为 3.03 和 3.15 ms。32 点共享 Torch surfel 路径为 205.60 和 205.09 ms。该组采用整段 CUDA event 的每次平均时间。

首个 64 点前反向含运行时初始化、首次调度和编译。新缓存下为 Forge 1.35 秒、Warp 12.84 秒，再起进程使用相同目录为 1.22 秒和 3.74 秒。原始数据还记录了 SSIM、Flow 和 Morton 的首次调用。

4,096 点时 Torch allocator 峰值增量为 Forge 1.72 MiB、Warp 1.79 MiB。Forge runtime 报告 160.38 MiB device raw，Warp 报告约 252 KiB 持久工作区，这两种运行时指标的统计对象不同。同步阶段边界采样的整卡占用最高分别约 2,006 和 1,842 MiB，其中含其他进程。Windows WDDM 的进程显存查询返回 N/A，阶段之间的瞬时全进程峰值未测得。两端每步都观察到一次用于变长分配的 DtoH 拷贝。原始数据按方向保留了 CUPTI 记录的传输事件。

## 复现

在实验分支工作树使用安装了对应 Forge wheel 和 Torch 的 Python 3.14。原生 CUDA 对照还需要环境中的三个参考扩展。下面的计时命令应分别在新进程运行。复现首次编译时为两端指定新的 `TI_OFFLINE_CACHE_FILE_PATH` 和 `WARP_CACHE_PATH`，随后复用。

```powershell
$env:GSWARP_WARP_BACKEND = "stable"
$env:GSWARP_DSL = "warp"
python -m unittest discover -s tests -q
$env:GSWARP_DSL = "forge"
python -m unittest discover -s tests -q
python benchmarks/dsl_accuracy.py --output accuracy.json
python benchmarks/dsl_microbench.py --dsl forge --repeats 20 --profile-gpu --output forge.json
python benchmarks/dsl_microbench.py --dsl warp --repeats 20 --profile-gpu --output warp.json
python benchmarks/classic_methods_microbench.py --count 64 --height 32 --width 32 --warmups 3 --repeats 10 --output variants.json
```
