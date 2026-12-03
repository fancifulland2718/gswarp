# Rasterizer 按 loss 使用的输出执行反向

标准 3DGS 和 Mip 现在可将未参与 loss 的输出梯度传到 Warp 反向阶段。300K 粒子、800×800、SH3、Warp 1.20 的光度损失前反向，在 36,842 粒子可见时缩短 0.42 ms，全部可见时缩短 1.45 ms。只对投影和 conic 求导的任务有更大收益。实现位于 `0738933`，直接使用原来的公开接口。

在此基础上，冻结输入的训练现在也能裁剪反向阶段。[按可训练参数选择导数](raster_input_grads.md)

## 执行路径

PyTorch 默认在调用自定义 `Function.backward` 前，把未用输出的梯度实体化为零张量。过去即使 loss 只依赖 RGB，逐贡献者的反向仍会执行 alpha 递推；默认开启前向深度时，还会读取深度、做归约并累加深度梯度。前向是否要交付一个深度图，与当前 loss 是否对深度求导，是两个独立条件。[PyTorch 2.7 自定义 autograd 约定](https://docs.pytorch.org/docs/2.7/generated/torch.autograd.function.FunctionCtx.set_materialize_grads.html)

内置标准和 Mip backward 通过 `set_materialize_grads(False)` 收到缺失梯度。RGB loss 跳过深度和 alpha 的反向分支。投影、conic、逆 conic 中缺失的输入共用本次反向的只读连续零缓冲。只对几何 metadata 求导时，直接运行几何梯度路径，省去整次像素反向。显式传入的零梯度仍是有效输入，运行时只检查梯度是否存在，无需回读设备上的数据。自定义替换的 backward stage 默认沿用稠密零梯度约定。

## 同输入的公开调用

Windows、RTX 4060 Laptop 8 GiB、Python 3.11.15、Torch 2.7.0+cu126、FP32。使用 stable 路径、默认深度输出、固定种子的 800×800 图像和三阶 SH，粒子尺度均乘 5。最后一行恢复原始正深度，使 300K 点全部可见。各实现使用完全相同的输入和目标图。每步计算 Rasterizer 前向、`0.8 × L1 + 0.2 × (1 − SSIM)` 以及六组输入的梯度。SSIM 使用同一 gswarp 实现。计时在组末同步，包含 Python 调度和 GPU 工作，止于梯度计算。

| Warp | 粒子 / 可见 | gswarp / CUDA 引用数 | 旧 gswarp ms | 新 gswarp ms | Graphdeco CUDA ms | 新版更快的配对块 |
|---|---:|---:|---:|---:|---:|---:|
| 1.12 | 65,536 / 7,964 | 128,935 / 182,729 | 8.25 | 7.68 | 12.70 | 6/6 |
| 1.12 | 300,000 / 36,842 | 595,028 / 843,002 | 11.05 | 10.32 | 16.39 | 6/6 |
| 1.20 | 65,536 / 7,964 | 128,935 / 182,729 | 7.38 | 7.19 | 11.32 | 5/6 |
| 1.20 | 300,000 / 36,842 | 595,028 / 843,002 | 10.88 | 10.46 | 16.60 | 5/6 |
| 1.20 | 300,000 / 300,000 | 4,846,789 / 6,867,274 | 19.05 | 17.60 | 31.42 | 6/6 |

CUDA 参照为 Graphdeco 官方 `gaussian-splatting@54c035f` 的原生 `diff-gaussian-rasterization@9c5c202`。三种实现按全部六种顺序轮换，各表取六块中位数。Warp 1.20 部分可见每块热身 8 步，连续测 32 步；全可见为 4 / 14 步；1.12 为 6 / 24 步。CUDA 扩展在各轮相同，跨轮绝对时间随机器频率变化。gswarp 和 CUDA 各自的覆盖筛选和附加输出也不同，因此改动的净收益取自同版本 gswarp 新旧配对。[CUDA 构建与覆盖差异](binning_readback.md) · [含时钟的逐块原始数据](raster_unused_outputs_evidence.json)

同一轮另测固定随机 RGB 上游的独立 Rasterizer 反向。Host 从提交到返回；CUDA event 跨越整个反向提交区间，其中可能含 GPU 等待 Host 的时间。额外显存取前向完成后到反向结束的 PyTorch 已分配峰值增量。

| Warp 1.20 | 旧 → 新 Host ms | 旧 → 新 event ms | 旧 → 新额外峰值 MiB |
|---|---:|---:|---:|
| 65,536 / 7,964 可见 | 0.87 → 0.79 | 3.90 → 3.47 | 26.31 → 19.93 |
| 300,000 / 36,842 可见 | 1.07 → 0.85 | 6.01 → 5.36 | 99.87 → 88.12 |
| 300,000 / 全可见 | 1.09 → 1.03 | 11.79 → 10.14 | 100.24 → 88.68 |

## 哪些 loss 受益

300K 点、36,842 可见、Warp 1.20。额外的配对实验在新代码上强制 PyTorch 重新生成稠密零梯度，从而恢复未用输出的计算。下表为独立反向 event 中位数。

| 求导输出 | 旧版 ms | 新版强制实体化 ms | 新版普通调用 ms |
|---|---:|---:|---:|
| RGB | 5.81 | 6.38 | 5.24 |
| 投影、conic 和逆 conic | 6.08 | 5.99 | 0.93 |
| RGB、深度、alpha、三个几何量 | 5.94 | 6.04 | 5.91 |

几何 loss 在像素反向本来占主导时受益最大。全部输出参与时，新旧差约 0.03 ms，落在块间波动内。RGB 下两次独立实验都观察到反向缩短；不能由强制实体化的对照进一步拆出单个零填充、深度原子操作或 alpha 递推各自的贡献。整步改善也不应外推为带优化器、增密和数据加载的完整训练提速。

## 数值与兼容性

在两档规模、两版本及 1.20 全可见视角中，新旧光度 loss 逐位相等。分别比较位置、屏幕位置、SH、透明度、尺度、旋转六组梯度，光度 loss 下各张量最大相对 L1 为 1.34e-7 以内，最大绝对误差为 2.33e-10。另在侧流上，将六个浮点输出逐一作为 loss，以及混合求导，与显式补零的参考比对；覆盖 standard、Mip 和支持该模式的确定性反向。真实数值证据与计时使用同一份基准脚本。[复现实验](../benchmarks/raster_unused_outputs.py)

四个环境各发现 85 个回归用例。Warp 1.20 默认与 +cu12 各通过 84 个，跳过双 GPU 测试；1.12、1.8.1 各通过 82 个，另外跳过两项限位排序测试。Compute Sanitizer 在侧流、保存张量恢复、保留图及双流 SSIM 的四项检查中报告 0 错误，启用了 stream-ordered race 检查。首轮 1.12 还出现过一次双流 SSIM 梯度不一致；其测试让侧流读取默认流刚生成的输入时缺少依赖。提交 `a467bbf` 增加了输入就绪事件。附加延迟试验修正前后各六次均通过，因此无法把那次失败唯一归因于该依赖。此次结果支持沿用原 Warp 版本策略。

复测时以 `d9b57da` 的独立 checkout 作为 `--baseline`，以本机已编译的 Graphdeco 包目录作为 `--cuda-package`，将仓库根和 `benchmarks` 放入 `PYTHONPATH`。以下为 1.20 部分可见设置；全可见增加 `--points 300000 --all-visible`，热身、步数和独立反向样本改为 4、14、6。单独比较光度 loss 和所有输入梯度，使用 `--check-only`。

```text
python benchmarks/raster_unused_outputs.py --baseline PATH_TO_D9B57DA --cuda-package PATH_TO_GRAPHDECO_PACKAGE --warmups 8 --steps 32 --stages 10 --controls --output result.json
```
