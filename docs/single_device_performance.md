# 单设备集成复测 · RTX 5090 / Ryzen 9 9950X

2026-12-06。默认 DSL 为 **Warp**。未指定架构时，Warp 算子跟随输入张量。Standard 和 Flow 的默认 Warp 实现为 stable。多视图训练示例自行创建张量，省略 `--backend` 与环境变量时优先使用可见的 CUDA 设备，无可用 GPU 时使用 CPU。显式 `--backend` 优先于 `GSWARP_DSL` 和 `GSWARP_ARCH`。训练进程只选一种 DSL，Forge 固定使用一台设备。

下面比较同一张 RTX 5090 的 CUDA 和 Vulkan，以及同一台主机的两条 CPU 路径。Windows、Ryzen 9 9950X、驱动 610.88、Python 3.14.3、Torch 2.11.0+cu130、Warp 1.20.0、本地 Forge 0.7.1 开发构建 `270846d4`。CUDA 与 Vulkan 均核对了物理设备 UUID。所有计时串行执行，使用已有编译缓存。对照版本为架构整理前的 `e13c4f0` 和整理后的 `7722a8d`，本轮修正的计量脚本位于 `59741c9`。[逐次进程测量、误差及实际路由](../benchmarks/results/single-device-integration-5090.json)

## Lego 多视图训练

NeRF Synthetic Lego 固定 8,192 点、宽 192、16 个训练视图与 4 个留出视图，batch 4，64 次 RGB L1、反向和 Adam 更新。各组使用相同种子、视图顺序及训练/评估数据摘要，启用自动调优。每条路径各跑两个新进程，第二轮倒序。稳态取后 59 步的进程内中位数，表中区间是两次进程结果。CUDA 存储路线测相邻 CUDA event 的完成间隔，包含提交空档；CPU 存储路线测主机完成时间。训练总耗时保留前五步，整个进程还含导入、设备初始化、加载、评估、保存及退出。

| 执行路径 | 稳态 ms/更新 | 64 步训练 s | 整个进程 s | 留出 PSNR dB |
| --- | ---: | ---: | ---: | ---: |
| Warp CUDA | 5.48–6.42 | 0.48 | 4.45–4.66 | 19.58218–19.58219 |
| Forge CUDA | 7.21–7.64 | 0.78 | 5.41–6.00 | 19.58223–19.58232 |
| Forge Vulkan | 25.43–27.60 | 1.80–1.93 | 7.32–8.45 | 19.58213–19.58219 |
| Forge Vulkan + Torch CUDA（同卡共享） | 5.86–6.03 | 0.58 | 7.13–7.15 | 19.58206–19.58210 |
| Warp CPU | 358.03–366.26 | 23.36–24.48 | 27.42–28.47 | 19.58212 |
| Forge CPU | 78.62–81.76 | 5.20–5.59 | 9.08–9.75 | 19.58221–19.58223 |

起始 PSNR 为 10.7329 dB。普通 Vulkan 路径使用 CPU 张量与 CPU Adam。共享路径按批提交多视图，Vulkan 做投影、分箱、光栅和反向。Torch CUDA 直接读取共享图像，计算 L1，将像素梯度写回同一块图像缓冲，最后用 fused Adam 更新模型。共享路径的稳态接近 Warp CUDA，但两次整进程耗时均更长。这 64 步检验实际更新与留出质量，点数预算固定。

### 为何共享 Vulkan 路径快于普通 Forge 入口

在同一份 Lego 配置上只替换训练调用，四个视图、损失权重、每步一次 Adam 和 64 次更新保持一致。每种调用各跑四个新进程。表中给出稳态 ms/更新的进程中位数及范围。

| 训练调用 | 主对照 | 单视图工作区复用对照 |
| --- | ---: | ---: |
| Forge CUDA 普通逐视图光栅，Torch L1 | 7.12（6.96–8.43） | — |
| Forge Vulkan 普通逐视图光栅，CPU 张量与 Adam | 23.27（23.20–23.56） | — |
| 共享显存，整批直接 L1 | 5.95（5.89–6.17） | 5.93（5.87–6.97） |
| 共享显存，整批返回独立图像再做 Torch L1 | 6.31（6.20–6.46） | — |
| 共享显存，四次单视图直接 L1，每视图独立复用工作区 | — | 8.70（8.49–11.17） |
| 共享显存，四次单视图直接 L1，共用一个仅缓存一批的工作区 | 65.89（65.08–66.07） | — |

同样使用共享显存、直接 L1 和 CUDA Adam，四个可复用的单视图调用合为一次四视图调用后，稳态中位数由 8.70 降到 5.93 ms（约 32%）。固定整批调用，独立图像和通用 Torch L1 改为直接在共享图像上计算像素梯度，由 6.31 降到 5.95 ms（约 6%）。所有进程的留出 PSNR 为 19.58209–19.58237 dB。

普通 Vulkan 每个视图都将 Torch 需要的输出交回 CPU，再从 CPU 传入像素梯度。共享路径在同一 GPU 上成组移交图像与参数梯度；模型与相机仍会复制进共享分配。普通 Forge CUDA 和共享 Vulkan 都用 GPU 张量和 fused CUDA Adam，前者通过四次普通光栅调用建立四份反向状态，后者让四视图共用一次模型交付和一次参数梯度交付。

为检查批处理的影响，额外对照给四个单视图各自分配可跨步复用的工作区，再与整批直接 L1 按 AB/BA/BA/AB 顺序运行。两边的 L1 都直接使用共享图像。另一项对照在同一整批工作区用 `render(cameras)` 返回四张独立图像并经 Torch 自动微分回传，额外包含图像快照与像素梯度交付。如果四次单视图反向都挂在只缓存一个空闲批次的同一工作区上，还会反复创建共享缓冲，故单列这一调用方式。各项时间差均包含相应控制流与缓冲管理，不能作为单次拷贝的计时。[逐次测量与质量](../benchmarks/results/forge-multiview-l1-ablation-5090.json)

## Forge CUDA 多视图 RGB 训练

在同一张 5090 上比较 Forge CUDA 逐视图、Forge CUDA 批处理以及 Forge Vulkan 与 Torch CUDA 共享显存的批处理。三组都使用 CUDA fused Adam。沿用上面的 Lego 配置，每条路径、每个批大小各跑四个独立进程。第二、三轮反转顺序。表中取四个进程的中位数，稳态区间为各进程的最小至最大值。不同批大小使用的训练轨迹不同。

| 每步视图数 | 训练路径 | 稳态 ms/更新（范围） | 64 步训练 s | 完整进程 s |
| ---: | --- | ---: | ---: | ---: |
| 4 | Forge CUDA 逐视图 | 7.03（6.76–8.22） | 0.761 | 5.06 |
| 4 | Forge CUDA 批处理 | 6.21（5.86–8.31） | 0.731 | 5.18 |
| 4 | Forge Vulkan 共享批处理 | 5.74（5.65–5.84） | 0.549 | 5.67 |
| 1 | Forge CUDA 逐视图 | 2.35（2.22–2.48） | 0.435 | 4.77 |
| 1 | Forge CUDA 批处理 | 2.04（1.95–2.68） | 0.416 | 4.78 |
| 1 | Forge Vulkan 共享批处理 | 2.64（2.39–3.22） | 0.343 | 5.48 |

四视图时，CUDA 批处理比逐视图的稳态耗时少 11.7%，64 次更新的训练墙钟少 3.9%。四轮中三轮的稳态更快。包含加载、评估与退出的完整进程中位数增加了 0.11 s。四视图各次训练的留出 PSNR 为 19.58219–19.58236 dB。另取相同初始模型做一次四视图更新，从首步 Adam 一阶矩还原的五组梯度最大绝对差为 2.04e-10，更新后模型参数最大绝对差为 3.01e-06。

Nsight Systems 单独捕获四视图的第 12 次更新。逐视图与 CUDA 批处理的 CUDA kernel 数分别为 184 和 135。设备回主机由 4 次共 64 字节降为 1 次共 32 字节。同一追踪中，主机到设备的小拷贝由 36 次共 10,080 字节增至 52 次共 11,328 字节。批处理最初为模型和相机做 17 次设备内拷贝（459,312 字节）。直接借用模型后剩 12 次（560 字节），对应四组相机矩阵与背景。该数据直接验证了复制量下降，两个实现分开测得的稳态时间区间重叠。Vulkan 的工作区仍通过同卡外部显存移交。

该提交的单设备回归在 Python 3.14.3、Warp 1.20.0 和本地 Forge 下通过 159 项及 122 个子测试，排除 2 项涉及多卡的用例。RGB 测试覆盖保留反传、非默认 CUDA 流、非连续模型、容量扩展和运行时重置。

命令在上面的 Lego 训练命令后加 `--backend forge-cuda --cuda-rgb-batch`；逐视图对照去掉 `--cuda-rgb-batch`，Vulkan 批处理改用 `--backend forge-vulkan-cuda`。单视图组设置 `--batch 1`。[接口与适用范围](forge_multiview.md) · [各次计时、Nsight 和 Adam 误差](../benchmarks/results/forge-cuda-rgb-batch-5090.json)

## 公开算子与整理前后对照

每种组合跑 4 对新进程，版本顺序 AB / BA / BA / AB，设备遍历方向也交替。每个算子预热后采 21 次，表格取四个进程中位数的中位数，单位 ms。光栅尺寸 49×35、83 点，Flow 的 K 为 20，SSIM 使用非连续输入，KNN 使用含重复点的 1,029 点。自动调优关闭。普通 Vulkan 使用 CPU 存储。

| 公开算子 | Warp CUDA | Forge CUDA | Forge Vulkan | Warp CPU | Forge CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| `standard` | 1.633 | 3.302 | 3.264 | 1.428 | 2.297 |
| `radius_boundary` | 0.803 | 2.609 | 4.658 | 0.836 | 1.409 |
| `standard_sh_cov_torch` | 1.841 | 2.343 | 3.331 | 1.569 | 2.843 |
| `standard_sh_cov_warp_radix` | 1.788 | 2.935 | 3.821 | 1.548 | 2.775 |
| `generated` | 1.359 | 2.854 | 3.263 | 1.420 | 2.300 |
| `mip` | 2.126 | 2.912 | 3.271 | 1.588 | 2.317 |
| `flow` | 1.637 | 2.803 | 4.401 | 1.688 | 2.657 |
| `surfel` | 33.531 | 25.748 | 4.958 | 4.936 | 4.922 |
| `ssim_same` | 0.339 | 0.481 | 0.853 | 0.282 | 0.796 |
| `ssim_valid` | 0.276 | 0.459 | 0.743 | 0.174 | 0.602 |
| `knn_default` | 1.018 | 0.385 | 0.468 | 1.748 | 0.436 |
| `knn_morton` | 1.026 | 0.515 | 1.209 | 1.735 | 2.306 |

矩阵逐字段比较输出和梯度，包括整数 ID、排序相关字段与 caller 存储位置。两版五种组合均通过原有容差（浮点 atol 2e−5、rtol 3e−5），相对本轮 Warp CUDA 的最大绝对差为 3.82e−6，整数差异为零。surfel 的 2DGS 几何在各路线上均由 Torch 执行，普通 Forge Vulkan 对应 Torch CPU。

对 Warp CUDA 又以每算子 **101 次 × 4 对新进程**复测。Standard 的中位数由 1.434 增至 1.662 ms，默认 KNN 由 0.783 增至 1.317 ms，surfel 由 28.268 增至 35.926 ms；Flow 为 1.563 和 1.564 ms。Standard 与 KNN 的两版进程取值有重叠，KNN 还有明显的快慢两组。保留这三个小算子的回退信号，尚未定位原因。

配对复跑同一 Lego 训练，Warp CUDA 稳态从 4.87–4.91 到 4.72–5.09 ms/更新，Forge CUDA 从 7.16–7.20 到 6.73–8.21，Vulkan 同卡共享从 5.64–5.65 到 5.52–5.69。三条路径的区间均重叠，小算子的耗时变化在这组短训练中没有表现为方向一致的退化。

## 合成光栅的时间分布

4,096 点、128×128、13,050 个 tile 引用，RGB 反向。每个 DSL 两个独立进程，每项 31 次，以下为墙钟中位数范围（ms）。前向子阶段单独围栏采样，完整步单独计时。

| 路径 | 前向 | 反向 | 完整步 | 预处理 | 分箱 | 特征 | 渲染 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Warp CUDA | 0.816–1.166 | 0.501–0.521 | 1.310–1.574 | 0.151–0.174 | 0.395–0.476 | 0.016–0.018 | 0.175–0.218 |
| Forge CUDA | 1.847–1.880 | 0.675–0.886 | 2.610–2.718 | 0.188–0.306 | 1.546–2.201 | 0.013–0.067 | 0.239–0.310 |

Nsight Systems 另行捕获预热后的连续 3 步。Warp 发射 66 个 CUDA kernel，累计 GPU kernel 时间 1.100 ms；Forge 发射 177 个，累计 0.673 ms。两边各 3 次设备回主机拷贝，合计分别为 12 和 48 字节。Forge 另有 33 次主机到设备拷贝，合计 8,064 字节。Forge 的完整步更慢，同时 kernel 累计用时更短；分箱的提交次数、临时缓冲与主机等待值得优先定位。追踪样本独立于上表墙钟数据。

再用 8,192 点、192×192、39,780 个 tile 引用测 Forge 的 RGB + 深度反向。每个架构两个进程，每次 15 个样本；每个公开步样本连续运行 4 次再等待完成。CUDA 自动选择 warp32，Vulkan 自动选择 pixel。排序探针从相同的未排序键值回放，两种架构的输入摘要相同。

| Forge 后端 | 公开步 ms | 从 CPU 输入到 CPU 结果 ms | 设备常驻 4 个 kernel ms |
| --- | ---: | ---: | ---: |
| CUDA | 2.839–2.911 | 4.465–4.504 | 0.429–0.524 |
| VULKAN | 8.434–8.647 | 8.671–8.686 | 0.842–0.847 |

普通 Vulkan 公开步约为 CUDA 的 3 倍。四个设备常驻 kernel 单独测量，包含渲染、像素反向、投影反向与协方差反向。跨架构半径完全一致；Vulkan 的 110,592 个颜色分量中有 1 个超过此探针更严格的 `2e-6 + 3e-5 × |参考值|` 阈值，最大绝对差 6.10e−5，颜色相对 L2 为 6.12e−7。其余输出与梯度均在该阈值内。

## Truck 稠密窗口

Truck 30K checkpoint 含 2,130,855 点，在 979×546 画布的 192×160 窗口上测 RGB、L1 + SSIM 和六组梯度。每个进程交错测量 8 块，每块 12 步，第二个进程反转视图与方法顺序。表格为两个进程各自块均值的中位数范围（ms）。此项固定参数以反复测同一窗口。计时前验证 Warp 通用与 RGB 反向各自实际发射的 kernel，两个窗口的 Forge 自动反向均选 `warp32_subgroup`。

| 视图 | 入选点数 | Warp 通用 | Warp RGB | Forge warp32 | Forge 强制 subgroup | Forge auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 000012.jpg | 132,549 | 3.684–3.843 | 3.012–3.081 | 4.705–4.765 | 4.201–4.235 | 4.370–4.567 |
| 000137.jpg | 112,165 | 3.062–3.241 | 2.440–2.603 | 4.883–5.330 | 3.909–4.076 | 3.714–3.997 |

两组窗口都复现了 Warp RGB 相对通用反向、Forge 自动相对固定 warp32 的优势。Forge 自动与 Warp RGB 的 loss 绝对差小于 3.3e−7；逐字段梯度和两组实际调用的内核标识见 JSON。该实验支持现有工作负载路由。

## 回归测试

同一张 5090 和本地 Forge 开发构建下，Python 3.14.3 + Warp 1.20.0 通过 158 项和 122 个子测试。替换为 Warp 1.12.1 后通过 156 项和 90 个子测试，2 项需要 bounded radix 的测试按能力跳过。两轮均排除切换 CUDA 卡和模拟多卡序号的两项用例。默认 Warp 的 CPU、CUDA 公开入口在禁止导入 Forge 的新进程中验证。隐藏 GPU 后，省略后端的训练示例完成了两次 CPU 更新，显式选择 Forge CPU 也完成了同样检查。

## 复测入口

将运行环境指向本地开发版 Forge。以物理 UUID 核对 CUDA 与 Vulkan 的设备选择，运行一个进程后再启动下一个。公开矩阵的 `--devices` 默认为五种组合。以下命令从仓库根目录运行。PowerShell 下先设置 `$env:PYTHONPATH="$PWD;$PWD/tests;$env:PYTHONPATH"`，保留原有本地 Forge 路径。下面每行测一轮，交换版本或设备顺序可复测上面的区间。

```sh
python benchmarks/dsl_devices.py --repeats 21 --output operators.json
python benchmarks/dsl_microbench.py --dsl warp --repeats 31 --output warp.json
python benchmarks/dsl_microbench.py --dsl forge --repeats 31 --output forge.json
python benchmarks/forge_rtx5090_gap.py --arch cuda --route auto --io resident --samples 15 --host-endpoints --snapshot cuda.pt --output cuda-gap.json
python benchmarks/forge_rtx5090_gap.py --arch vulkan --route auto --io resident --samples 15 --host-endpoints --reference cuda.pt --output vulkan-gap.json
python benchmarks/truck_rgb_adjoint.py CHECKPOINT IMAGES --blocks 8 --repeats 12 --output truck.json
python examples/fit_multiview.py LEGO OUTPUT --points 8192 --width 192 --train-views 16 --test-views 4 --batch 4 --steps 64 --seed 64 --seed-selection all --auto-tune
```

最后一行也用于检验无配置默认选择。复测其他训练路径时添加 `--backend` 并指定新的输出目录；Truck 第二轮加 `--reverse`。Nsight Systems 的独立取样入口为 `benchmarks/dsl_microbench.py --dsl warp|forge --nsight`，捕获区间选择 `cudaProfilerApi`。
