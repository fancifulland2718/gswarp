# 同一张 RTX 5090 上的 Forge Vulkan 与 Forge CUDA

下文记录改动前的诊断。分支随后实现了分桶与像素状态的跨前反向驻留，新的同卡对照同时测量公开接口和 CPU 端点。[驻留实现与复测](forge_vulkan_checkpoint.md)

两个进程报告相同的物理设备 UUID `a69ec1380e308d1ee2994a0f2a2a6645`，驱动 610.88。以下实验只使用这张卡。公开 Vulkan 路径主要缺少能贯穿分桶、光栅、Torch 损失和反向传播的设备存储边界。设备具备 32-lane subgroup、shuffle、FP32 原子加和稳定排序。将 CUDA 的协作遍历移植到 Vulkan，只改善了部分驻留 kernel 的时间。[可复现基准](../benchmarks/forge_rtx5090_gap.py) · [原始数据](../benchmarks/results/forge-gap-rtx5090.json)

## 对齐计算和输入输出

在 `aa51d5f` 的 gswarp 上使用 Python 3.14.3、Forge 0.7.1 build 2、Torch 2.11.0+cu130。固定 8,192 个点、192×192 图像与 39,780 个 Gaussian–tile 配对，执行 RGB 与深度损失反向。每种算法在独立进程中正序、逆序各测一次。表中是两次进程中位数的范围，单位 ms/帧。公共路径和驻留路径每个进程均有 13 个样本，主机端点另做 9 样本的交错测量。**本轮有其他进程使用该 GPU**，各计时进程启动前采样的 GPU 利用率为 62%–91%。耗时反映共享负载，上一轮独立的四视图结果保留在[硬件分流记录](forge_raster_hardware.md)。

| 比较边界 | RTX 5090 CUDA | RTX 5090 Vulkan |
| --- | ---: | ---: |
| 公开接口，逐像素，同一公式 | 3.40–3.80 | 15.07–15.39 |
| CPU 输入、CPU 结果就绪，逐像素 | 3.29–5.76 | 14.50–15.39 |
| 同一组逐像素计算，四个相连 kernel 全部驻留 | 0.70–0.85 | 1.39–1.44 |
| 同一组 32-lane 协作计算，四个相连 kernel 全部驻留 | 1.49–1.64 | 1.35–1.39 |

第一行使用各后端原有的 Torch 张量接口。第二行每帧从相同的 CPU 点、颜色和相机张量开始，所有公开结果和六个梯度都返回 CPU，帧末等待完成。CUDA 在两端显式传输张量，全链中间值留在设备。两行是独立进程，应直接横向比较。后两行从已排序的点列表和已知像素损失梯度开始，依次运行光栅前向、光栅反向、投影反向和协方差反向，六处中间绑定逐一检查，同一轮的零填充计入时间。四个 kernel 的计时排除了前向投影、分桶、Torch 损失和张量回读，无法直接用于预测完整驻留整步耗时。

## 哪些数据在往返

当前 gswarp 的 CUDA 后端借用 CUDA Torch 指针，Vulkan 后端接收 CPU Torch 张量。基准用 Forge 的公开 DLPack 接口实际导入同一张卡上的 Torch CUDA 张量。CUDA kernel 成功修改原存储，Vulkan 返回 `the current backend cannot import DLPack storage without copying`。安装的 Forge 在 Windows 提供两种相关互操作能力：

- Vulkan 导出的专用缓冲及一对信号量可供 CUDA 运行时导入。
- Vulkan 运行时可导入带 `opaque_win32` 句柄、双信号量及 ready gate 的专用缓冲，使用范围为固定的独立 Graph 执行域。普通 Torch CUDA 张量缺少该描述符及交接协议。这次验证了运行时能力报告和 DLPack 实际行为，外部缓冲 Graph 入口尚未用 gswarp 的光栅链实跑。[NVIDIA 外部资源互操作](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html)

固定视图的 Vulkan 公共调用有 7 次 gswarp 的 DSL kernel 提交。下表按传给 external-array ABI 的参数大小和实际调用批量回读的目标大小计数。重复参数按每次绑定计算，其中含模板关闭时的占位参数。这是应用层字节数，物理 PCIe 流量需另测。

| 阶段 | CPU 张量绑定字节 | 显式设备→CPU 结果字节 |
| --- | ---: | ---: |
| 前向投影 | 458,880 | 688,128 |
| 发射配对、排序并导出区间 | 458,752 | 160,272 |
| 光栅前向 | 712,620 | 1,032,192 |
| 光栅、投影及协方差反向 | 2,437,788 | 557,056 |
| 合计 | **4,068,040** | **2,437,648** |

21 个目标张量分四批回读。只看可由同一帧持有的内部状态，tile 区间和排序点 ID 共 160,272 B，回读后又用于光栅前向和反向。每像素的 `last` 和透射率共 294,912 B，回读后又用于光栅反向。这两组就对应 455,184 B 内部回读及 615,456 B 后续主机参数绑定。可先让这四个张量随 Autograd 图持有，直到最后一个消费者运行结束。

Nsight Systems 在预热后的 12 帧上另行采集，计数包含范围末尾的一次整体同步。CUDA 使用默认协作算法，Vulkan 使用默认逐像素算法。CUDA 的 CUPTI 记录了 12 次设备到主机拷贝，合计 **96 B**，与每帧读取一个 64 位配对数一致。另有 84 次主机到设备拷贝，共 27,744 B。Vulkan 记录 **133 次队列提交、122 次 fence 等待**。按前向投影、分桶、光栅前向、完整反向划分，等待次数依次为 19、48、24、30，范围末尾另有 1 次。这份 Vulkan 采集窗口提供 CPU API 证据，未取得可用于逐项分摊 DMA 与着色器时间的 GPU 记录。

## 排序、扫描和协作遍历

- **排序有可执行的等价路径。** 两边把同一份 39,780 个打包键与点 ID 放进设备数组，复用 `PreparedSortPlan`，每次恢复原输入。两边的输入哈希相同，64 位键及 32 位 payload 的结果逐项符合 CPU 稳定排序。逐像素配置的两个进程中，CUDA 为 0.49–0.90 ms，Vulkan 为 0.69–0.71 ms。这里的计时包含提交和完成等待。
- **扫描要和动态长度消费一起看。** 对同一份 8,192 个计数，两个后端的驻留 64 位 inclusive scan 均逐项正确。上述两个进程中 CUDA 为 0.05–0.11 ms，Vulkan 为 0.42–0.67 ms。公共接口两边都要取得精确配对数，Vulkan 当前先把整组计数交给 CPU Torch。已有的 `DeviceExtent` 工作区可以表达有界长度，要节省跨阶段同步还需要下游直接消费有效前缀。[动态长度工作区](forge_dynamic_binning.md)
- **在这张卡上能执行同一个协作算法。** Vulkan 报告 subgroup 大小 32，支持 compute ballot、算术、普通及相对 shuffle、原生 FP32 原子加。安装版的 `ti.simt.subgroup` 没有直接的 ballot 函数。基准检查实际 lane 排布，随后用位掩码的 `reduce_or` 实现 ballot，使用 subgroup shuffle 编译 gswarp 原有的 CUDA 32-lane 遍历及伴随公式。Vulkan 驻留光栅前向由 0.48–0.56 降至 0.40–0.42 ms，反向由 0.63–0.64 变为 0.44–0.62 ms。公开整步逐像素为 15.07–15.39 ms，协作变体为 15.67–17.99 ms。这个变体只在诊断进程中启用。[Khronos subgroup 能力查询](https://docs.vulkan.org/guide/latest/subgroups.html)

## 数值边界

四个驻留 kernel 的 15 项输出均对照本设备公开路径，最大绝对差为 4.10e-8。跨 API 时半径完全一致，六个梯度的最大相对 L2 误差为 2.16e-6 以内。相对 CUDA 逐像素输出，Vulkan 的 110,592 个 RGB 分量中有一个超过逐元素容差 `atol=2e-6, rtol=3e-5`，绝对差为 6.10e-5。像素 `(64,129)` 的 657 个候选 ID 顺序与最后贡献位置均相同。把两边各自的投影结果代入相同的 FP64 高斯公式，点 8156 的 alpha 在 CUDA 输入上为 0.00392156365，在 Vulkan 输入上为 0.00392160160，位于剔除阈值 1/255 的两侧。两种 Vulkan 遍历都出现这个差异。

## 复现

在本机 `vulkaninfo` 的枚举中 5090 为设备 1。基准会用 UUID 再核对 Forge 与 Torch 选择的物理设备。先在一个进程保存 CUDA 逐像素参考，再在另外的进程读取。切换 `--route pixel|cooperative` 可对比相同的遍历方式。

```powershell
$env:TI_VISIBLE_DEVICE = '1'
python benchmarks/forge_rtx5090_gap.py --arch cuda --route pixel --samples 13 --snapshot cuda-ref.pt --output cuda.json
python benchmarks/forge_rtx5090_gap.py --arch vulkan --route pixel --io device --samples 13 --reference cuda-ref.pt --output vk.json
python benchmarks/forge_rtx5090_gap.py --arch vulkan --route cooperative --io device --samples 13 --reference cuda-ref.pt --output vk-coop.json
python benchmarks/forge_rtx5090_gap.py --arch cuda --route pixel --host-endpoints --reference cuda-ref.pt --output cuda-host.json
python benchmarks/forge_rtx5090_gap.py --arch vulkan --route pixel --io device --host-endpoints --reference cuda-ref.pt --output vk-host.json
nsys profile --trace=vulkan,cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none -o vk-trace python benchmarks/forge_rtx5090_gap.py --arch vulkan --route pixel --io device --samples 2 --trace --output traced.json
```

Nsight 对 CUDA 使用 `--trace=cuda,nvtx --arch cuda --route cooperative`，其中后两项传给 Python 基准。导出 SQLite 后，时间窗口取 `NVTX_EVENTS.text='gswarp.traced_frames'`。分阶段的 CPU API 计数取完全位于对应 `gswarp.stage.*` 范围内的事件。
