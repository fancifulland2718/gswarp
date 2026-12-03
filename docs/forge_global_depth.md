# RTX 5090 上的无桶光栅路径

在 Forge 的标准 3DGS 接口设置 `binning_sort_mode="global_depth"`，即可让每个像素遍历同一份按深度稳定排序的 Gaussian ID。该路径也供使用相同光栅器的 Generated、Mip 和 Flow 使用。默认配置继续使用 tile 分桶。

```python
settings = settings._replace(binning_sort_mode="global_depth")
color, radii, meta = gswarp.rasterize_gaussians(**inputs, raster_settings=settings)
```

投影保留每点的屏幕覆盖边界，跳过 tile 计数、配对前缀和、配对展开和区间构建。Torch 筛出覆盖边界非空的点，按深度稳定排序，等深度点保持输入顺序。排序在输入张量所在设备执行，本次 Vulkan 使用 CPU Torch，CUDA 使用 CUDA Torch。像素遍历全局 ID，按所在 16×16 区域即时执行原覆盖条件，包括扫带取整、三倍标准差边界和 alpha 剔除。前向与有桶逐像素路径共享颜色合成、Flow 贡献记录和提前终止代码。反向用前向保存的全局列表位置逆序重放。[实现](../gswarp/_internal/backends/forge/tiles.py) · [前后向状态](../gswarp/_internal/backends/forge/standard.py)

## 整步耗时

同一张 RTX 5090，物理 UUID 为 `a69ec1380e308d1ee2994a0f2a2a6645`。Python 3.14.3、Torch 2.11.0+cu130、Forge 0.7.1 build 2。固定 CPU 随机种子生成输入，尺度倍率为 2，每八个点中有一个被赋予相同深度，覆盖策略为 `accutile_sweep`。用公共接口测 RGB/深度损失前向与六个输入梯度反向，计入可见点筛选、排序及各后端正常的 Torch 边界成本。

下表比较相同逐像素算法。有桶使用 `warp_radix`，Vulkan 使用默认驻留状态。每个进程先预热，各路径交替计时，每个样本四帧，末尾同步。新进程顺序为 CUDA、Vulkan、Vulkan、CUDA，第二轮反转样本内的测试顺序。每格是两个进程各 7 个样本的中位数范围，单位 ms/帧。各进程启动前的 GPU 利用率快照均为 0%。[逐样本数据](../benchmarks/results/forge-global-depth-rtx5090.json)

| 点数 | 分辨率 | CUDA 有桶 | CUDA 无桶 | Vulkan 有桶 | Vulkan 无桶 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | 32×32 | 1.64–2.00 | 1.54–1.84 | 2.34–2.49 | 2.00–2.02 |
| 64 | 64×64 | 1.56–1.74 | 1.52–1.69 | 2.60–2.92 | 2.09–2.20 |
| 512 | 64×64 | 1.54–1.78 | 1.53–1.66 | 2.99–3.20 | 2.42–2.70 |
| 512 | 192×192 | 1.56–1.65 | 1.50–1.54 | 4.21–4.94 | 3.45–3.92 |
| 1,024 | 192×192 | 1.66–1.70 | 1.53–1.54 | 4.35–4.70 | 3.87–4.03 |
| 2,048 | 192×192 | 1.72–1.74 | 2.27–2.32 | 5.67–12.55 | 5.40–8.41 |
| 4,096 | 192×192 | 1.83–1.98 | 5.52–5.65 | 7.98–8.27 | 9.47–9.88 |
| 8,192 | 192×192 | 1.91–2.03 | 9.02–9.07 | 8.93–9.49 | 14.20–14.75 |

Vulkan 的 2,048 点首轮有较大波动。另开两个独立进程，各取 13 个样本，只复测 2,048 和 4,096 点。2,048 点有桶为 5.94–5.96，无桶为 5.31–5.51；4,096 点有桶为 7.40–8.27，无桶为 8.85–9.69。CUDA 另测默认的 warp32 有桶实现，8,192 点的两轮中位数均为 1.96 ms。

在 8,192 点场景，有桶共存 39,780 个配对，144 个 tile 平均各有约 276 个候选。无桶只存 8,192 个 ID，但每个像素可扫描的列表增至 8,192 项。提前终止影响实际访问量。按两组进程中位数取平均，无桶在 CUDA 和 Vulkan 上的整步耗时分别是有桶逐像素实现的 4.59 倍和 1.57 倍。小场景中，省下构造 tile 列表的开销则能缩短整步时间。以上交叉区间只适用于这组分辨率、点分布与覆盖面积。

## 一致性

- **同一后端的有桶与无桶。** 八个场景、两个后端，七项前向输出逐元素相同，六个输入梯度最大绝对差为 2.43e-8 以内。CUDA 回归同时检查三种覆盖策略、同深度高遮挡、裁剪边界、空输入、全裁剪以及逆序反传的多个活图。与 Warp CUDA 的短算例还核对了 SH、预计算协方差、Generated、Mip、Flow；Flow 贡献者 ID 完全相同。
- **无桶 Vulkan 与无桶 CUDA。** 在逐元素容差 `atol=2e-6, rtol=3e-5` 下，前五组均通过。2,048 点和 4,096 点各有一个像素的 RGB 三个分量、深度及 alpha 越界；4,096 点另有三个梯度元素越界。8,192 点有一个 RGB 分量越界。所有场景的半径相同，六种梯度的跨 API 相对 L2 最大值为 7.07e-5。
- **阈值复核。** 两个新增越界像素的 tile 候选 ID 哈希在两个后端完全相同。将各后端投影代入同一 FP64 公式后，2,048 点场景像素 (155,97) 的点 1545 得到 alpha 0.00392154694 / 0.00392158037（CUDA / Vulkan），RGB 最大绝对差 0.0010174。4,096 点场景像素 (112,22) 的点 3137 得到 0.00392155968 / 0.00392157061，RGB 最大绝对差 0.0006668。两者均跨越 1/255，且同一后端的有桶输出也有同样的跨 API 差异。8,192 点的像素已有独立复核。[8,192 点阈值诊断](forge_gap_rtx5090.md)

## 复现

在 Forge 与 Warp 配置下，全套回归重跑各通过 101 项。首次 Forge 全套运行的 CUDA 侧流缓存清理测试曾返回错误的可见性掩码，该项单独复测通过，随后整套复测也通过；偶发失败的原因仍待确认。

```powershell
$env:TI_VISIBLE_DEVICE = '1'
python benchmarks/forge_global_depth.py --arch cuda --snapshot global-cuda.pt --output cuda.json
python benchmarks/forge_global_depth.py --arch vulkan --reference global-cuda.pt --output vulkan.json
python benchmarks/forge_global_depth.py --arch vulkan --reverse --reference global-cuda.pt --output vulkan-reverse.json
python benchmarks/forge_global_depth.py --arch cuda --reverse --output cuda-reverse.json
python benchmarks/forge_global_depth.py --arch vulkan --points 2048 4096 --samples 13 --output vulkan-mid.json
python benchmarks/dsl_devices.py --devices warp-cuda forge-cuda-global forge-vulkan-global --repeats 2 --output parity.json
```

基准会核对 Forge 与 Torch 选择的物理设备 UUID。本机的 Vulkan 设备序号为 1。
