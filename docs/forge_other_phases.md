# Forge 其他训练阶段的性能检查

2026-12-08，单张 RTX 5090、Python 3.14.3、本地 Forge stage-v2。gswarp 基线 1f86e50。
Vulkan 调用准备与训练器 PLY 序列化分别测量，两类收益不相加。

## Vulkan：小输入合并到首次上传

标准 ResidentFrame 在准备阶段声明本帧稍后读取的相机位置和背景，下一次提交将符合条件的
普通连续输入并入投影的成组上传。实际 kernel 读写声明优先；版本改变仍会重新上传。
共享原生视图、非连续输入、自定义阶段及原有不支持驻留的情况保留既有路径。
没有跨帧缓存相机值，也没有延长原生访问会话。默认启用，GSWARP_FORGE_PREFETCH_STATIC=0 可作对照。

Nsight Truck 第 5021–5040 步：信号与等待各 280→260 次，队列提交 729→669 次；差异全部
在 render，loss/backward 操作次数不变。复制次数和字节数完全一致。每帧实际少一组交接：
背景的 12 字节复制并入首次上传；当前相机位置 stride=4，非连续，仍走原路径。
通用连续输入合同的两组潜力不能写成 Truck 已测结果。

固定最终模型、四相机、80 步块、ABBA/BAAB 两进程，包含 RGB L1+DSSIM 完整前反向，
不含 Adam、增密和数值回读。两种 arm 的实际光栅路由一致。

| 场景 | 原准备 ms/步 | 合并上传 ms/步 | 均值下降 |
| --- | ---: | ---: | ---: |
| Lego | 8.431 | 8.288 | 1.70% |
| Chair | 8.350 | 8.256 | 1.12% |

四个进程的图像、损失、六组模型梯度均通过原容差；固定块 NVML 和 Torch 峰值显存相同。
同一个第 5000 步 checkpoint 恢复 301 步，含 SH3、Adam 和三次增密：两次净训练均值
4.436→4.407 秒（−0.66%），单次结果有交叉。这不是大幅完整训练提升，也不外推到 30K。
四次 Torch reserved 峰值均为 4672 MiB，allocated 差异不足 0.12 MiB；NVML 候选峰值
未超过基线，动态轨迹及采样仍影响瞬态峰。

## 保存：删除逐点 Python 对象构造

本地训练器 save_ply 原先把整个 N×62 数组逐行转成 tuple，再复制到结构化数组。
现在直接使用紧凑 float32 数组的结构化视图，保持字段顺序、字节序、法线、SH 展平与文件头。
只修改 scene/gaussian_model.py 的这一个转换，保留 GPU 下载、曝光保存和其他既有改动。

| 冻结模型 | CPU 准备及写出，原→新 | 进程内存峰值，原→新 |
| --- | ---: | ---: |
| Lego，300831 点 | 1.025→0.059 秒 | 984→176 MiB |
| Truck，2048170 点 | 7.560→0.477 秒 | 6.34→0.98 GiB |

每规模各四个旧/新独立进程，ABBA/BAAB 顺序。收益来自准备阶段；Truck 写盘本身约
0.288→0.296 秒，没有加速。此表不含 GPU 下载，不是 fsync 持久化时间。16 个输出与原始
PLY 的文件、字段位模式及文件头一致；24 个小检查覆盖空数组、SH0/SH3、不同布局、
f64→f32 和特殊浮点值。

实际调用修复后的训练器，从 CUDA 上的 2048170 点模型保存用时 0.776 秒，含下载和写出，
文件 SHA256 与原 PLY 完全相同。四个实际恢复训练窗口的保存范围为 0.656–0.759 秒；
它们没有与旧保存路径做同模型配对，独立 CPU 实验才是保存加速的因果证据。

## 其余阶段与验证

- Vulkan collect 在十步主机采样里共约 0.169 ms，不是主要耗时。标准训练未使用
  RGBAdjointGraph，不能把开销归于其重绑定。
- SSIM 私有结果驻留已有历史对照，虽减少复制，但完整步收益不稳定，本轮未重新采用。
- 恢复前仍存在点云/KNN 初始化随后被 restore 覆盖的工作；初始化总时间还包含相机加载，
  未独立量化其中可省成本，不将整个初始化时间视为可删除收益。
- 停止增密后的屏幕代理梯度需求仍可由训练器收紧，本轮没有改变公开梯度合同。

40 项 CPU/mock 合同、真实 Vulkan 多活图/侧流/回退/保留图/reset 生命周期检查通过；
可复现基准也实际运行并通过数值检查。GPU 作业均串行且监控 foreign=[]。上一轮末态 Truck
少数梯度超容差记录保留，本轮按用户要求不展开，也没有改写为通过。

[性能、显存曲线与 Nsight 证据](../benchmarks/results/forge-other-phases-5090.json) ·
[保存原始结果](../benchmarks/results/ply-save-5090.json) ·
[训练器窄补丁](../benchmarks/patches/graphdeco-ply-save.patch) ·
[补丁身份](../benchmarks/patches/graphdeco-ply-save.manifest.json)

可复现入口：benchmarks/benchmark_forge_frame_prefetch.py（固定模型完整光度步）和
benchmarks/benchmark_ply_serialization.py（CPU 保存对照及 --check-semantics）。
它们只写指定的新输出路径；完整训练仍使用 benchmark_standard_training.py。

![阶段与显存对照](../figures/forge-other-phases-5090.png)
