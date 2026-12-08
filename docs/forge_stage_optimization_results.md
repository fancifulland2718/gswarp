# Forge 阶段优化结果与证据边界

2026-12-08。本记录汇总本轮已经完成的测试。屏幕梯度需求接口已完成七项固定输入对照，同 Program 的 Vulkan binding frames 已通过 12 项合同回归；Graph v3 的 68 个观测全部通过，但没有完整步加速。更新后的八项标准训练阶段已完成并生成曲线；主要收益是减少显存占用，计算时间基本持平，仍保留少量 Truck 梯度容差延期项。测试使用 Python 3.14、单张 NVIDIA GeForce RTX 5090；Vulkan 与 Torch 的物理设备 UUID 已核对。本轮主要是指定阶段短批和固定模型对照，没有新增 30,000 步全量训练结论，也没有多卡结论。

本地证据根目录：

- `P = C:/Users/Administrator/Documents/Codex/2026-12-03/wo-m/work/full-training-routing-5090`
- `R = P/stage-optimization-round2`
- `T = D:/new_test_gswarp/gaussian-splatting`

已有执行计划见 [forge_stage_optimization_plan.md](forge_stage_optimization_plan.md)。本文件记录测量结果和限定范围，不另建任务状态系统。

可随仓库保存的紧凑证据见 [forge_stage_optimization_evidence.json](forge_stage_optimization_evidence.json)，包含原生构建身份、训练器窄范围改动身份、七项固定输入对照、recipe v3、四组标准阶段结果和统计规则。它索引上面的本地原始数据，不替代原始日志、逐项错误记录或曲线。

## 已完成结果

| 项目 | 观察到的结果 | 当前处理 |
| --- | --- | --- |
| CUDA primitive 历史扩容块退役 | 独立增长探针批末实际显存少 8 MiB；普通提交无新增同步，持久 Graph 和稳定排序正确性通过 | 保留限定路径的退役实现 |
| 标准训练中的原生退役 | Truck 增密阶段训练边界少 36 MiB；固定点数阶段少 48 MiB | 保留；不宣称单次短批证明稳定吞吐提升 |
| 几何反向融合 | 固定模型的收益较小；Vulkan 5k 强制融合有回退信号；末轮标准配置计算时间基本持平，CUDA 训练边界少 166/96 MiB，Vulkan 晚阶段 NVML 全程峰少 48 MiB | 默认 auto：CUDA 允许融合，Vulkan 仅 no-screen 时允许；CPU 默认独立路径 |
| 前向块级 vote | 未建立稳定、可复现的完整步收益 | 撤回生产候选，保留实验源与记录 |
| 普通 Graph / 正式 recipe 调优 | 正式 v2 的候选比普通 Graph 慢 0.13%；独立进程反序复测慢 1.68%；补齐能力后 v3 仍约慢 0.13% | 不支持默认开启，保持 `GSWARP_FORGE_STAGE_GRAPH=0`；Graph 仍是显式可选能力 |
| 旧 auto 阶段验证 | 训练器在 15k 后仍请求屏幕梯度，Vulkan 未进入预期 no-screen 分支 | 保留原始结果；其“晚阶段 no-screen 路由已验收”解释无效 |

## 来源与原生构建身份

gswarp 基线源在 `R/baseline-gswarp` 冻结，初始仓库 HEAD 为 `6d80c88`。每次测试以自身 JSON 的 `source_sha256`、checkpoint 哈希和加载路径为准；HEAD 不能代替包含未提交修改的源码身份。阶段训练使用同一 `run_standard_phase.py`，其 SHA256 为 `887dadc9162d4d4512146939bf816f889f05844e84fdd25a0abcebe1088f421d`。

两个 Forge manifest 的 source 字段不同，已进一步核对，不能直接把它们当作两个完全不同的运行时算法版本：

| 包 | manifest source | `taichi_runtime.dll` SHA256 |
| --- | --- | --- |
| 旧 `P/forge-memory-demand-stage-v2` | `11c37ede7595b2c0a1aa40dbe6020e2b69609496`，同时记录了当时 dirty 源码 | `f78f4be769510d9f03779e124089105cfb87dd14c750d86875f07b1cc65c2412` |
| 候选 `R/forge-runtime-candidate` | `090a38e6d60119506363da4f8cfbdde33d2f9101` 加工作区退役补丁 | `f7adb90dd16c5d324b840fb981e5c184f5da04212f27fe03b4b1fe36fc3940b1` |

`11c37ede... → 090a38e6d...` 只有 CUDA random-state prepare 这一个提交。旧 manifest 已记录该提交涉及的全部六个原生运行时代码文件；其工作副本哈希与 `090a38e6d...` 的相应内容一致，部分文件需按记录中的 CRLF 比较。两个文档也一致。`tests/cpp/llvm/runtime_initialization_test.cpp` 的哈希不同，不能声称整棵源码树一致，但该测试文件不参与本次 `taichi_runtime` 构建。

`R/hierarchical_ptx.before.cpp` 与旧 manifest 的 `cpp_sha256=a26501343ced9f1c457b75d462db2e009452cb631b938ae808536ba3379ae91e` 完全一致，与 `090a38e6d...` 的对应源文件仅换行形式不同。`R/native-build.log` 只记录重编 `hierarchical_ptx.cpp.obj` 和重链。候选 runtime 包与旧包逐文件比较，排除 `__pycache__` 后 57 个文件逐字节一致，唯一变化是 DLL。结合冻结 Python/训练器/数据的 native-only 对照，这条构建链支持将本轮原生候选的效果归于退役变更，而非再次计入 random-state 修复；它不等于任意两个同版本安装包都可互换。

来源：[旧构建身份](../../full-training-routing-5090/forge-memory-demand-stage-v2/native-build-identity.json)、[候选构建身份](../../full-training-routing-5090/stage-optimization-round2/forge-runtime-candidate/native-build-identity.json)、[原生构建日志](../../full-training-routing-5090/stage-optimization-round2/native-build.log)、[隔离分析](../../full-training-routing-5090/stage-optimization-round2/native-only-isolation.json)。正式 recipe v2 还通过已加载句柄的 `GetModuleFileNameW`、loader locator 和 DLL 哈希核验实际加载路径，不仅检查磁盘上存在什么文件。

Forge 的两项变更已在 `D:/taichi` 分别本地提交：`f6d492495`（Retire superseded CUDA primitive workspaces on the ordered stream）和 `1e676deb1`（Support Program ndarray views in Vulkan immutable binding frames）。测量继续引用对应 stage 的实际文件哈希；提交标识不会追溯替换旧结果中的运行库身份。

## CUDA 工作区回收

限定范围为普通 primitive 工作区、legacy default stream、支持 memory pool 且存在异步释放符号的设备。扩容时在最后一次使用之后排队退役旧块；稳定容量的提交不新增分配、事件查询或主机等待。非默认流、CiG 等未满足合同的路径保持保守保留；持久 Graph 使用独立固定工作区，不能释放仍被录制引用的地址。

增长探针按 65,536 → 262,144 → 1,048,576 元素提交，结果如下：

| 指标 | 修改前 | 候选 |
| --- | ---: | ---: |
| 最后一级仍归工作区持有的字节 | 27,611,136 | 21,037,056 |
| 正常批末观测到的 driver 增长量 | 30 MiB | 22 MiB |
| 五个温热批次完成耗时中位数 | 0.29764 ms | 0.28743 ms |
| 普通提交同步/等待计数增量 | 0 | 0 |

批末 `cuMemGetInfo` 与 NVML 快照支持 8 MiB 的实际占用差；keys 和稳定 payload 排序精确一致，旧持久 Graph 在普通工作区扩容及清理后仍能回放。`allocated_bytes` 只描述仍持有的容量，排队退役不代表显存已经物理归还。锁采样次数增长也不是同步增长；同步断言只比较 program sync、completion poll/wait 和 backend wait。

来源：[before](../../full-training-routing-5090/stage-optimization-round2/cuda-retire-before.json)、[after](../../full-training-routing-5090/stage-optimization-round2/cuda-retire-after.json)、[探针合同与边界](../../full-training-routing-5090/stage-optimization-round2/cuda-candidate/README.md)。这是容量与生命周期探针，不应把其中约 3.4% 的计时差直接外推为训练加速。

## Truck 标准训练阶段与显存归因

输入固定为 `P/goal-final-truck-forge-cuda/chkpnt5000.pth` 和 `chkpnt15000.pth`，分别恢复到 5,301 和 15,101 步。相同 seed=0、分辨率=1、SH、L1+DSSIM、Adam、增密/裁剪、质量评估和日志口径；避免为测试额外保存大量 PLY。完整配置在每个 run 的 `jobs.json` 和逐 job provenance 中。

`truck-round2-a` 与 `truck-round2-b` 是顺序相反的两轮 baseline/combined 对照；`native-only-a` 保持冻结 gswarp 包和旧 Python frontend，只更换已核验的原生库，geometry/graph 等候选关闭。native-only 只有一轮，因此内存隔离与吞吐显著性的证据强度不同。

| 阶段 | native-only 训练边界占用变化 | 循环大区间 NVML 中位数变化 | 全进程 NVML 采样峰变化 | combined 训练边界/全进程采样峰 |
| --- | ---: | ---: | ---: | ---: |
| 5000 → 5301 | 扩容后的相同边界 −36 MiB；评估后 −56 MiB | −56 MiB | −194 MiB，仅单轮瞬态观察 | 两轮均 −166 MiB |
| 15000 → 15101 | −48 MiB | −48 MiB | −48 MiB | 两轮均 −96 MiB |

早阶段 −194 MiB 的采样峰不能解释成退役逻辑固定回收了 194 MiB；稳定可对齐的训练边界证据是 −36 MiB。晚阶段 combined 相对 native-only 再少约 48 MiB 的边界/峰值占用，但两者循环 NVML 中位数相同。早阶段 combined 在评估后反而比旧 baseline 多 52 MiB，而 native-only 少 56 MiB，说明阶段生命周期不同，不能用一个总数线性拆分整次运行的收益。

native-only 的早阶段 `train_compute_s` 为 3.34578 s，旧两轮为 3.53418/3.27783 s，分别变化 −5.33%/+2.07%；晚阶段为 1.79018 s，对照 1.81260/1.80281 s，变化 −1.24%/−0.70%。普通 GPU step 每轮仅 3/2 个可用样本，不据此宣称稳定加速。完整循环仍包含质量评估和排空；晚阶段 native-only 循环略慢的记录也保留在原表中。

native-only 早阶段相对两个 baseline 的 held-out PSNR 差为 +0.00022/+0.01478 dB，点数差 +43/−57；晚阶段 PSNR 差约 −0.000059/−0.000009 dB，点数相同。日志未记录非有限值不等于未采样的参数和梯度全部通过有限性检查。

来源：[native-only 汇总](../../full-training-routing-5090/stage-optimization-round2/native-only-summary.json)、[第一轮曲线与逐项对照](../../full-training-routing-5090/stage-optimization-round2/truck-standard-phases/truck-round2-a/analysis/comparison.json)、[反序轮](../../full-training-routing-5090/stage-optimization-round2/truck-standard-phases/truck-round2-b/analysis/comparison.json)。曲线保存在相同 `analysis` 目录的 `curves.csv` 与各阶段 PNG/SVG 中。

## GPU 频率纠偏与几何融合

早期四相机对照在 CPU 数组回读之后直接开始首个计时块，GPU 升频过程污染了结果。例如旧 Truck Vulkan BA 中，同一个 candidate 首块为 14.71458 ms，末块为 12.11746 ms；前者对应监控 SM 时钟 1200–2880 MHz，后续约 2872–2880 MHz。不能把这个差额归因于 kernel 路由。

修正后每个计时块前都进行等量 80 步热身，再测 80 步，并保留 ABBA/BAAB 顺序、首步和热身时间。修正后的 Truck Vulkan BA 四块监控均为 2880 MHz。以下完整光度步包括 RGB L1+DSSIM 前向、反向及六组参数梯度；此处固定模型测试不包含 Adam 参数更新或增密。

| 模型/设备 | baseline → fused，ms/step | 变化 | 数值检查 |
| --- | ---: | ---: | --- |
| Lego CUDA | 4.15561 → 4.15564 | 约 0.00% | 通过 |
| Lego Vulkan | 8.29683 → 8.27604 | −0.25% | 通过 |
| Chair CUDA | 4.28280 → 4.21809 | −1.51% | 通过 |
| Chair Vulkan | 8.23634 → 8.22860 | −0.09% | 通过 |
| Truck 末态 CUDA，AB / BA | 7.91208 → 7.81278 / 7.88256 → 7.81418 | −1.26% / −0.87% | 有下述延期项 |
| Truck 末态 Vulkan，AB / BA | 12.07989 → 12.05467 / 12.15750 → 12.09268 | −0.21% / −0.53% | 有下述延期项 |
| Truck 5k CUDA | 5.85829 → 5.77857 | −1.36% | 通过 |
| Truck 5k Vulkan | 9.73468 → 9.84794 | +1.16% | 通过，性能回退 |

这支持小幅、条件相关的收益，不支持“几何融合普遍大幅加速”。当前 auto 是 CUDA 允许融合、Vulkan 只在不请求辅助屏幕梯度时允许融合；CPU 不据 GPU 结果自动开启。Vulkan no-screen 固定输入对照和更新后的标准训练阶段结果见下文。

来源：[温热对照汇总](../../full-training-routing-5090/stage-optimization-round2/warm-comparison-summary.json)；对应原始文件为 `P/round2-warm-{lego,chair,truck}-{cuda,vulkan}-geometry-{ab,ba}.json` 和 `P/round2-warm-truck5k-{cuda,vulkan}-geometry-ab-v2.json`（只引用实际存在的组合）。频率纠偏来源为 [旧 BA](../../full-training-routing-5090/round2-truck-vulkan-geometry-ba.json)、其 `-monitor.json` 与 [修正后 BA](../../full-training-routing-5090/round2-warm-truck-vulkan-geometry-ba.json) 及对应监控。

## 撤回的 vote 与未默认开启的 Graph

前向块级 vote 在 Truck CUDA 的修正后对照为 7.89396 → 7.91758 ms，约慢 0.30%。Vulkan 的均值 12.20485 → 12.09675 ms 看似改善，但 baseline 两块为 12.05158/12.35811 ms，候选为 12.07890/12.11460 ms，尚未建立稳定收益。相关候选已经撤回，实验源保存在 `R/rejected-forward-vote`；原始数据为 `P/round2-warm-truck-{cuda,vulkan}-vote-ab.json`。不通过扩大适用范围来解释这些结果。

普通 Graph 的早期 Lego 对照没有建立优势；[普通 Graph AB2](../../full-training-routing-5090/round2-lego-vulkan-graph-ab2.json) 为 8.29250 → 8.34375 ms，但该版尚未逐块热身，只作为早期诊断保留。

正式调优使用公开 recipe 搜索和准备流程，身份为 `runtime-dll-scoped-v2`，独立于早先缺少完整 runtime 作用域的 48 次探索。Lego Vulkan、300,831 点、SH3、四个 800×800 相机，完整 RGB L1+DSSIM 反向后由真实 Torch Adam(lr=0) 消费梯度；模型不更新。两臂均开启 Graph，比较普通缓存 Graph 与选中的完整 recipe，不能误称 JIT 对 Graph。

| 正式实验 | 普通 Graph → selected，ms/step | selected 相对变化 | 质量与来源检查 |
| --- | ---: | ---: | --- |
| v2 搜索后的 ABBA | 9.54558 → 9.55784 | +0.13% | 比较通过、模型未变、源码未变 |
| 独立进程恢复选择后的 BAAB | 9.51411 → 9.67355 | +1.68% | 比较通过、模型未变、源码未变 |

v2 搜索记录 68 个观测，耗时 230.66 s；独立 BA 从 checkpoint 恢复选择而非再次搜索。两者 applicability 均为 applicable、无 drift，selection artifact 为 `graph-recipe-selection-artifact-v1:b4b241ef1b38c7d55c739e8ef0d5ae98ae45ebf55de2cfd0677f0c342417de3f`。该结果不足以承担默认路由：搜索命中了合法 recipe，不等于端到端有收益。

每轮内部两臂 Torch 峰值相同，但两轮的 Torch 保留量不同；不能用跨进程差异宣称 selected 节省显存。两份报告的 `total_gpu_memory_qualified=false`，Graph 私有存储账本不能代替整卡显存资格。来源：[正式 v2](../../full-training-routing-5090/round2-lego-vulkan-recipe-search-v2.json)、[独立反序验证](../../full-training-routing-5090/round2-lego-vulkan-recipe-validation-ba.json)，以及各自同名 `-search` 目录中的 checkpoint、selection、decision 和 report。

补齐同 Program 资源视图能力后，使用 `R/forge-prepared-stage` 完成第三轮 [recipe-search-v3](../../full-training-routing-5090/round2-lego-vulkan-recipe-search-v3.json)。搜索耗时 249.83 s，68/68 个观测通过，selected 质量检查通过，模型与源码未改变，applicability 为 applicable、无 drift。其 JSON 仍使用 `runtime-dll-scoped-v2` 这一证据格式标记；文件名 v3 表示本轮运行，实际 DLL 为下文的 prepared stage 身份。选择 artifact 为 `graph-recipe-selection-artifact-v1:f38a558c252c862608ad8cd1fdcb9965a2b9572ec9b822f9d92ec564a2375da2`。

此前因共享 SH 的 Program view 被拒绝的候选 `graph-recipe:4f2a0f7a0694a03c61c2227c700209c06348a5c0d4609eb3975bdefc168c3f6f`，这次两个搜索观测均 passed，执行路径均为 `vulkan_prepared_binding_plan`，`fallback_reason=none`；观测耗时为 9.74954/10.07914 ms。这证明能力缺口已被真实训练数据消费并通过数值检查，不表示该候选获得了性能优势或就是最终选中的 recipe。

v3 最终 ABBA 每块同样先热身 80 步、再测 80 步，普通 Graph → selected 为 **9.65854 → 9.67066 ms/step（+0.13%）**。两臂 Torch allocated/reserved 峰相同，`total_gpu_memory_qualified=false`；没有确立显存收益。由此仍保持 `GSWARP_FORGE_STAGE_GRAPH=0`，不把搜索返回 selected 当作默认启用依据。汇总见 [recipe-v3-summary.json](../../full-training-routing-5090/stage-optimization-round2/recipe-v3-summary.json)。

这里还必须区分执行方式：gswarp 的阶段入口每步调用 `graph.run(values)`，传入 raw mapping。binding-frame 候选在没有固定 BindingVersion 时仍会执行 `_frame(...)` 准备；`vulkan_prepared_binding_plan` 的路径名称不能证明跨步复用了不可变 prepared frame。本轮计时包含这项每步成本，不能描述成稳定的 prepared replay 已获加速。固定、合法不可变 binding 的复用合同已经验证，但将它接入动态训练生命周期并取得收益仍是另一个条件。

## 旧 auto 结果的限定与数值延期项

`R/truck-standard-phases/truck-auto-final-a` 的八个 job 完成且没有 foreign GPU 进程，但旧 `T/gaussian_renderer/__init__.py` 始终创建 `requires_grad=True` 的屏幕代理。训练在 `iteration >= densify_until_iter` 时已停止读取它，仍然请求了它的梯度。通过 producer → `ctx.needs_input_grad` → Forge `_gradient_plan` 的源码链，可以确认 Vulkan 15k 测试也走了需要 screen 的回退分支；当时没有逐步路由计数，不能伪造运行期计数证明。

因此只撤销“这个 run 已验证 Vulkan 晚阶段 no-screen 融合”的解释，原始性能、质量和显存记录不删除。其 CUDA 结果、Vulkan 回退路径结果仍按原始口径保留；Vulkan 15k 的 −32 MiB 训练边界差不能归因于未执行的 no-screen 融合。精确源码哈希、数据和限制见 [auto-summary.json](../../full-training-routing-5090/stage-optimization-round2/truck-standard-phases/truck-auto-final-a/analysis/auto-summary.json)。

Truck 末态少量 `xyz/scaling/rotation` 梯度超出原 `ATOL=2e-5, RTOL=3e-5`，baseline 自重复和 candidate 对照都存在。以 Vulkan geometry BA 为例，baseline 自重复分别有 xyz 3、scaling 1、rotation 7 个失败元素，candidate 对照为 3/1/4，记录中的非有限元素为 0。少量不代表差额一定可忽略，也不证明所有候选差异都来自同一种非确定性。

用户已明确允许本轮暂缓处理这一项。原 JSON 的 `all_comparisons_passed=false` 保持不变，不放宽容差、不删除失败元素、不把训练 PSNR 接近当作逐元素梯度通过。Lego/Chair 与 Truck 5k 已通过的结果和 Truck 末态延期项分别报告。

## 末轮两项能力的已完成验收范围

**显式屏幕梯度需求。** renderer 默认仍请求屏幕梯度以兼容自定义调用；标准训练按真实增密消费者的条件请求，截止边界严格使用 `< densify_until_iter`。`benchmark_forge_stage_variants.py` 的 `--compare screen` 只改变辅助屏幕梯度请求，geometry/graph 两臂均为 0；`--compare geometry --no-screen-grad` 则固定两臂不请求屏幕梯度，只比较 geometry 0/1。屏幕输出不进入原 NPZ 数值 oracle，RGB、loss 和六组原始参数梯度仍使用 `ATOL=2e-5, RTOL=3e-5`。

下表七份有效结果均为四相机、每块 80 步、每块之前等量 80 步热身、ABBA。七份的 `screen_gradient_checks_passed=true`：请求 True 时存在 `.grad`，请求 False 时为 None；source_changed 和 foreign 均为空，进程返回 0。该合同通过与数值总检查分开，后者有三份仍为 false。

| 固定输入/设备 | 对照因素 A → B | ms/step，A → B | B 相对变化 | 数值总检查 |
| --- | --- | ---: | ---: | --- |
| [Lego Forge CUDA，v2](../../full-training-routing-5090/round2-final-lego-forge-cuda-screen-v2.json) | screen True → False | 4.18712 → 4.18833 | +0.03% | 通过 |
| [Lego Forge Vulkan](../../full-training-routing-5090/round2-final-lego-forge-vulkan-screen.json) | screen True → False | 8.31392 → 8.31102 | −0.03% | 通过 |
| [Lego Warp CUDA](../../full-training-routing-5090/round2-final-lego-warp-cuda-screen.json) | screen True → False | 3.98931 → 3.98283 | −0.16% | 通过 |
| [Truck 15k Forge CUDA](../../full-training-routing-5090/round2-final-truck15k-forge-cuda-screen.json) | screen True → False | 8.53606 → 8.51122 | −0.29% | 通过 |
| [Truck 15k Forge Vulkan](../../full-training-routing-5090/round2-final-truck15k-forge-vulkan-screen.json) | screen True → False | 12.73161 → 12.72837 | −0.03% | candidate rotation 1 个元素失败 |
| [Truck 15k Warp CUDA](../../full-training-routing-5090/round2-final-truck15k-warp-cuda-screen.json) | screen True → False | 9.12331 → 9.11186 | −0.13% | baseline 自重复及 candidate rotation 各 1 个元素失败 |
| [Truck 15k Forge Vulkan，no-screen](../../full-training-routing-5090/round2-final-truck15k-forge-vulkan-geometry.json) | geometry 0 → 1；screen 均 False | 12.70685 → 12.69965 | −0.06% | baseline 自重复及 candidate rotation 各 1 个元素失败 |

Lego 为 300,831 点，Truck 15k 为 2,048,170 点。上述失败均位于相机 `000002.jpg` 的 rotation，记录的非有限元素为 0：Vulkan screen candidate 的最大绝对误差为 `3.46481e-5`、最大容差比 1.73224；Warp screen 自重复及 candidate 为 `4.76123e-5`、2.37926；Vulkan no-screen geometry 自重复为 `2.56154e-5`、1.28065，candidate 为 `3.46481e-5`、1.73224。仍按已有 Truck 容差延期处理，不改为通过，也不凭失败元素少就断言无训练影响。

这轮 screen 的变化在约 −0.29% 到 +0.03%，不构成大幅加速证据；固定 no-screen 的几何融合也仅约 −0.06%。测试未更新模型、未执行标准训练的 Adam 更新/增密流程，不能据此宣称标准训练性能或质量已经验收。汇总见 [final-screen-summary.json](../../full-training-routing-5090/stage-optimization-round2/final-screen-summary.json)。不带 `-v2` 的首份 `P/round2-final-lego-forge-cuda-screen.json` 因 worker PID 文件工作目录错误导致进程身份核验失败，未取得有效独占计时资格，已排除；原文件保留，采用 v2 独立复测，不混入上表。

**同 Program 的 Vulkan binding frames。** native 与 Python 已配套构建到 `R/forge-prepared-stage`，在纯 Program compute 同队列范围完成 12/12 回归，耗时 11.48 s。支持边界如下：

- 紧凑连续视图及带 offset 的紧凑切片可发布不可变 binding，测试确认 secondary commands 路径和结果正确。准备操作不执行数学 kernel，也不提前借用计算队列。
- stride=2 的原生 Program ndarray 视图只验证 raw mapping 的 `graph.run(arguments)`；不可变 `graph.bind(arguments)` 必须以 `publication-qualified` 错误拒绝。raw affine replay 能执行不等于获得不可变 binding 发布资格。
- 固定录制持有独立 native lease：普通 ndarray 或视图的逻辑退役、旧提交 epoch 完成，不会提前释放仍被录制/已提交命令引用的分配；关闭录制后由在途命令延续所有权，正常完成后释放。
- Torch 零拷贝视图只允许在有效 `vulkan_access` 借用范围运行/提交；范围外、错误线程、会话关闭后均拒绝。显式 binding 继续引用原分配，不跟随 Torch wrapper 的 `set_` 重绑；raw mapping 不长期钉住临时视图，weakref 回收断言通过。
- 测量的提交区间内 `program_syncs` 与 `completion_waits` 无新增。测试仍在正常结果检查/批末执行必要完成等待，不能解释成整个测试没有同步。分段执行、graphics queue 和独立执行域没有因此取得 scoped Program binding 支持，守卫在 native prepare 前拒绝越界使用。

来源：[12 项回归日志](../../full-training-routing-5090/round2-prepared-owner-tests-v2.log)、[prepared 构建身份](../../full-training-routing-5090/stage-optimization-round2/forge-prepared-stage/native-build-identity.json)，对应 `D:/taichi/tests/python/test_torch_vulkan_binding_frames.py` 与 `test_vulkan_graph_program_views.py` 等回归。日志验证了 frontend/runtime 包、loader locator 和已加载 Windows DLL 句柄路径。该 stage 的 DLL SHA256 为 `3de3262ea0bcbc302d9e744ccb157edc99e53480fc7ba7bf3728f7297f36c999`，Python shim 为 `cb82c17741b871c9cef7433b6b989cc41409cf102008e3e44e360b0e0988cb3e`，不与此前仅退役补丁的 runtime 混称同一构建。

Graph v3 已完成并验证原先失败的 Program-view 候选可执行，但 raw mapping 路径没有取得完整步收益，固定 prepared binding 的动态训练复用资格也没有因此自动成立。本轮七份固定输入结果、12 项合同通过和 v3 的 68/68 观测不改变 Graph 默认路由，不扩大到跨 Program 或独立 graphics 执行域。最终 prepared stage 的 CUDA 原生回归另完成 **2/2 passed，0.65 s**，加载路径与 DLL 句柄身份均核验，见 [最终 CUDA 原生回归日志](../../full-training-routing-5090/round2-final-native-cuda-regression.log)。

最后的 CPU 检查也通过：10 个 frozen-old 几何基线案例、stage Graph CPU、公开 CompileIQ 搜索/恢复/drift 合同，分别见 [geometry](../../full-training-routing-5090/stage-optimization-round2/final-geometry-cpu.log)、[stage Graph](../../full-training-routing-5090/stage-optimization-round2/final-stage-graph-cpu.log)、[公开调优合同](../../full-training-routing-5090/stage-optimization-round2/final-stage-tuning-cpu.log)。113 个文件通过 Python 3.10 目标语法检查；实际运行环境仍只有 Python 3.14，不能把语法检查表述为 3.10–3.13 已实跑验收。这些 CPU 正确性结果也不等于 CPU 融合路径的性能资格。

## 末轮标准阶段验收与默认配置

`R/truck-standard-phases/truck-demand-final-a` 的八个 job 全部完成，四组 checkpoint 哈希匹配，foreign 列表为空，已记录的非有限值为 0。baseline 使用冻结 gswarp 包及旧 stage，candidate 使用当前 gswarp 与 prepared stage；两臂使用同一更新后的训练器，按消费需要请求屏幕梯度。candidate 的 geometry=auto，Graph=0。5k 阶段需要屏幕梯度，Vulkan auto 因而保持独立路径；15k 后已停止请求该辅助梯度，Vulkan 才可进入融合。这是最后组合配置的一轮阶段验收，不是仅切换一个原生功能的隔离实验。

以下均为 baseline → candidate。`train_compute_s` 含训练计算与增密相关成本，首步另列；`loop_wall_s` 还包含评估与末尾日志排空。各列口径不同，不重复相加，也不拿循环差直接当作 kernel 加速。

| 阶段/设备 | 首步，ms | train_compute，s | compute 变化 | 完整循环，s | loop 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5000 → 5301 CUDA | 767.47 → 776.37 | 3.27002 → 3.28384 | +0.42% | 4.41352 → 4.46521 | +1.17% |
| 5000 → 5301 Vulkan，回退路径 | 513.78 → 548.17 | 4.38611 → 4.41579 | +0.68% | 5.62701 → 5.61132 | −0.28% |
| 15000 → 15101 CUDA | 838.74 → 852.61 | 1.87783 → 1.87985 | +0.11% | 3.08325 → 3.11562 | +1.05% |
| 15000 → 15101 Vulkan，no-screen | 503.94 → 498.18 | 2.10293 → 2.10281 | −0.006% | 3.38438 → 3.35980 | −0.73% |

CUDA 两阶段完整循环分别增加约 51.69/32.37 ms，其中评估分别增加 45.20/43.43 ms；这些变化保留，不用计算阶段基本持平掩盖。Vulkan 早阶段首步增加 34.39 ms，也不把仅三个普通样本的中位数下降当作抵消证据。每条路线早阶段只有 3 个、晚阶段只有 2 个 regular GPU step 样本，均不能单独证明稳态吞吐收益。

| 阶段/设备 | driver 训练边界峰变化 | NVML 全进程采样峰变化 | 解释范围 |
| --- | ---: | ---: | --- |
| 5000 → 5301 CUDA | −166 MiB | −392 MiB | 训练边界降幅与此前组合测试一致；−392 MiB 是本次全进程瞬态采样，不能当作固定回收容量 |
| 5000 → 5301 Vulkan | −14 MiB | −27.25 MiB | 此时未启用几何融合，不能把小差额归于融合 |
| 15000 → 15101 CUDA | −96 MiB | −96 MiB | 本次阶段边界和整进程采样峰均下降，两个读数不相加 |
| 15000 → 15101 Vulkan | −96 MiB | −48 MiB | driver 与 NVML 是不同账户和时间范围，不能写成共节省 144 MiB，也不能混称同一峰值 |

早阶段有增密轨迹差异，结果并非逐点完全相同；质量与最终点数差保留如下。晚阶段两臂均为 2,048,170 点，PSNR 差约 `−5.75e-5` / `−1.50204e-4` dB；这描述短批结果接近，不替代上文逐元素梯度检查。

| 阶段/设备 | held-out PSNR，dB，baseline → candidate | SSIM 变化 | 最终点数变化 |
| --- | ---: | ---: | ---: |
| 5000 → 5301 CUDA | 23.292187 → 23.294972（+0.002785） | −0.00008923 | 1,576,546 → 1,576,469（−77） |
| 5000 → 5301 Vulkan | 23.303157 → 23.327843（+0.024686） | +0.00011468 | 1,576,581 → 1,576,524（−57） |
| 15000 → 15101 CUDA | 24.898211 → 24.898153（−0.00005752） | +0.00000018 | 0 |
| 15000 → 15101 Vulkan | 24.898239 → 24.898089（−0.00015020） | +0.00000030 | 0 |

完整来源：[末轮 comparison.json](../../full-training-routing-5090/stage-optimization-round2/truck-standard-phases/truck-demand-final-a/analysis/comparison.json)、[5k 阶段曲线](../../full-training-routing-5090/stage-optimization-round2/truck-standard-phases/truck-demand-final-a/analysis/5000-5301-curves.png)、[15k 阶段曲线](../../full-training-routing-5090/stage-optimization-round2/truck-standard-phases/truck-demand-final-a/analysis/15000-15101-curves.png)、[曲线 CSV](../../full-training-routing-5090/stage-optimization-round2/truck-standard-phases/truck-demand-final-a/analysis/curves.csv)；相同目录也保留两份 SVG。旧 auto 结果仍单独保存，不被这轮覆盖。

本轮默认结论为：**保留 CUDA 原生退役；geometry=auto，CUDA 可融合、Vulkan 仅 no-screen 可融合、CPU 默认独立；Graph 默认 0；不恢复 forward vote。** 依据是指定阶段的容量收益、未见计算阶段的大幅回退，以及已完成的接口/生命周期验证，不是声称各数据集都获得显著速度提升。少量 Truck 梯度容差仍按用户授权延期；全量长训练、多卡及固定 prepared binding 的动态训练复用不在本轮已完成资格中。

## 统一测量口径

- 首步包含首次编译/准备，逐块热身单列；正常步、初始化、阶段切换、增密、评估与日志排空不混为一个 kernel 耗时。`train_compute_s` 仍含冷/热步和增密，其子阶段不能重复相加。
- 阶段普通 GPU 样本排除前 10 步、评估，以及增密/容量退役发生步到后续两步；5k 窗口仅余 5099/5199/5299，15k 窗口仅余 15099/15100。必须同时报告样本数，不能称为密集稳态测量。
- `memory.csv` 的 `device_used_bytes` 来自 CUDA `mem_get_info`；monitor 的 `device_used_bytes` 来自 NVML。Torch allocated/reserved、Forge 私有/共享容量是另外的账本，不能相加，尤其不能把 CUDA/Vulkan 共享存储算两次。
- NVML 20 ms 采样可能漏掉短暂峰值。full-process peak 包含初始化与质量评估；从首训练边界到循环结束的 NVML 中位数包含评估和排空，仅称“循环大区间”，不称纯稳态。
- 数据未到齐或待验收使用 pending/未验收，不能用 0 填充。模型质量、点数差异和非有限记录不因性能改善而隐藏。详细规则见 [分析脚本口径](../../full-training-routing-5090/stage-optimization-round2/analyze_round2_stages.md)。
