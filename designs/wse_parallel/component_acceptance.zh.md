# 八卡 WSE decode 验收与复现

本次验收使用 DeepSeek-V4.1-Flash-1017 revision `08c8657f02291e11b6f6b63e0e16014f8e748518`。主路径用真实 PyPTO 程序生成中间表示（IR），将矩阵形状和已覆盖的复合算子送入目标调度，再生成密封的工作负载。按请求和专家放置的通信、存储事务及控制依赖由调度器显式生成。八卡性能用例保持完整模型形状，路由和 token 使用标有种子的合成决策。数值正确性由保留全 40 层的缩小尺寸多步执行验证。

WSE 快速端沿用 GFSIM 原型的行为级组织。生产 Python 事件引擎使用同一 40 路由器布局、方向路径和包格式，批量推进服务，保留有限在途资源、源队列、反压和数据依赖。原生 GFSIM 用于验证通信语义和抽样窗口。SuperScalarModel（SSM）只用于离线核成本校准及局部对照。整机时延和吞吐为所列 WSE 参数下的预测。

## 核内对照与宿主速度

核时延门槛为绝对相对误差严格小于 10%，同工作负载的核仿真宿主速度至少快 100 倍。量测均使用 1.65 GHz、一个活跃处理单元、1 个矩阵单元（CUBE）和 1 个向量单元（VEC）。探针的其余七个核仅运行启动和退出代码。原生数值输出通过校验，指令块和访存事务正常退休及排空。配对计时关闭轨迹输出，实测墙钟从载入完成后开始。快速端计算时序，原生端同时执行数值指令。

| 配对工作负载 | 原生配置与访存 | 时延误差 | SSM 宿主仿真 | 快速宿主仿真 | 速度比 |
| --- | --- | ---: | ---: | ---: | ---: |
| 单头 attention，D512、选中位置 129 | 同一 ELF，SRAM 首包 10 ns | +0.00019% | 57.689 s | 0.338 ms | 17.1 万倍 |
| 同一单头 attention 的延迟留出 | 同一 ELF，SRAM 首包 20 ns | +0.0179% | 102.162 s | 0.338 ms | 30.2 万倍 |
| FP4 打包投影 K160×N64 | HBM 权重、单活跃核、同端口及冻结请求需求，SRAM 首包 10 ns | +0.72% | 9.209 s | 0.270 ms | 3.41 万倍 |
| FP8 打包投影 K224×N96 | 同上 | +5.50% | 11.432 s | 0.191 ms | 5.97 万倍 |

Attention 的原生各测一次，快速侧预热后测 20 次取中位数。10 ns 的 S129 用例参与阶段标定，20 ns 是同一镜像的首包敏感性留出；20 ns 下最大阶段误差为 8.20%。FP4/FP8 两版都各预热一次、实测三次取中位数。快速侧每份样本是 100 次重放均值，冻结需求准备耗时 0.086 s、0.117 s，独立计入。冻结需求只包含端口、方向、大小和数量。用当前代码复算两条打包投影，模型 tick 与配对测速时相同。

另复算了 32 个未用于校准的隔离矩阵和向量用例，最大完成时延误差 **3.47%**，最大发射跨度误差 **5.88%**。一个跨 tile 矩阵程序的 24 个 CUBE 块，计算区间合计误差 **0.12%**。D512 attention 四个留出中，最大阶段误差为 **8.20%**。这些数值的边界分别是计算单元占用或指定核片段，机器可读报告保留每个边界。

B=8 三步计划共 190,504 个核计算阶段，其中 28,440 个使用解析回退。标有 SSM 成本来源的阶段也只在已测试形状、精度和端口条件内有实测精度证据。长上下文的其他尾块、部分 mHC、筛选及全词表归约阶段仍用解析估计。完整检查点生成质量没有纳入本次验证。

## WSE 参数及待定项

白皮书 revision `1361e38550a7a208a1a5928a1af082c48c88bf6c` 的目标值与用户输入都以整数写入密封包。每卡 4 die、每 die 34 核和 2 个 Batcher，系统 1,088 核。核与片上网络分别按 1.65 与 2 GHz 推进，时间单位为 1/66 ns，核周期 40 tick、网络周期 33 tick。端口带宽按十进制字节计算。

| 参数 | 本次取值 | 来源和用途 |
| --- | --- | --- |
| HBM 容量、共享带宽 | 128 GB、10 TB/s，每卡 | 用户指定。八个假设的控制器共用一份卡带宽。 |
| 本核 SRAM 容量、带宽 | 100 MB、1 TB/s，每核 | 白皮书与用户基线。每卡归属到核 13.6 GB，22 GB 标称容量中的其余 8.4 GB 暂不分配。 |
| 片上网络单向链路 | 128 GB/s | 白皮书原始线速。原生协议为 52 B 有效载荷和 64 B 线传单元。 |
| 跨卡 Scale-Up 单向总线速 | 1.792 TB/s，每卡 | 白皮书单向原始带宽。当前双向线形场景用两个等额发送端口，每端口 896 GB/s。 |
| 拓扑 | 40 路由器每 die、5×8，die 与卡均为双向线形 | 白皮书保留 40/48 两种候选。本轮选用现有原生模型能验证的 40 路由器配置。 |
| SRAM 与 HBM 首包 | 10 ns、200 ns | 假设。SRAM 单核共享端口按原生核测试环境设定。HBM 给控制器与首包单列预算，传输字节再占用卡级共享服务。 |
| 传播时延 | 本地 0.5 ns、相邻 die 4 ns、相邻卡 100 ns | 假设。分别留一个片上时钟、短封装内链路及跨设备收发流水预算。 |
| 资源窗口与时隙 | 链路 16 信用、端点 16 操作；每 16 个时隙为集合流量留 12 个 | 假设，取原生验证情景。快速端用有限活跃流与跨卡信用周转近似。 |
| Batcher | 外部 I/O 边界，显式访问时按端口计费 | 白皮书 §2.1 指定外部数据分发和结果汇收。内部核间集合通信由 NoC 承担。端口采用 128 GB/s 的占位估计。稳态用例不含外部装载。 |

每个 bundle 的 `wse_parameters.json` 包含参数来源、单位、依据、作用位置和待定项。需要核实的硬件项主要为 die 和卡的实际连线、时钟域跨越、SRAM bank/端口、HBM 控制器布局及首包、信用返程与接收仲裁、Batcher 端口、未分配 SRAM 归属。旧 bundle 仍按其中已有的 Batcher 代理语义重放。

同一份 B=1、初始上下文 127 的密封图只改一个参数，重新计算全部事件。SRAM 首包从 10 增至 20 ns，预测从 **517.437 ms 增至 999.795 ms**。HBM 首包从 200 增至 400 ns，预测增加 **3.39 µs**。相邻 die 从 4 增至 8 ns，预测增加 **2.02 µs**。各组 token 与流量账本一致。这里体现的是该负载下模型对假设的敏感性。

## 八卡预测和功能证据

固定种子 1017、上下文 127、EP8（八卡专家并行）、卡内张量分片和每请求单一 attention/KV owner，整模型流水与副本数均为 1。测量从已具备初始状态的 decode 起点开始，排除 prefill、外部装载和首 token 服务时间。

| 负载 | 完成 token | 累计模型时延 | 系统预测吞吐 | 宿主准备 / 载入 / 仿真 / 绘图 |
| --- | ---: | ---: | ---: | --- |
| 全尺寸 B=1，单步 | 1 | 517.437 ms | 1.933 token/s | 0.867 / 0.068 / 0.608 / 0.025 s |
| 全尺寸 B=8，三步 | 24 | 4562.909 ms | 5.260 token/s | 3.735 / 1.240 / 26.689 / 0.237 s |

全尺寸 B=8 最高单卡 HBM 预算为 61,442,098,804 B，最高单核 SRAM 预算为 97,387,072 B，均包含静态预留。实际模型的服务和流量、逐卡逐核容量、累计时延和逐请求 token 可见时间分别保留在摘要、容量和性能报告。宿主耗时是当次测量，期间还运行过原生抽样测试。

缩小尺寸功能对照固定 B=8、初始历史 127、连续三步、40 层。独立实现完成 960 次层对照、24 组 logits 和 token、本步专家选择和合并、以及四组压缩历史与索引 backing 的逐字节核对。当前非零样本的 attention、路由权重、mHC、Engram、hidden 和 logits 的最大绝对误差均为 0。详细时序又检查了 5,760 个专家贡献、960 次环形 SWA 更新、72 次长期 KV 追加、912 个版本化 gather、16 条跨步 token 反馈，消费者均等待对应生产者完成。

WSE 侧的原生系统测试单独核对持久状态、有限缓冲、队列反压、源退休与目的可见性、组播、信用和事件顺序。不同源组播争用中的逐接收端时延仍是近似，范围与残差见 [集合通信的源端排队与原生组播对照](collective_source_fifo.zh.md)。本报告的门槛只适用于核内配对样本。

## 复现

在项目工作树根目录运行。

```bash
D=../.wse-toolchains/wse8-decode
W=designs/wse_parallel
L=docs/gates/logs
O=outputs/wse8-component-repro
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"

"$PY" "$W/tools/run_decode.py" all --backend event-cost \
  --config "$W/configs/deepseek_v41_flash_1017_wse8_fast.yaml" \
  --batch-size 1 --context-len 127 --decode-steps 1 --seed 1017 \
  --value-mode synthetic --trace-level summary --output "$O/b1"

"$PY" "$W/tools/run_decode.py" simulate --backend event-cost \
  --bundle "$O/b1/bundle" --trace-level summary --output "$O/replay"
"$PY" "$W/tools/run_decode.py" verify --backend event-cost \
  --bundle "$O/b1/bundle" --output "$O/replay"
"$PY" "$W/tools/run_decode.py" render --backend event-cost --output "$O/replay"
```

用 `--batch-size 8 --decode-steps 3` 复跑全尺寸三步，用 `--value-mode functional` 切换缩小尺寸数值闭环。独立复算核内样本可运行 [计算成本对照](fast_core_calibration.zh.md)、[打包专家对照](packed_experts.zh.md) 和 [attention 对照](attention_sram_accuracy.zh.md) 中的步骤。当前汇总见 `docs/gates/logs/wse8-component-acceptance/core_acceptance.json`，包括同核条件的速度、误差和原始结果哈希。

本轮运行在 `docs/gates/logs/wse8-component-acceptance/`，`b1-final/` 和 `b8s3-final/` 内有密封工作负载、`performance_report.json`、可缩放的 `swimlane.html`、`perfetto.json` 和 `overview.svg`。逐卡逐核容量和参数待定项分别在 `bundle/memory_report.json`、`bundle/wse_parameters.json`。
