# 八卡 WSE 离散事件 decode

当前入口、参数和验收口径见 [八卡 WSE decode 验收与复现](component_acceptance.zh.md)。下文的早期对照保留原始条件。

网络复测见 [跨卡信用与逐跳 Calendar 复测](fast_credit_calendar.zh.md)。核内执行的 SSM 对照和当前默认核成本见 [快速核时延校准](fast_core_calibration.zh.md)。 打包专家、稀疏 attention 和多核分片的精度边界见 [核精度扩展验证](fast_core_extended.zh.md)。 当前默认分片行为和八卡单步复跑见 [常驻权重的分片就绪时序](resident_tp_readiness.zh.md)。 在线 attention 的 64 位置调度与原生精度见 [分块在线 attention](online_attention.zh.md)。 FP4/FP8 专家的分块解码和 SSM 宿主对照见 [打包专家投影](packed_experts.zh.md)。本页保留初版快速模型的运行记录。

缩小尺寸的原生八卡单层和完整 40 层对照，以及逐层误差分布，见 [八卡原生负载的批量事件重放](native_batch_accuracy.zh.md)。
Engram 的控制器排队、事务槽位和完整尺寸复跑见 [Engram 控制器排队](engram_contention.zh.md)。
Engram 的 FP8 投影、每核面板容量和目标尺寸对照见 [Engram WKV 的目标尺寸分片](engram_wkv.zh.md)。

主运行入口为 `--backend event-cost`。真实 PyPTO 解析生成矩阵及复合计算 IR，导出器据此生成矩阵阶段，再按检查点结构、权重放置和决策构造访存、集合通信和控制阶段。数值或合成决策在准备阶段生成，运行时只有生产者完成，消费者才会收到依赖。普通运行只需冻结的 bundle、Python 和本目录运行时代码。历史详细模式仍可用 `--backend ssm-coupled`。

2026-11-30 的主用例为完整形状 B=8、初始有效历史127、3步、seed=1017、EP8、卡内136核张量分片、PP=DP=1。每条请求从 embedding 经过40层到 LM head 和 token 选择，共产生24个输出。测试使用 synthetic 路由及 token，硬件与张量尺寸取自固定 revision。另一次独立测试验证了缩小尺寸模型的数值闭环。

## 重跑

在本工作区执行以下命令。输出目录下的 bundle 必须是新目录，以免覆盖已冻结的实验输入。

```bash
cd /Users/bo/Documents/ChatGPT/Pycircuit/pyCircuit-wse-parallel
PY=../.wse-toolchains/wse8-decode/venv/bin/python
RUN=designs/wse_parallel/tools/run_decode.py
HW=designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8_fast.yaml
OUT=outputs/wse8-event-cost/reproduction

"$PY" "$RUN" all --config "$HW" --backend event-cost --fidelity fast \
  --value-mode synthetic --batch-size 8 --context-len 127 --decode-steps 3 \
  --seed 1017 --trace-level summary --output "$OUT"
"$PY" "$RUN" benchmark --backend event-cost --bundle "$OUT/bundle" --output "$OUT"
```

`build` 记录 Python 和源代码哈希。`export` 构造真实 IR、静态执行计划、决策、容量和映射，给 bundle 中的文件计算 SHA-256。`simulate --bundle BUNDLE --output OUT` 在新进程验证哈希后运行。`render --output OUT` 从已保存的 timed trace 重画视图。`verify --bundle BUNDLE --output OUT` 检查输出对应的 bundle、计划、token 及保留区间。`benchmark` 支持相同 bundle 和三个资源窗口，预热一次再测三次，保留所有样本。`capacity --batch-size B --context-len S --decode-steps N --output OUT` 可单独生成容量及九组 B/S 的检查表。

`--value-mode functional` 运行缩小尺寸数值模型，对照独立实现后封装决策，再做时序重放。用 `--value-mode replay --decision-bundle DIR` 可以复用其中的 `decisions.json`。缺少决策的 replay 在导出阶段报错。`--value-mode synthetic --routing hotspot` 将每层六个不同专家集中在同一卡，用于争用测试。不同模式由 bundle 记录。单独运行 simulate 时读取 bundle 中的模式、shape 和初始状态。

## 计时和吞吐

主用例共362,844个操作阶段。冻结输入、单宿主线程、相同 summary 采集，在线仿真三次分别为 **22.955、23.327、23.433秒**，中位数 **23.327秒**。单次 all 入口内的准备、加载、仿真和渲染分别为1.404、0.500、23.346和0.041秒，入口总计26.756秒，含校验及写盘。总计为 Python 入口函数的单调时钟计时。峰值进程 RSS 为1,332,543,488 B（约1.24 GiB），包括已加载的 plan 和 Python 对象。当前使用每请求、层和复合操作阶段对象，重复 tile 工作按算术计数；增大批量仍会增加宿主内存。

| 固定 suite，用同一份硬件配置 | 宿主 T_sim 中位数 | 有效事件数 | 时延参考 |
|---|---:|---:|---|
| M=1 和带尾块的小批 GEMM + vector | 31.5 µs | 6 | 解析 |
| 68 MiB index、selected KV、Engram 读 | 52.0 µs | 9 | 解析 |
| 八源 EP 发往同一卡 | 0.787 ms | 32 | 解析 |
| 完整40层，B8，三步 | 23.327 s | 1,132,911 | 完整尺寸逐拍参考缺失 |

短窗口的 Python 调度只有数十微秒，原始样本保存在 speedup_report.json。主用例首次进程有87次纯成本缓存未命中，后续热测复用已有 shape。全局服务时刻、带宽和完成顺序每次重新计算。profile 显示，忙路径主要是共享链路参与者及服务率更新。将查找限制为受影响资源，且只在速率改变后重新预约完成，使早期 B8 前四层窗口的宿主中位时间从1.423降至0.504秒；模型时间与流量相同。

完整尺寸主用例预测耗时 **176.353 ms**，24个 token 的系统吞吐 **136.09 token/s**。三步最后一个请求的 token 可见时刻依次为63.272、122.080、176.353 ms。请求独立前进，以上是批内最晚完成点。全系统在该窗口发生108.322 GB HBM 服务、349.584 GB SRAM 服务和108.497 GB网络注入 payload；累计每条有向边的 wire bytes 为1.540 TB，包含多跳和组播分叉。GB/TB 为十进制。关闭 trace 并在新进程重放后，所有 token 的值、可见时刻、资源服务积分、流量和最终排空时间均一致。

## 数值和时延精度

- **缩小尺寸功能闭环。** B=8、S=127、3步、40层。比较了960次层执行、24组 logits/token、专家路由、mHC、Engram、量化、SWA 和长 KV/index 状态。该非零诊断输入各项最大绝对误差为0。两套实现有独立的层控制和可变状态，共用初始化、矩阵乘、RMS 与基础量化原语。另在最新时序计划的358,196个区间中，验证5,760个专家贡献、72次长期 KV append、912次版本化 gather、960次 SWA 更新和16条跨步 token 反馈。
- **原生 WSE 网络窗口。** 同机单线程，逐 flit 参考和流模型使用相同端点、payload、链路速率、开放 Calendar，关闭详细 trace，预热一次、正式三次。每源52,052 B／520,052 B时，单源单跳均与原生模型相差0 tick，T_sim 分别加速约158×／1,286×。双源争用同一接收端口的两个窗口也得到相同完成时刻。慢端的大包双源窗口产生约3亿次 execution steps，放大了该窗口的宿主比值。原始数据保留在 accuracy_report.json。
- **SSM 旧诊断程序。** 将同一9,181个 PyPTO 操作按张量读写需求和快速组件耗时重放，对逐拍单层的预测时延低估93.37%。旧程序还执行大量取指、显式拷贝和序列化启动。对历史的带尾块 GEMM、packed KV、index 样本，直接解析预测与该程序总时长的相对误差分别约99.88%、94.85%、97.54%。另用早期单层9,581个操作离线提取无在途事务的核周期和各类请求数量，在留出的修正版本上预测60,836,767 ticks，参考为57,151,520 ticks，偏高6.45%（55.84 µs）。这是专门面向旧启动协议的诊断校准，12个操作采用 opcode 回退，含3个 scalar read 代理。训练与留出使用相同缩小维度和拓扑。慢端做数值执行及完整事件记录，快端重放决策，两者的宿主比值单列为描述性数据。
- **模型粒度。** 使用同一冻结计划的 B1 单步40层窗口，三个档位 T_sim 中位数为0.467／0.494／0.806秒。fast 与细粒度流模型的 makespan 相差8 ns。这里的 reference 档为较小服务区间。原生 GFSIM 和 SSM 对照另列。
- **整机门槛。** 主用例和整个 suite 缺少功能策略、抓取范围和工作量相同的完整尺寸慢端。整机100×、相对参考5%目标和10%容许范围均未验收，全流程加速比也留空。上述完整尺寸吞吐是预测值，未做真实芯片校准或真实检查点生成质量验证。

## 组件和假设

调度器在整数物理时轴上处理最早到期的事件，1 tick = 1/66 ns。计算区分发射间隔、执行完成和有限在途容量，GEMM 按 dtype 对分形取整，小 M 和尾块付出填充成本。峰值分形依据 WSE 规格，启动、排空和向量软件开销是可配置假设。GEMM 形状从解析后的 PyPTO 输入取得；复合向量阶段、分支及系统通信包含基于模型结构的目标 lowering。部分向量阶段只有子计算的 IR 对照，当前不具备将任意整模型 PyPTO 程序自动编译成该计划的能力。

同一张卡的 HBM 端口共享10 TB/s，SRAM 按核端口记账。专家权重按 FP4 + scale 分片，三个矩阵18,800,640 B，八端口预取。每个在途专家先占用 staging，down 矩阵可在 gate/up 计算期间装入，到 w2 完成才释放。当前按调用重新装载，跨请求专家权重缓存未启用。SWA 和长 KV 采用显式版本。每卡136核共享算力，卡内跨 die 广播和 AllGather 采用四个代表端点；die 内部扇出的链路负载仍是近似。空间分配以冻结的逐核预算为准，未覆盖每个微指令临时量的完整活跃期。

网络为32 die、40 router/die；两路 Batcher 参与集合通信的有限端口仲裁。每52 B有效载荷算为64 B wire flit。服务器按整段剩余服务量、优先级及共享端口分配带宽，Calendar 采用周期累计服务量与反函数。模型维护目标可见、注入结束和排空事件。路径信用以有限活动流数近似，长路径占用、反向信用延迟和 Batcher 内部实现均待进一步校准。TileSim 参考使用本地指定 origin 的提交 `0eb85b22d98e0ad32b51bea3869aed95e0407f10`，代码及哈希见 reference_sources.json。

## 产物与证据

主运行在仓库根目录的 `outputs/wse8-event-cost/full/`。其中 `bundle/` 含真实 PyPTO 源及 IR、模型来源、量化/初始状态、决策、执行计划、版本与哈希。`summary.json` 记录模型时间、逐核组和物理资源占用、排空、峰值 staging 和 token 可见时间。`bundle/memory_report.json` 为逐卡/逐核容量，`bundle/capacity_grid.json` 包含九组 B/S 组合。最大组合 B64/S1048576 预留三步增长后，最高单卡 HBM 为68,922,557,312 B（64.19 GiB），最高单核 SRAM 为97,601,984 B（93.08 MiB）。`costmodel_coverage.json` 记录组件覆盖和假设。

`swimlane.html` 可离线缩放并按请求、卡、步、层过滤。`perfetto.json` 保留区间、依赖流与服务计数。`overview.svg` 按请求 owner 卡显示各步跨度，跨度包括等待。默认全程保留请求/步/层时段，同时保留第0步第2层的资源明细及所有 token 完成事件；`--trace-level detail` 可保留全量阶段。

`docs/gates/logs/wse8-fast/` 保存测试、计时原始数据和配置。`numeric/` 是功能运行及独立时序检查，`final-hot-long/` 是 B8、S131072、单步的跨卡热点，`final-b1/` 是完整尺寸 B1 三步。`reference/` 保存原生 WSE 输入、热测样本和 SSM 校准表；`engine/accepted/` 保存粒度对照和 profiler 采样。原生网络样本用 `fast_runtime/native_windows.py` 生成，分析用 `python -m fast_runtime.reference_windows`，运行时设置 `PYTHONPATH=designs/wse_parallel`。该可选命令的 `--help` 给出输入路径。普通模拟不启动这些参考工具。
