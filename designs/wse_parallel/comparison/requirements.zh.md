你正在 Pycircuit 项目中工作。请基于当前已有的 WSE 仿真项目，直接完成本轮代码修改、仿真运行和结果交付。

## 一、任务目标与执行优先级

本轮需要尽快交付两个核心结果：

1. **64卡 WSE-lite 与64卡昇腾950DT运行 DeepSeek-V4.1-Flash-1017 的 Decode Pareto 对比图**：沿用 DeepInfer 官方图的坐标定义，增加一条WSE-lite曲线。
2. **WSE-lite执行该模型的硬件分层 Perfetto trace**：能够在Perfetto中按照系统、卡、Die、核、Cube、Vec、数据传输单元，以及NoC、HBM和卡间互联等实际资源逐层展开，查看执行事件、资源占用和数据依赖。

950DT参考图：

https://github.com/deepseek-ai/DeepInfer/blob/main/doc/images/decode_pareto_ascend.png

优化目标是：**在相同每用户生成速度下，使WSE-lite的每卡吞吐高于950DT。**

WSE-lite的EP、Attention DP、CP和卡内TP可以与950DT不同，应主动寻找适合大SRAM、数据复用和Calendar NoC的映射及调度方案。

本轮优先级：

**先跑通完整工作负载的快速性能仿真，并导出可查看的分层trace → 完成对比曲线 → 围绕瓶颈优化并更新结果。**

我明确允许将以下工作后置，不作为本轮出图的前置条件：

- 全模型数值端到端验证；
- 所有SuperScalar核算子的独立数值精度验证；
- 全量真实模型权重加载及真实文本生成；
- 每核逐周期、每条指令、每个flit的完整模拟；
- 完整线上P/D分离服务和KV迁移实现；
- 尚未完成的通用仿真平台功能。

但本轮仍需要完整的模型工作量、明确的硬件资源约束，以及来自实际仿真调度事件的Perfetto trace。

请实际修改、运行并交付结果，不要只给设计方案、TODO或待执行命令。

## 二、接续现有项目，快速跑通

先读取当前工作区的AGENTS.md、分支状态、WSE配置和已有运行入口。

历史项目位置：

- 分支：`designs/WSE_parallel`
- 目录：`designs/wse_parallel/`

以当前实际工作区为准，复用已有最新工作，不为了匹配历史位置回退代码。

优先复用现有GFSIM行为级仿真、拓扑、路由、资源模型和统计能力。如果完整链路尚未打通，就增加一个最小fast入口，将以下部分连接起来：

**模型工作负载 → 核/资源映射 → 代价计算 → 资源受限事件调度 → 性能统计 → Perfetto导出与绘图。**

采用算子、tile或聚合传输级别事件，不必逐指令或逐flit运行。

已有SuperScalarModel结果可以用作代价校准；缺少的算子先用算量、访存量、有效带宽和效率估计补齐。估计来源和暂定参数集中记录。

必须区分：

- **仿真的时间精度可以暂时较粗。**
- **事件归属的硬件资源和数据依赖必须明确。**

不要为了快速出图，将整个模型压成一个总耗时，再人为拆分成各核的执行时间。

## 三、固定950DT对比口径

核对并记录以下官方文件及使用的commit：

- https://github.com/deepseek-ai/DeepInfer/blob/main/README.md
- https://github.com/deepseek-ai/DeepInfer/blob/main/examples/README.md
- https://github.com/deepseek-ai/DeepInfer/blob/main/examples/benchmark.py
- https://github.com/deepseek-ai/DeepInfer/blob/main/examples/sweep/run_sweep.sh
- https://github.com/deepseek-ai/DeepInfer/blob/main/examples/sweep/plot_pareto.py

参考配置：

| 项目 | 口径 |
|---|---|
| 模型 | DeepSeek-V4.1-Flash-1017 |
| 总卡数 | 两个平台均为64张卡 |
| 950DT并行配置 | EP64、Attention DP64、CP1 |
| 上下文长度 | 131,072 tokens |
| 投机解码 | 固定nextn=3 |
| 绘图接受率假设 | 75% |
| 每步输出折算 | τ = 1 + 3 × 0.75 = 3.25 |
| 官方点标注 | 每个Attention DP rank的请求数：8、16、32、64、128、256 |
| 横轴 | 每用户速度，tokens/s/user |
| 纵轴 | 每卡吞吐，tokens/s/card |

本轮比较稳态Decode性能，不要求额外部署Prefill卡或实现线上P/D服务。可以直接构造与基准一致的已有KV状态，初始化和Prefill准备成本单独记录。

需要对齐：

- 模型结构、数据精度、KV格式；
- 128K上下文对应的实际Attention/KV工作量；
- 官方benchmark的共享前缀/fork构造；
- 主干、共享专家、冗余专家及draft模型的实际工作量。

**不能用普通单token Decode耗时直接乘3.25。** 必须先计入nextn=3对应的draft、verification、采样及必要通信，再折算输出速度。

对于首轮同构、均衡的测试点，定义：

- `N = 64`：总卡数；
- `B_total`：64张卡服务的不同请求总数；
- `T_step`：完整投机Decode迭代的稳态平均间隔，单位秒；
- `τ = 3.25`。

计算：

- `X = τ / T_step`
- `Y = B_total × τ / (64 × T_step)`
- `Throughput_total = 64 × Y`

如果64张卡组成R个相同实例，每个实例有D个Attention DP rank，每rank有b条请求，则：

`B_total = R × D × b`

只有在实际采用DeepInfer相同分组方式时，才使用`D = EP / CP`。修改CP后，必须重新计算总并发和每卡吞吐。

明确区分模型实例数、Attention DP、EP、跨卡CP/TP和卡内TP，不能混用这些概念或重复计算卡数。

## 四、完整工作量与WSE优化

快速模式应覆盖一次完整投机Decode迭代的所有实际执行部分：

- 主干全部相关层；
- Attention、SWA、Indexer、KV压缩与复用；
- 必要投影、归一化、mHC及Engram；
- MoE路由、Dispatch、专家计算、Shared Expert、Combine；
- LM Head、采样；
- DSpark draft及目标模型verification。

小算子允许聚合成有明确非零代价的事件；重复结构可以复用代价模板，但需要保留层数、调用次数及依赖。

硬件优先读取当前项目已有WSE-lite配置。之前约定的每卡128GB HBM、整卡10TB/s HBM带宽，只在没有更新配置时作为临时基线沿用，并注明待确认项。

参数表必须区分整卡、Die、core和链路级别。整卡带宽不能被各核重复领取。

优化优先考虑：

1. 权重或中间结果常驻SRAM，减少重复HBM访问；
2. 分块、数据复用和双缓冲；
3. 卡内计算并行；
4. EP组大小及多实例部署；
5. Calendar NoC的传输时间窗、路径安排和计算通信重叠。

检查权重、KV、激活、临时区、通信缓冲和双缓冲的容量，并落实到实际存储位置。一次性装载可以排除在稳态计时外，但要记录驻留集合和预热成本。

先跑通一套配置，再比较少量候选，例如EP64、2×EP32、4×EP16、8×EP8。CP从1起步，出现明确瓶颈后再尝试其他设置。

跨卡CP必须说明实际切分内容和额外通信；Calendar优化必须遵守数据就绪条件，不能提前使用尚未产生的MoE路由结果。

## 五、Perfetto trace是核心交付物

### 5.1 文件格式与真实层级

必须输出能被Perfetto直接打开的原生trace，例如：

`wse_lite_decode.pftrace`

使用Perfetto原生TrackEvent和TrackDescriptor表达硬件资源，采用稳定、唯一的`uuid`及`parent_uuid`建立父子轨道。

**在Perfetto界面中应能真正展开和收起硬件层级。** 仅在扁平轨道名称中写入“Card/Die/Core”字符串，不算完成层级组织。

硬件资源建议使用自定义轨道表达。注意原生process/thread关联可能影响轨道嵌套，应验证最终界面中的父子关系。

Chrome Trace JSON可作为额外兼容输出，不能代替本轮要求的原生分层trace。

参考官方文档：

- https://perfetto.dev/docs/getting-started/converting
- https://perfetto.dev/docs/reference/synthetic-track-event
- https://github.com/google/perfetto/blob/main/protos/perfetto/trace/track_event/track_descriptor.proto

### 5.2 轨道从真实硬件拓扑自动生成

以当前WSE-lite的硬件配置和资源对象为依据，建立资源树。以下是组织原则，具体组件名称和数量以项目实际定义为准：

| 层级或资源 | 建议父级 | 需要展示的内容 |
|---|---|---|
| System | 根节点 | 全系统运行、迭代边界和全局概览 |
| Card 0…63 | System下的Cards分组 | 每张卡及其资源 |
| Die | 所属Card | 项目实际存在的Die |
| Core | 所属Die或Card | 每个实际核的任务和执行单元 |
| Cube | 所属Core | 矩阵计算、tile/GEMM执行 |
| Vec | 所属Core | 向量计算及相关操作 |
| 数据传输单元 | 实际所属Core、Die或Card | DMA/MTE等实际搬运任务 |
| 本地存储统计 | 所属Core或实际存储域 | SRAM占用、读写或缓冲状态 |
| 共享NoC | 对应Die或Card | 实际路由器、端口、链路和传输 |
| 跨Die互联 | 所属Card | Die间链路占用 |
| HBM控制器/通道 | 所属Card | 读写、带宽和排队 |
| 卡间接口 | 所属Card | 实际发送与接收事件 |
| 卡间Fabric/共享链路 | System下的Interconnect分组 | 卡间物理链路、共享资源及通信 |

需要遵守：

- Cube、Vec、DMA/MTE等名称与数量来自实际模型；如名称不同，提供别名映射。
- 没有Die层级的配置不必虚构Die。
- 共享NoC和HBM挂在真实共享范围下，不能在每个core下面各创建一份独享全带宽资源。
- 核本地NoC接口与共享NoC链路是不同资源，需要明确区分。
- 模型layer/op通过事件名称、参数或独立逻辑轨道表达；硬件资源树保持稳定，不随模型层改变。
- EP实例和请求归属可以作为逻辑分组或元数据，不改变共享物理链路的实际归属。

### 5.3 事件必须来自实际任务映射

每个算子或tile任务需要映射到明确的卡、Die、核和执行单元。

如果当前只知道核组总耗时，应补最小的核任务分配和资源占用模型，再生成核级事件。不能把同一个核组事件复制到每个core上，声称已经完成核级追踪。

允许利用对称性统一计算再展开，但必须有明确的映射依据，并保证按核划分后算量、数据量和资源占用守恒。

可以保留估算代价，但要标明估算来源和粒度。

单条事件至少记录：

`event_id、run_id、iteration_id、layer_id、op_name、card_id、die_id、core_id、unit_id、start_ns、end_ns、bytes、FLOPs、tensor/tile范围、dependency_ids、estimate_source`

字段只在适用时填写。共享NoC事件不能伪装成某个核独占的事件。

同一串行资源上的事件不能出现非法交叠。硬件存在多个并行通道时，按真实通道建立子轨道或明确容量限制。

### 5.4 表达实际传输链路和数据依赖

用Perfetto flow关联真实的生产者、传输和消费者事件，至少能追踪以下实际存在的链路：

- HBM读取、数据搬运、片内NoC传输和目标核数据就绪；
- Cube/Vec计算与后续数据搬运；
- MoE路由、Dispatch、目标专家计算和Combine；
- 跨Die、跨卡数据传输；
- draft结果到verification；
- 上一算子的输出到下一算子的输入。

这些关系按真实执行路径建立，不强制把可重叠阶段串行化，也不能仅凭事件时间相邻就添加依赖。

对每个传输任务保留：

- `transfer_id / tensor_id`
- 源资源、目标资源；
- 数据字节数；
- 路径或`route_id`；
- 实际经过的已建模链路；
- Calendar时隙或预留窗口；
- 数据就绪及消费依赖。

同一次传输在DMA、NoC、HBM或卡间接口上的事件应共享可追溯的关联ID，区分逻辑数据量和各物理链路承载的流量。

NoC可采用聚合传输事件，不必逐flit模拟；但链路占用必须来自调度器的实际路径和资源预留，不能事后按比例拆出不存在的逐跳时间。

### 5.5 展示等待、竞争及Calendar效果

除了执行事件，还应能定位：

- 等待数据；
- 等待计算资源；
- 等待HBM、NoC或卡间链路；
- 同步及依赖阻塞；
- Calendar预约窗口与实际传输；
- 双缓冲和预取带来的重叠。

排队等待与实际占用应分开表达，避免将所有等待时间误记成硬件忙碌。

适当增加counter轨道，例如：

- SRAM/HBM使用量；
- DMA或链路队列长度；
- Outstanding数量；
- 实际传输带宽；
- 活跃任务数；
- Calendar窗口利用情况。

只输出模型实际提供或可由事件可靠推导的统计量。

### 5.6 覆盖范围与文件规模

主trace必须覆盖选定工作点下：

- 全部64张卡；
- 捕获窗口内全部实际参与计算的核及执行单元；
- 实际使用的共享NoC、HBM和卡间链路；
- 完整主干、draft、verification及必要通信。

默认捕获预热后的一个完整投机Decode迭代；如果跨迭代流水影响稳态性能，捕获足够的连续迭代窗口。

代表性卡、核或层的放大视图是主trace的局部视图，不能替代全系统trace。

为控制文件大小：

- 扫描阶段可以只收集性能统计；
- 对选定配置使用相同参数、种子和映射重新运行并导出详细trace，重新核对对应性能点；
- 使用算子/tile/聚合传输事件；
- 支持指定迭代、层和时间窗口；
- 默认折叠不相关轨道，提供局部筛选文件；
- 保留主trace的完整覆盖信息，不用随机抽样冒充完整执行。

所有资源使用统一仿真时钟。记录时间单位、捕获窗口、卡核覆盖、模型层覆盖和事件粒度。

### 5.7 导入验证与预览图

实际使用Perfetto或Trace Processor导入生成的文件，检查：

- 文件可正常解析；
- 卡、Die、核和执行单元具有正确父子关系；
- slice时间和嵌套有效；
- flow能够关联对应事件；
- 串行资源无非法交叠；
- 存储与共享带宽约束成立；
- trace中的稳态迭代完成间隔与Pareto点使用的`T_step`一致。

如果存在跨迭代重叠，分别说明单次迭代跨度和稳态完成间隔，不能混用。

提供以下预览：

1. 64卡全局概览；
2. 一张代表性卡展开到核及执行单元的视图；
3. 一段包含数据传输、NoC和Cube/Vec计算的关键链路放大视图。

有可用Perfetto UI时实际打开检查并截图。若运行环境只能使用Trace Processor，完成解析和层级检查，交付原生trace及从同一事件数据生成的预览，并明确预览来源。

## 六、对比曲线及结果交付

### 对比曲线

950DT优先使用官方原始结果。如果短时间内找不到，直接从官方PNG数字化提取6个点，注明来源与近似误差，不因缺少原始数据而阻塞本轮交付。

WSE优先覆盖对应总并发：

`512、1024、2048、4096、8192、16384`

根据实际Attention分组换算每rank并发。可以补充其他并发点，容量或映射不可行的配置明确标记。

先生成固定映射曲线，再根据实际运行结果选择非支配点形成优化前沿。如果前沿来自多个映射，逐点记录配置并在图例中说明。

主要比较两条曲线共同速度范围内的每卡吞吐。插值用于读图估计时注明，不向有效点范围外外推。

“高于950DT”作为优化目标，数值由仿真产生。第一版未领先时，先交付实际结果和瓶颈，再实施有依据的优化并更新曲线。

### 必须交付

| 文件或结果 | 要求 |
|---|---|
| `decode_pareto_950dt_vs_wse_lite.png`及SVG | 两条曲线、统一坐标及清晰配置说明 |
| `wse_lite_decode.pftrace` | 全64卡的原生硬件分层Perfetto trace |
| `wse_lite_decode_focus.pftrace` | 从主trace对应数据导出的局部查看版本，保留必要祖先轨道和关联信息 |
| `perfetto_overview.png` | 全系统概览 |
| `perfetto_core_detail.png` | 卡/Die/核/Cube/Vec/搬运单元展开视图 |
| `perfetto_dataflow_detail.png` | 关键传输与计算依赖视图 |
| `trace_manifest.json` | 配置、时间单位、捕获范围、资源层级和覆盖信息 |
| 原始CSV或JSONL | 950DT基线、WSE候选配置及性能数据 |
| 配置与参数表 | 硬件、并行映射、暂定值及来源 |
| 结果说明与复现入口 | 最佳方案、提升、瓶颈、简化内容和运行方法 |

结果清楚标注“950DT官方离线benchmark”和“WSE-lite快速仿真预测”。

提供一个可复现入口，完成仿真、扫描、Perfetto导出和绘图，并实际执行。记录使用的代码版本、随机种子及日志。

最终答复先展示对比图和Perfetto预览，提供原生trace文件，再说明：

1. WSE采用的并行和数据放置方案；
2. 相同每用户速度下的吞吐提升；
3. SRAM及Calendar优化在trace中的具体表现；
4. 主要瓶颈和暂定参数；
5. 如何复现、打开trace并定位到具体卡、核和数据链路。

现在开始：先接续现有项目，跑通一个中等并发的完整工作点，导出按真实硬件资源分层的Perfetto trace，然后完成扫描、对比和优化。