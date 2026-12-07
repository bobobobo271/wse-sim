# 固定 EP64 六点对比

分支 `wse-sim_vs_950DT`。本入口仅运行一个固定部署，不调用旧 comparison 的并行配置搜索。

仓库根目录运行（依赖现有 Python 3.14 venv、numpy、matplotlib、orjson、protobuf、perfetto）：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py all --output outputs/fixed_ep64_mesh
```

六个 `b_per_rank` 为 8、16、32、64、128、256，分别对应全局请求数512至16384。完整 trace 仅在 b64 导出。`run --batch-per-rank 64` 可单独运行代表点；`render` 和 `verify` 不重新模拟。`all` 可以继续同一硬件配置的未完成点；修改配置后使用新的输出目录，已有硬件哈希不匹配时拒绝沿用结果。

```bash
PYTHONPATH=designs/wse_parallel ../.wse-toolchains/wse8-decode/venv/bin/python -m unittest fixed_ep64.test_network fixed_ep64.test_mapping
```

测试条件：固定 release=777 ticks 的相同消息与同一路由，分别开启/关闭采集；共享和不共享上联的两流对照；M=33、K=5120、N=2304 的非整 M32 块 GEMM 成本对照。这里核对事件模型的成本、容量和因果，不执行数值矩阵运算。

## 部署与硬件口径

- 64卡单实例，EP64、请求owner DP64、ENP64，CP/跨卡TP/PP均为1。
- 每卡4Die×34核，八个16核计算组；G0–G6固定主干槽位，G7共享专家，draft槽位G0–G2复用硬件。8辅助核不计入主矩阵峰值。
- 主干384逻辑专家+64副本、draft128逻辑专家+64副本。专家0–63的副本放在card+32，奇偶规则选其中一份。完整映射在各点 `placement.json`。
- 每方向跨Die带宽10 TB/s，现有四Die线形连接；10 TB/s为用户输入，方向和连接方式为本次假设。
- 每8卡full mesh，两两单向56 GB/s，每卡7个内部端口（合计392 GB/s）。每卡另有8个外部56 GB/s接口；这8张卡进一步共享8个56 GB/s服务器出口，即448 GB/s/server/方向。卡侧与服务器侧分别仲裁，8:1汇聚；上下行独立。两台路由器各接每server四个共享端口，属于明确假设。
- 56 GB/s端口与448 GB/s/server共享预算来自本轮用户输入，覆盖此前Atlas650E参考值。历史来源留在 `../configs/fixed_ep64/network_sources.json`，不作为当前预算。传播、credit和两路由器映射仍为模型假设。

## 模型和输出边界

代码按全部43层和输出阶段生成事件。FP4+scale真实计入SRAM容量，Vec转换与BF16 Cube成本分别预约资源。N64分片可能不均匀，逐核上限100 MB。公共权重溢出时产生显式refill；当前配置中HBM直接连接目标核SRAM，KV仍在owner HBM。SRAM之间的数据交换继续使用NoC。

这是事件级分析模型，路由为seed1017的确定性近似，tau=3.25为参考图的固定统计输入。未在本轮执行SSM指令或CPU数值oracle，也没有本轮全模型误差10%的校准证据。整段传输路径预约偏保守，特别是快慢链路混合的树传输，可能高估资源占用与延迟。Vec归约/采样以固定工作集流式处理，聚合任务的总流量不表示这些字节同时常驻。

`b64/wse_lite_decode.pftrace` 是完整原生 TrackEvent，包含所有采集资源和真实父子track；`event_id`关联压缩原始事件的完整参数和依赖。`b64/wse_lite_decode_focus.pftrace` 是layer20/card0详细窗口。每个服务slice的`queued_ticks`说明从依赖就绪到实际服务的等待。全部依赖在原始事件保留，原生flow箭头选择阶段边界。

所有图只读取运行结果或事件文件。顶层 `report.html`、`report_zh.md`、`performance.csv`、`decode_comparison.png/svg`、overview/card/die/core视图用于审查。容量、事件统计与最终验证结果随运行生成。GB/TB均为十进制，时间tick为1/66 ns。

## 单点调度修正复测

当前固定 EP64 入口默认使用 `gap_backfill`：允许已就绪任务填入资源预约之间的空闲区间。SRAM、Cube、Vec、搬运端口、HBM 和网络方向链路使用同一套区间约束。多跳传输先找到全部链路均可用的共同窗口，再一次提交；移动窗口时重算 Calendar。整个过程只访问预约边界，不逐 cycle 或逐 flit 推进。

只跑每卡 batch=64、全局4096，关闭 trace：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py run \
  --batch-per-rank 64 --scheduler gap_backfill --no-trace \
  --output outputs/fixed_ep64_gap_backfill
```

`--scheduler append` 保留旧调度策略，供控制变量对照。两种策略保持相同 seed、工作量、代价参数和批次同步。`summary.json` 中记录策略、回填计数、完整服务排空检查和宿主耗时。已完成轮次和每层的依赖下界用于回收过期预约；如果新任务试图访问已回收的历史，调度器直接报错。

该修正保留已有未来预约，任务只有能完整放入空闲区间时才提前执行；长任务仍可能等待。它是确定性的非抢占区间调度，尚未改成全局按就绪时间重排。专家批次收齐、整批返回和整条路径预约继续保留，便于单独测量本项修正的影响。回填后的事件按依赖生成顺序输出，时间戳不必单调；原始事件审计按区间检查重叠，Perfetto 解析使用 `--full-sort`。

```bash
PYTHONPATH=designs/wse_parallel ../.wse-toolchains/wse8-decode/venv/bin/python -m unittest \
  fixed_ep64.test_backfill fixed_ep64.test_network fixed_ep64.test_mapping -v
```

新增测试用固定 seed1017 的2000次区间请求对照独立占用表，并检查跨链路预约、Calendar、历史回收和 M33/K5120/N2304 的 FP4 GEMM 采集一致性。这些测试验证调度因果与资源互斥，不代表全模型数值精度或硅片时延校准。


## 历史基线与流水复现（mesh + 56 GB/s，HBM经r37）

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py run \
  --batch-per-rank 64 --scheduler gap_backfill --pipeline expert_streaming --no-trace \
  --output outputs/fixed_ep64_mesh_56g
```

主干和draft的routed expert、shared expert都使用两槽M32流水。槽从既有8 MB/core staging中划分，4 KB对齐，每槽最坏需求2.1504 MB，槽间距3.997696 MB。该槽的输出写回HBM完成后才能复用；池按card/group保留，跨层复用也遵守释放依赖。输入在HBM使用固定owner-major连续行布局；M32块只等待覆盖自己的输入桶，owner只等待覆盖自己输出范围的tile。总字节和计算量不因流水变化而减少。

`serial`保留原串行tile策略，`expert_double_buffer`仅启用双槽但保留整批输入/返回条件，`expert_streaming`再放开M32就绪与owner返回条件。固定组映射、EP/DP/CP/TP/PP不搜索。

HBM逻辑端口为每Die的r37，统一共享全卡10 TB/s服务预算。KV每个计算组经本Die端口发起读取，8组的8份返回各计HBM服务；没有一次读取免费复制到8个独立接口。每Die的r39接共享卡接口，带宽沿用128 GB/s router端口宽度；跨Die用r38。所有这些端口是网络接口，不是软件转发核。HBM端口数量、位置与出口宽度归属仍属于本场景的显式假设。

```bash
PYTHONPATH=designs/wse_parallel ../.wse-toolchains/wse8-decode/venv/bin/python -m unittest \
  fixed_ep64.test_ports fixed_ep64.test_mesh fixed_ep64.test_network \
  fixed_ep64.test_pipeline fixed_ep64.test_backfill fixed_ep64.test_mapping -v
```

31项测试涵盖：完整mesh全点对最短路、136个SRAM端点跨Die/跨卡可达、四Die共享卡端口、8卡共享服务器出口、流量计账、两槽容量/生命周期/尾块、固定owner行的非零独立数值重组检查、流水采集一致性。行重组oracle验证的是搬运/排布语义，不是全尺寸SSM或checkpoint数值验证。

最新参数与图：`outputs/fixed_ep64_mesh_56g/views/index.html`。独立第0层trace通过以下命令生成；它不是完整decode的截取，时间从0起、没有前层排队：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/capture_pipeline_layer.py \
  --output outputs/fixed_ep64_mesh_56g/layer0_trace
MPLCONFIGDIR=/tmp/wse-mpl ../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/render_fixed_ep64_case.py \
  --run outputs/fixed_ep64_mesh_56g --output outputs/fixed_ep64_mesh_56g/views
MPLCONFIGDIR=/tmp/wse-mpl ../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/render_pipeline_trace.py \
  --trace outputs/fixed_ep64_mesh_56g/layer0_trace --output outputs/fixed_ep64_mesh_56g/views
```

局部trace模拟完整64卡的单层，仅采集Card0资源与关联外部链路；HTML再筛选Core0/16/118及HBM，可缩放、平移、过滤并查看事件ID和依赖。原生.pftrace保留父子track和依赖flow。未采集资源不会标为空闲。

已完成的56 GB/s单点结果位于 `outputs/fixed_ep64_mesh_56g/report_zh.md`：Step为295.869 ms，10.985 tokens/s/user、703.013 tokens/s/card，宿主1218.11 s；完整算子工作量与上一轮相同，服务已排空。相对旧comb拓扑的流水版本601.333 ms下降50.80%，这是mesh、端点与带宽共同修改的结果。仅复核该单点而不要求六点全部存在：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/verify_fixed_ep64_case.py \
  --run outputs/fixed_ep64_mesh_56g \
  --baseline outputs/fixed_ep64_pipeline/b64/summary.json
```

检查条件：b64/global4096、同一测量工作量，1次预热+1次测量；验证端口口径、源码/配置哈希、每核容量、完整阶段工作计数及实际资源字节/服务时间上界。两次迭代合并的资源统计不能直接用作测量迭代的关键路径分解。

## 有限缓存与局部流水版本

`--dataflow local_pipeline` 选择新的数据流；`baseline` 保留原软件数据流。HBM连接方式单独由硬件JSON选择，因此当前配置下两种数据流都会使用HBM直连。要重现历史r37结果，应使用对应运行目录中的冻结配置与源码。

HBM 直连的 `local_pipeline` 在主干 routed expert 上默认采用 `--expert-matmul panel`。K512 双缓冲按 K128 计发射，两个已经就绪的 M32 块共用解包权重，FP32 部分和留在核内，最终统一写回。Draft、shared expert 和 Attention 沿用原计算路径。`--expert-matmul legacy` 可重现原 N64 分块路径。此项是事件模型；原生多 K 块 BF16 累加的校验尚未通过。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py run \
  --batch-per-rank 64 --scheduler gap_backfill --pipeline expert_streaming \
  --dataflow local_pipeline --no-trace --output outputs/fixed_ep64_dataflow
```

硬件JSON、效率系数、EP/DP/ENP部署及永久权重分片保持一致。变化如下：

- Attention的M32波次按query行分给组内16核，每核最多两个独立query。不同query有不同KV，因此分别执行M8-head矩阵工作；Q投影的列到行交换、输出返回列分片所需的gather/broadcast均有实际流量。M8沿用现有`tile_codegen`中M≤16的layout22路径。
- KV按query所有权scatter，组内不再向每核广播全量工作集；八个head组仍各自读取其工作集。新token的packed KV传输、读出、解包及BF16工作集写入显式计费。该修正补计了基线中没有独立收费的当前3/4个位置，比较报告会单列这部分Vec工作。
- 普通Attention层使用两个既有staging槽，index层保留单波次以独占4 MB workspace。Attention再次占用staging前等待本卡前一轮专家槽全部释放。普通层每槽分配2 MB workspace，其中mHC残差上界1.31 MB；主Attention槽需要3,121,152 B。
- 不可变公共权重使用每核未分配SRAM内最多4 MiB缓存。256 KiB块、LRU淘汰、最后读者依赖都显式保存。缓存从空状态开始，miss产生HBM/NoC/SRAM写入，hit仍执行原SRAM读取和计算；不改变永久张量位置。超过缓存容量的张量沿用基线路径。
- FP4专家采用N64分块：两份BF16权重缓冲、一份K128部分和数组。每个外层槽需要3,698,688 B，低于原3,997,696 B槽间距。解包写入、Cube读取、部分和读写、逐块启动和Vec归约均计费；计算峰值、效率和解包代价公式未下调。

网络树的安全优化另外实现为`network_schedule.install_independent_tree_schedule`：仅允许不共享有向链路的组件独立预约。共享边保留原Calendar/credit规则。这项优化在旧数据流第0/20层控制实验中时延不变、宿主开销增加，因此本轮完整case保留原网络预约策略。它不表示Calendar全局最优；更细的逐跳释放仍需补充并验证相应缓冲模型。

53项针对性测试覆盖基线回归、新的数据分片、独立M8查询、FP4部分和、有限缓存、槽生命周期和采集等价性。数值检查用seed1017的非零数据：每query不同KV、不同有效长度与mask、M/N尾块；它们验证变换和缓冲契约，不是完整checkpoint的生成质量或本轮SSM时延校准。

完整优化运行额外在summary中保存`phase_events`，包含全部64卡、全部层及两次迭代的Attention、MoE和LM head从依赖就绪到完成的真实区间。区间包含等待，不代表Cube持续忙；可独立生成较小的全case阶段trace，而无需导出全部物理事件。


## HBM直连每核SRAM（当前配置）

`configs/fixed_ep64/hardware.json` 设置 `hbm_connection_model=direct_per_core_sram`。每卡136个核的SRAM均可直接收发本卡HBM数据，不经过r37、普通NoC或跨Die链路。每卡128 GB容量、读写合计10 TB/s带宽，以及每核100 MB SRAM、原有1 TB/s SRAM服务预算保持不变。GB/TB使用十进制。

`direct_hbm.py` 在同一个持久调度器中同时预约卡级HBM端口和参与传输的SRAM端口。服务时间取总字节/HBM带宽与最慢端点字节/SRAM带宽中的较大值，再计入原有200 ns HBM和10 ns SRAM访问延迟。多个请求争用相同端口；消费者只能在完成事件后继续。该实现采用无中间缓存的保守联合预约，慢端点可能使HBM剩余带宽暂时不能被其他请求利用。

权重按实际非驻留列分片直接送入目标核；缓存refill只写一次SRAM。packed KV、SWA、index候选与专家输出按生产核直接写HBM。专家的完整输入若被16核分别读取，16份HBM流量均计入共享预算。跨卡MoE与Engram仍走网络，远端消息到达实际核SRAM后才访问该卡HBM。r37保留为普通mesh路由器，直连路径不再把它用作HBM端点。

复跑同一个完整代表点：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py run \
  --batch-per-rank 64 --scheduler gap_backfill --pipeline expert_streaming \
  --dataflow local_pipeline --no-trace --output outputs/fixed_ep64_hbm_direct
```

条件为64卡、EP64/owner-DP64/ENP64、每卡batch64、全局4096请求、128K上下文、nextn=3、tau=3.25；执行3层draft、40层主干及两种LM head，一轮预热后测量一轮。上述命令保存完整运行的阶段区间，随后可以生成全64卡阶段Perfetto与离线HTML：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/verify_dataflow_comparison.py \
  --baseline outputs/fixed_ep64_mesh_56g --optimized outputs/fixed_ep64_hbm_direct \
  --source-root outputs/fixed_ep64_hbm_direct/source_snapshot
MPLCONFIGDIR=/tmp/wse-mpl ../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/render_dataflow_comparison.py \
  --baseline outputs/fixed_ep64_mesh_56g --optimized outputs/fixed_ep64_hbm_direct
```

比较同时包含已实现的query行分片、有限权重缓存与FP4分块流水，不能把完整case的全部收益归到HBM直连。`tools/probe_hbm_direct.py`提供软件数据流相同的第0/20层隔离对照；完整step必须以完成后的`b64/summary.json`为准。未完成的旧拓扑优化运行保留在`outputs/fixed_ep64_dataflow`，其`run_status.json`标明被本次连接修正取代。

阶段trace覆盖完整运行中的Attention、MoE和LM head，包括等待时间；不表示这些区间内Cube持续忙。若需要全部物理资源事件，去掉`--no-trace`，另选新输出目录。完整详细采集的文件及宿主开销会显著增大。

本轮容量证据限于静态placement及已分配的cache/专家/Attention/通信缓冲。LM head超缓存权重shard仍采用聚合预取，完整临时布局待验证。现有SRAM与MEM写回端口分离，各按1 TB/s建模；本轮保留此假设。详见运行目录`validation/hbm_scope_audit.json`。

本次B64完整结果：Step 234.703 ms，13.847 tokens/s/user、886.228 tokens/s/card；对比历史r37基线295.869 ms缩短20.67%。本次同时包含局部数据流优化与端点暂存补计。宿主3632.00 s，比历史1218.11 s更慢，事件数从6.30亿增至16.39亿。67项测试、完整结果检查与两类Perfetto解析均通过；容量证据范围仍按上段限制。

相同配置的独立第0层详细窗口已通过以下命令生成和检查（完整运行阶段视图单独保存在`views/`）：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/capture_pipeline_layer.py \
  --dataflow local_pipeline --output outputs/fixed_ep64_hbm_direct/layer0_trace
MPLCONFIGDIR=/tmp/wse-mpl ../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/render_pipeline_trace.py \
  --trace outputs/fixed_ep64_hbm_direct/layer0_trace --output outputs/fixed_ep64_hbm_direct/layer0_views
```

## FP4反量化时延专项对照

当前 `fp4_unpack_scale` 聚合代价未通过与现有SSM可执行lowering的10%时延门槛。
`outputs/fp4_dequant_ssm/report_zh.md` 记录六次真实核执行：FP4/E8M0输入到BF16输出全部逐字节通过，退休及事务排空通过；同ELF的cycle/event原始事件、摘要与输出逐字节一致。

单核、1.65 GHz、SRAM首响应10 ns、1 TB/s条件下，N64、K128/2304/5120的快速预测分别为0.553/9.698/21.532 μs，现有原生完整路径分别为49.961/966.391/2229.126 μs。比较包括读取、解码、缩放、BF16写回；原生lowering包含八轮E8M0解码、大量中间SRAM读写和同步，快速侧只收费一次packed读、4个等效操作/权重及一次BF16写。因此这是当前两条实现的完整路径偏差，不是纯Vec算术或优化后反量化硬件的时延结论。

复现入口为 `tests/fp4_dequant_ssm.py`，汇总与哈希检查为 `tools/report_fp4_dequant_ssm.py`，具体命令见运行报告。此前八卡 `fast_runtime` 的核校准不能替代当前 `fixed_ep64` 公式的校准。本次只增加验证与记录，未修改生产代价参数或重跑64卡性能。

### SuperScalarModel Vector 校准

前五层对照入口接受 `--ssm-vector`。该选项按四个核内 PE 分配转换 tile，使用 SuperScalarModel 的原生向量事件计算专家 FP4 转换、Attention KV 转换和专家输出 BF16 cast 的服务时间。探针使用 32×32 tile，验证 FP4 和 FP8 到 FP32、乘 scale、FP32 到 BF16 的指令链。探针中的 scale 已展开成 FP32。仿真另计各组 scale 的解码和广播估计，并继续通过原调度器预约 SRAM、写回和共享向量资源。Softmax、top-k 等其他 Vec 算子沿用原模型。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tests/ssm_vec_scale_probe.py \
  --ssm ../.wse-toolchains/wse8-decode/ssm --output outputs/ssm_vector_probe_repro
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/compare_tiled_decode.py \
  --case matmul --capture-card0 --ssm-vector outputs/ssm_vector_probe_repro/summary.json \
  --reference outputs/fixed_ep64_comm_slots/full_once/b64/summary.json \
  --output outputs/ssm_vector_front5_repro
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/render_tiled_front5.py \
  --run outputs/ssm_vector_front5_repro --templates outputs/fixed_ep64_comm_slots/full_once/views
```

这组校准测量的是 tile 输入就绪后的向量服务。PE 泳道来自前五层仿真的 tile 分配。核内所有 PE 共用一次整核 Vec 预约，只有在转换完成后才释放给下一个整核操作。PE 预测区间与整核区间有重叠，统计忙时应使用整核轨。按旧流程比较时，`verify_vector_front5.py` 接收基线运行目录和校准后运行目录，验证软硬件配置、阶段完成情况及 PE 分片时间戳。

### 按就绪时间回传与合并

`compare_tiled_decode.py --combine-tile-rows 8` 把接收侧的合并和 FFN 后处理切成连续 token 块。每块只等待覆盖该块的专家返回桶和共享专家结果。路由用原来的随机种子和物理专家映射生成，返回桶的字节数与分包保持相同。一个桶覆盖多个块时，每块都在桶完成后消费对应的行。

`--return-ready-order` 用专家输出写入完成时间排序返回桶。先就绪的桶先预约同一组有限通信槽，时间相同时按归属卡、专家卡和物理槽排序。把两项开关分开可复现单层对照，`--layers 1` 用于快速检查第 0 层。前五层运行继续用 `render_tiled_front5.py` 渲染，再用 `verify_moe_ready_front5.py <基线目录> <对照目录>` 核对硬件配置、专家贡献数、合并总工作量和网络载荷。

### 索引前缀与候选合并

`compare_tiled_decode.py --index-prefix-merge` 让同一次 Attention 调用的各 query wave 复用不可变共享前缀的反量化结果。各请求仍独立处理私有后缀，保留完整 score 和 top-k 工作。反量化以 BF16 写回，score 按 BF16 读计费。候选合并按 query 行分到主计算核，每核持有一行的所有候选，复用已有索引工作区。对照中的 HBM 候选暂存和片上前缀配送照常收费。

`tools/probe_index_ready.py --reference <summary.json> --output <output.json>` 可独立复现 Card 0 第 2 层的两个对照。合并放置使用一个 32 行 wave。前缀复用对照使用 256 个验证位置，并在两侧都计入 BF16 工作集。

## B64 SRAM首响应控制

`run_fixed_ep64.py` 支持 `--sram-first-ticks 0`，仅覆盖本轮硬件参数，不改默认JSON。
普通算子与FP4分块路径原来硬编码的660 ticks已统一读取 `sram_first_ticks`；HBM直连端点也使用该参数。HBM自身首响应、带宽、计算成本和网络参数保持原样。省略覆盖参数仍为10 ns。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py run \
  --batch-per-rank 64 --scheduler gap_backfill --pipeline expert_streaming \
  --dataflow local_pipeline --sram-first-ticks 0 --no-trace \
  --output outputs/fixed_ep64_sram0_reproduce
```

`fixed_ep64.test_sram_latency`固定相同算子、核和字节，只改660→0，检查每个读取阶段恰好减少660 ticks，Vec/MEM忙时、字节、计算量和事件数保持一致，采集与快速路径一致。连同FP4分块及HBM直连回归共14项通过。
完成的B64结果可用 `tools/report_fixed_ep64_sram.py --run 输出目录` 对照原HBM直连基线及锁定的DeepInfer 950DT读图数据；结果必须通过工作量、逐资源字节、阶段依赖和排空检查，才生成对比报告。

### 有限通信槽与无预热单步（2026-12-04）

`--comm-slots N` 将原每核1,000,000 B通信区划分为N个有限槽（N>1时槽跨度向下按4 KB对齐）；超槽消息按完整行拆分。槽按最早可用时间确定性分配，仍等待网络完成及接收消费后释放，保留共享带宽和反压。多槽降低由单槽引入的提交顺序依赖；暂未提前到源注入完成释放，也未改变集体通信路由。

`--warmup-iterations 0` 只执行一次完整draft、40层主干、输出头与采样。初始权重布局照常预装载，运行期缓存填充计时；这是无预热的一步，报告不标为稳态。资源统计使用`resource_stats`和`resource_stats_iteration_count`；默认预热1次仍兼容旧字段。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/scan_comm_slots.py \
  --slots 1 2 4 8 16 --output outputs/fixed_ep64_comm_slots/scan

# 将N替换为scan_summary.json中的best_slots；不会自动改变硬件配置文件。
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_fixed_ep64.py run \
  --batch-per-rank 64 --scheduler gap_backfill --pipeline expert_streaming \
  --dataflow local_pipeline --sram-first-ticks 0 --comm-slots N \
  --warmup-iterations 0 --no-trace --output outputs/fixed_ep64_comm_slots/full_once
```

五层扫描固定B64/全局4096、128K、seed1017，连续主干0–4层（包括embedding、Engram、source2的index/KV更新），无预热、不包含draft及LM head。按模拟完成时间选本次扫描集合中的最快槽数，不能据此声称所有槽数的全局最优。验收比较算子账本、端到端网络payload与容量；消息分片可能改变事件数和flit填充字节，这是计入模型的实际开销。

### MoE 回传到请求卡 HBM

`--moe-peer-return` 将远端专家的 BF16 结果提交到请求卡 HBM，接收槽在提交完成后释放。本卡专家的结果留在原有专家输出区。每个合并组默认包含 32 个 token，只等待涉及该组的专家返回桶和共享专家结果。仿真按所需行数计入 HBM 聚合读及目标核的 SRAM 写。一桶涉及多个合并组时，这些组中的对应行在该桶提交后才可读取。

每卡固定预留 62,914,560 B 回传空间，覆盖最大 batch 下的六路主干专家贡献。网络、HBM、核 SRAM 和现有通信槽各自保留原有容量与仲裁。配合 `--return-ready-order` 使用时，发传输前检查对应专家输出、发送端和接收端槽位。优先队列取出任务时重新检查槽位，防止早先排队的任务使用已经分给其他传输的槽。

前五层对照使用每卡 64 个请求、128K 上下文、固定种子路由、无预热。已有控制组和 SSM（SuperScalarModel）向量校准产物可直接用于复现。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/compare_tiled_decode.py \
  --case matmul --fp8-dispatch --unicast-flight-overlap --mhc-split-k \
  --index-prefix-merge --index-full-scan-two-banks --moe-stripe-endpoints \
  --moe-peer-return --return-ready-order \
  --ssm-vector outputs/ssm_mhc_split_k_front5/vector_probe.json \
  --reference outputs/fixed_ep64_comm_slots/full_once/b64/summary.json \
  --output outputs/ssm_peer_credit_front5_repro
```

完整仿真入口 `run_fixed_ep64.py` 也接受这两个回传开关。选择 `--dataflow local_pipeline` 后运行。完整入口的其他优化选项由其硬件配置和命令参数决定。

### Attention 输出投影和索引归约

`--attention-wo-b-split-k` 让八个计算组分别使用本组 `wo_a` 产出的 1,024 列作为 `wo_b` 输入。各组完成同一个输出的部分矩阵乘法，用请求卡 HBM 暂存 FP32 部分和。输出列的归属核读取八组部分和，按 FP32 求和后写回 BF16，再广播隐藏状态。两个 M32 波次复用 10 MiB HBM，卡内链路、HBM 总带宽及 SRAM 端口沿用原预算。

`--index-hierarchical-topk` 在已启用双波次缓冲的全扫描索引层生效。每个 Die 先为每个查询选出前 512 个候选，再将四份候选合并。候选以分数降序、位置编号升序排序。历史扫描和局部打分量保持一致，跨 Die 交换计入现有网络。长序列候选从 SRAM 与 HBM 按原索引数据流搬运。

在上一节的五层命令中加入两个开关，并指定新的输出目录，即可复测。本轮单卡验证固定 256 个验证位置，覆盖第 0、2、20 层。独立数值测试覆盖并列分数和八路 FP32 归约。生产仿真记录的是这两种数据流的事件及资源预约。

### Attention 与 MoE 按波次交接

`--attention-moe-overlap` 用于前五层入口。每个 Attention 波次最多含 32 个验证位置。写回后即在同一银行中运行该波的前馈超连接、路由和 MXFP8 打包，并提交共享专家输入及打包后的分发输入。该银行等这些写入和路由结果全部可见后才复用。专家计算仍在本卡相关银行排空后进入；分发可在请求卡其余波次仍在运行时开始。

物理专家映射和每个分发桶的行数沿用原路由。发送前按桶里的请求波次检查路由和打包依赖，同时检查收发缓冲槽。分发打包直接读取银行中已经归一化的激活，进入 HBM 的 BF16 副本供共享专家使用。模型保留原来的 HBM、片上网络、跨卡链路和收发槽约束。

复测时在上一节的前五层配置上加入 `--attention-moe-overlap`，并使用新的输出目录。摘要中的 `wave_dispatch_profile` 记录每卡每层的首包与末包到达时间，以及请求卡 Attention 全部结束前已到达目标专家输入区的行数。

### 按列归约、路由权重复用与专家分块

`--attention-owner-projection` 需要分 K 的输出投影。128 个主核各自从 HBM 中取本核负责的 40 列，在 SRAM 中求八路 FP32 部分和，再写回 BF16。多流超连接按隐藏坐标作后处理，输出列随残差的既有归属走。

`--moe-router-bank-tail` 需要分批交接。对能容纳且未常驻的 FP32 路由权重，从 HBM 读取两个 K 半区，每个半区放进一个 Attention 暂存银行的未用尾部。一个卡和层只填一次，由该层各波次复用。全扫描和重索引层沿用普通权重缓存。

`--moe-arrival-tiles` 需要分批交接和 panel GEMM。目标专家保持分发写入的 HBM 行地址。组块时按每个输入桶的实际到达时间排序，同拍以请求卡编号为序。每个 M32 计算块按地址段读取输入，每段单独预约 HBM 和目标核 SRAM。输出按新行序写回，回传用请求卡对应的输出偏移。Attention 银行释放和上一块的复用依赖继续参与调度。

用以下配置复现三项都开启的前五层对照。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/compare_tiled_decode.py \
  --case matmul --fp8-dispatch --unicast-flight-overlap --mhc-split-k \
  --index-prefix-merge --index-full-scan-two-banks --moe-stripe-endpoints \
  --moe-peer-return --return-ready-order --index-hierarchical-topk --attention-wo-b-split-k \
  --attention-moe-overlap --attention-owner-projection --moe-router-bank-tail --moe-arrival-tiles \
  --ssm-vector outputs/ssm_mhc_split_k_front5/vector_probe.json \
  --reference outputs/fixed_ep64_comm_slots/full_once/b64/summary.json \
  --output outputs/ssm_arrival_tiles_front5_repro
```

### 接收端连续写入与解包权重复用

`--moe-receiver-append` 在目标专家的接收端按已到达的桶分配连续行地址。每个桶只预约一次，同桶的分片复用这次预约。计数器使用既有通信 SRAM 的 8 B 空间。模型为每次预约计入 3 个核周期，跨层清零计入 1 个核周期，两项开销均为建模假设。计算块等参与的输入写入完成后才读，回传根据重排后的输出行地址定位请求归属卡。该开关与 `--moe-arrival-tiles` 对应不同的输入布局，两者择一。

`--expert-decoded-panels` 将 gate 和 down 的已解包 BF16 面板保存在该层专家的暂存区，供后续 M32 块复用。面板首次转换、写入和后续读取均计费。暂存区峰值为 7,839,744 B/core，包含计算缓冲，受既有 8 MB/core 预算限制。模型使用同一套已校准的 Vec 转换时延，并执行相同形状的 BF16 Cube 计算。

在上面的命令中用 `--moe-receiver-append --expert-decoded-panels` 替换 `--moe-arrival-tiles`，即可重跑前两项优化。条件为 64 卡，单卡 64 请求，每请求 4 个主干验证位置，128K 上下文，冷启动计一次主干第 0–4 层。各组沿用同一拓扑、硬件容量和路由 seed，均在该范围内处理 491,520 个专家贡献，并完成所有资源事务。

| 配置 | 五层模拟时间 |
|---|---:|
| 请求归属核归约、路由权重复用 | 6.219 ms |
| 加接收端连续写入 | 6.077 ms |
| 再加 gate/down 已解包面板复用 | 5.824 ms |
| 再加 G7 共享专家按块启动 | 5.771 ms |

`--moe-shared-wave-overlap` 是独立的 G7 实验开关。在 G7 剩余 SRAM 中放置两个共享专家工作区。每个 32 行块等自己的 Attention 输入写回后就可以启动，并与后续 Attention 竞争现有硬件资源。同一工作区在上一块输出写回后才复用。它沿用现有权重位置和缓存配额，G7 峰值为 99,725,312 B/core。该开关可与上面的接收端连续写入和面板复用一起运行。五层对照的 2,560 个共享专家输入块均在本卡本层 Attention 缓冲全部释放前可用，五层累计节省 53.68 µs。完整仿真仍以独立的 40 层运行验证。

### 分批分发与完整候选分片

`--moe-split-dispatch` 将一个请求归属卡到同一专家的分发拆成 128 行发送窗口，每个窗口只等自己的 Attention 输入和路由。各窗口独立预约接收地址并保留回传标识。每个 32 行合并块只等待包含其贡献的窗口。该实验需要 `--moe-receiver-append`，通信槽和 HBM 端口数沿用对照。

64 卡、每卡 64 请求的第 0 层中，Attention 结束前可用的专家输入从 32,412 行增至 52,749 行。读写总字节数相同，HBM 请求增加了 73,944 次，仿真时延由 0.944 ms 增至 1.032 ms。复测时可在上一节命令中加 `--moe-shared-wave-overlap --moe-split-dispatch --layers 1`。默认沿用原分发方式。

`--index-implicit-positions` 用于 65,536 位置的全扫描和分层 top-k。128 个核按连续位置分片，每核有 512 个分数，等于该层的 top-k 上限。保留全部分数并按原位置顺序写入 HBM。Die 端从分片编号和片内偏移恢复位置，再按分数降序、位置升序归约。恢复位置的向量操作单独计入 Die 合并。更大的 131,072 位置来源层继续做每核 top-k，交换时携带位置字段。

复测时用上一节配置，加入 `--moe-shared-wave-overlap --index-implicit-positions`。该优化覆盖分数已经生成后的数据流。快速模型继续用聚合 `index.score` 表达上游的打分，目前没有单独校准长上下文的 32 头 ReLU、加权和归约尾段。短上下文的原生 SSM 打分及向量归约验证在 `tests/index_head_composition.py`。

同样的 64 卡 B64 冷启动五层对照中，索引分数与注意力矩阵乘法的工作量相同。第 2 层从 1.478 ms 降到 1.443 ms，五层从 5.771 ms 降到 5.731 ms。全系统在第 2 层分别少读和少写 4,294,967,296 B（4 GiB）HBM 数据，仍处理 491,520 个专家贡献，所有事务排空。此处保留原分发方式。

`--expert-up-panel-cache` 将 `up` 投影的部分已解包面板放到 routed expert 各核剩余的 SRAM。每核只分配能完整容纳的 65,536 B 面板，权重、工作区和已有缓存的物理地址保持原位。首次解包后写缓存，后续块只读本层的副本，下一层重新填充。该开关需要 `--expert-decoded-panels`。每卡用 137,560,064 B 额外 SRAM，单个核峰值 99,995,648 B。第 0 层从 0.944 ms 降到 0.939 ms，五层解包工作量减少 62.29%，但五层时延从 5.731 ms 增至 5.738 ms。最快配置沿用 gate/down 两组面板缓存。

### 回传网络分段与原生缩放成本

`--moe-return-burst-payload-bytes 32760` 将较大的专家回传，在原收发槽内按链路有效载荷拆成多个传输。32,760 B 是 52 B 有效载荷的整数倍，分段前后同一路径的线上字节数一致。各段独立预约原有的链路，通信槽等全部分段完成后再释放。源端 SRAM 读取、目的端 SRAM 写入及两端 HBM 事务均保持原粒度。单层追踪中，最慢贡献从专家输出到请求卡可读的时间由 53.95 µs 降到 40.93 µs。

`--ssm-native-e8m0` 读取实际 SuperScalarModel 转换探针。探针从打包 FP4 或 FP8 及每 32 元素一个 E8M0 指数缩放码开始，执行两条 `TCVT`、一条逐行广播乘法 `TROWEXPANDMUL` 和 BF16 转换。一次测试涵盖 32×32 元素，四个处理单元各执行 16 次。时序执行后的单元输出逐字节核对，探针另保存可复算参考、运行命令、二进制哈希和各段事件。实测四单元最慢链为 FP4 147 核周期和 FP8 146 核周期。快速模型用该实测值替换原有 E8M0 缩放展开估算。E4M3 缩放的路径继续使用原本的成本。

```bash
PYTHONPATH=designs/wse_parallel/kernels:designs/wse_parallel/tests \
  ../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tests/ssm_vec_native_scale_probe.py \
  --ssm ../.wse-toolchains/wse8-decode/ssm --output outputs/ssm_native_e8m0_repro
```

复跑五层时，沿用上一节的完整候选分片和共享专家开关。加入 `--moe-return-burst-payload-bytes 32760 --ssm-native-e8m0 outputs/ssm_native_e8m0_repro/summary.json`。端口、链路、缓冲槽和 SRAM/HBM 带宽取同一配置。原生探针覆盖常驻向量块的执行与数值，整层仍由事件模型推进。

64 卡 B64、128K 上下文的五层对照中，原配置为 5.731 ms，仅开启回传分段为 5.672 ms，叠加原生缩放成本为 5.551 ms。三组的 HBM 请求数、HBM 读写字节、通信有效字节和每核通信槽容量一致，各完成 491,520 个专家贡献。

`--moe-return-egress-sender` 选择专家组内距本 Die 现有出口路由最近的核发包。专家输出仍写入本卡 HBM，从新发送核的既有 SRAM 通信槽读取并发出。第 0 层在分段和原生缩放都打开时由 0.914 ms 降到 0.909 ms。该开关仍是单层实验，五层结果使用原发送核。

### 源卡 SRAM 保留专家回传结果

`--moe-return-source-sram` 使用专家组各核 8 MB 暂存区的空余尾段，保存 down 投影写回的 BF16（Brain Floating Point，16 位浮点）输出列分片。实测配置的每核暂存范围是 `[7839744, 7999744)`，最多容纳 250 行，每行每核 640 B。发送时，已有的核间网络将这些列分片汇入原通信槽，再沿原路径发回请求卡。结果在请求卡提交到 HBM 后才对合并可见。本卡专家结果沿用 HBM 读取路径。源卡暂存区跨层复用之前会等待上一层的发送端读完；与该区重叠的 Attention 工作区也按这个条件放行。

默认只让输出整组能装进暂存区的专家采用该路径。加 `--moe-return-sram-spill` 后，每组在同一范围内保留前 250 行，尾行写入 HBM。一个消息跨过第 250 行时，SRAM 和 HBM 分别填同一发送槽内的对应字节段，两段均就绪后发送一次。两种路径使用同一组硬件和参数，每核通信槽仍是 8 个、共 983,040 B，跨卡回传维持 BF16。代码把新增的组内 NoC 搬运计入同一网络调度。

在前五层原生缩放及回传分段命令上加上述开关即可复现。`--layers 1` 只测第 0 层，`--layers 5` 测第 0–4 层。输出摘要中的 `moe_peer_return` 记录由源卡 SRAM 发出的行数和新增的组内网络载荷。`memory.moe_return_source_sram` 是既有暂存区里的相对地址范围。

本轮复测条件为 64 卡、每卡 64 请求、128K 上下文、每请求 4 个主干验证位置，同一路由 seed，冷启动只测主干第 0–4 层，排除 draft 和预热。原对照为 5.551 ms，整组保留为 5.467 ms，仅溢出行写入 HBM 为 5.458 ms。第三组中 96.73% 的远端专家行由源卡 SRAM 发出，五层合计少写、少读各 4.793 GB HBM，同时新增 4.493 GB 组内 NoC 有效载荷。跨卡回传载荷、491,520 个专家贡献和矩阵乘工作量一致，所有事务均已排空。运行目录 `outputs/ssm_sram_spill_front5` 保存对照校验与交互式阶段泳道。

### 滑窗 KV 快照及查询间共享

`--swa-verify-reuse` 按请求在核内保存滑窗注意力（SWA）的历史行。相邻的两个验证位置读同一个历史快照，并引用同一组四个新位置的 KV。对应各查询位置的因果掩码、QK/AV 矩阵乘和选中的压缩 KV 均保留。先完成所有组的历史环形缓冲读取，再提交当前批次的环形写入。独立请求的行仍分别读取。原生 Vector 转换成本沿用同一探针。

在前一节启用源卡 SRAM 回传和 HBM 溢出的命令上再加 `--swa-verify-reuse`，使用新输出目录。64 卡 B64 前五层从 5.458 ms 降到 5.398 ms，SWA 历史读取全系统合计减少 22.319 GB（十进制）。已保留各相位时间、容量和字节守恒检查，以及 64 卡阶段级泳道。

### 索引打分的分块对照

`--index-score-keys reload` 与 `--index-score-keys resident` 是可选的比值实验。两者都分发查询和逐头权重，执行同形状的 Cube 打分、Vec 逐头加权归约和原有 top-k。`resident` 只保留完整的共享前缀 N64 键块。混有请求私有键的最后一个块仍随查询读取。两条路径都使用同一份两银行暂存布局，Vec 归约时延采用转换探针和向量成本公式，尚未校准为融合原生内核。

第 2 层单卡隔离观察保留目标维度、每卡 64 请求和 8 波验证位置。共享键驻留把键读取由 4,294,967,296 B 降至 654,311,424 B。相同的显式查询分发和逐头归约条件下，Attention 由 1.098207 ms 降到 1.097406 ms。旧聚合打分在同一观察窗口是 0.872768 ms。五层对照沿用旧聚合索引路径，已单列这处建模差异。

### B64 完整一步及同轮前五层泳道

在上述固定 EP64 配置上使用 `--full-step --capture-card0`。同一调度实例按顺序完成三层草稿、40 层主干、输出投影、采样和状态更新。配置为 64 卡、每卡 64 请求、128K 上下文，一次运行，无预热。主干第 0–4 层采集 Card 0 及相关卡间链路的硬件服务，同时保留所有卡的阶段时间。两个 HTML 文件均以整步开始为时间零点。

从仓库根目录运行。使用装有 NumPy 的 Python，已验证的环境为 Python 3.14.7。脚本使用随仓库提供的硬件配置、向量校准结果和 HTML 模板。

```bash
PYTHON=../.wse-toolchains/wse8-decode/venv/bin/python \
  bash snapshot/ep64-b64/run.sh outputs/ssm_latest_b64_full40_repro
```

对比使用锁定版本的 DeepInfer 950DT 官方 B64 读图点。两边按每步平均 3.25 个输出 token 折算。WSE-lite 的主干验证数为每请求四个位置，路由采用 seed 1017 的确定性近似。完整一步由事件模型调度，部分 Vec 成本来自四 PE 探针。阶段覆盖、专家贡献、逐核容量和事务排空检查写入 `verification.json`。
