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

### 跨服务器专家回传端口选择

`--moe-adaptive-return-path` 在现有八条服务器端口路径中，选择能够最早开始服务的路径。同一候选仍使用同编号的服务器发送和接收端口，保留原有链路预约、传播和 credit 规则。若最早时间相同，保留原路径。分段回传仍等全部数据到达才提交到目的卡 HBM。此开关只作用于跨服务器的专家回传。

在已验证的 B64 配置上运行单层对照。两组硬件与路由 seed 相同，均为 64 卡、128K 上下文、无草稿和预热。第 0 层由 0.888239 ms 降到 0.858763 ms，保留 98,304 个专家贡献、990,474,240 B 回传载荷和相同 HBM 读写量。

同一条件下，主干前五层由 5.398075 ms 降到 5.252044 ms，缩短 2.71%。两组均排空，路由专家矩阵乘工作量、491,520 个贡献和 4,954,501,120 B 回传载荷一致。跨层到达顺序改变了暂存命中，HBM 读、写各减少 153,600 B。结果和可展开泳道保存在 `outputs/ep64_adaptive_return_front5/`。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/compare_tiled_decode.py \
  --case matmul --fp8-dispatch --unicast-flight-overlap --mhc-split-k \
  --index-prefix-merge --index-full-scan-two-banks --moe-stripe-endpoints --moe-peer-return \
  --return-ready-order --index-hierarchical-topk --index-implicit-positions --attention-wo-b-split-k \
  --attention-moe-overlap --attention-owner-projection --moe-router-bank-tail --moe-receiver-append \
  --expert-decoded-panels --moe-shared-wave-overlap \
  --ssm-vector snapshot/ep64-b64/vector_probe.json --ssm-native-e8m0 snapshot/ep64-b64/native_e8m0_probe.json \
  --moe-return-burst-payload-bytes 32760 --reference snapshot/ep64-b64/reference.json \
  --moe-return-source-sram --moe-return-sram-spill --swa-verify-reuse \
  --layers 5 --capture-card0 --moe-adaptive-return-path --output outputs/ep64_adaptive_return_repro
```

### 专家矩阵乘的 N64 原生对照

SuperScalarModel 原生探针覆盖 M32、N64、K5120，K 轴拆为十个 K512 块，使用 Vec 显式累加 FP32 部分和。测试使用 seed 1059 和 19 个有效行，完整输出与独立数值参考逐字节一致。预展开 BF16 路径耗时 227,874 个核周期，保留块缩放的低精度路径耗时 110,253 个核周期，其中 FP4 权重转换为 FP8 后进入 Cube。这里的周期属于单核对照，五层运行继续使用原有专家成本模型。

每个 K512 块的 Cube 忙时由 2,323 拍降到 1,183 拍。两条路径的 FP32 累加指令均为 76 拍。单块 K1024 的低精度对照出现输出差异，当前原生结论限定在 K512 分块。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tests/native_expert_mx_chain.py \
  --ssm ../.wse-toolchains/wse8-decode/ssm --cols 64 --panels 10 --valid-rows 19 \
  --seed 1059 --output outputs/ssm_expert_n64_repro
```
### 索引私有历史复用与压缩投影并行

在双银行全扫描路径上，`--index-reuse-private-history` 让同一请求的四个验证位置复用一次私有历史键读取和反量化。所有查询仍独立打分和做 top-k。共享前缀、查询的候选数和暂存上限沿用对照。

`--kv-split-compression-gate` 把压缩比为 2 的源层门控矩阵按列放到 G0 后 8 核，前 8 核执行压缩投影。两个投影的归约结果按 FP32 写回。门控列通过原有 Die 内 NoC（片上网络）送回对应的压缩核，在两路结果可见后才开始池化。

`--index-query-overlap-compression` 允许索引查询投影在查询低秩表示就绪后开始。私有键读取仍等待本波压缩 KV 的 HBM 写入完成。该开关使用现有的全扫描打分成本和精度口径。

从仓库根目录重跑。复现目录中保存了本次使用的两份向量成本文件，硬件和调度配置与原对照逐字段一致。

```bash
python3 designs/wse_parallel/tools/compare_tiled_decode.py \
  --case matmul --layers 5 --capture-card0 \
  --reference snapshot/ep64-b64/reference.json \
  --ssm-vector snapshot/ep64-b64/vector_probe.json \
  --ssm-native-e8m0 snapshot/ep64-b64/native_e8m0_probe.json \
  --fp8-dispatch --unicast-flight-overlap --mhc-split-k \
  --index-prefix-merge --index-full-scan-two-banks --index-hierarchical-topk --index-implicit-positions \
  --attention-wo-b-split-k --attention-owner-projection --attention-moe-overlap --moe-router-bank-tail \
  --moe-stripe-endpoints --moe-peer-return --return-ready-order --moe-receiver-append \
  --expert-decoded-panels --moe-shared-wave-overlap --swa-verify-reuse \
  --moe-return-burst-payload-bytes 32760 --moe-return-source-sram --moe-return-sram-spill \
  --moe-adaptive-return-path --index-reuse-private-history \
  --kv-split-compression-gate --index-query-overlap-compression \
  --output outputs/ep64_index_compression_front5_repro

python3 designs/wse_parallel/tools/render_tiled_front5.py \
  --run outputs/ep64_index_compression_front5_repro \
  --templates snapshot/ep64-b64/view_templates --hide-pe
```

单卡第 2 层隔离对照执行 256 个验证位置，保留完整 128K 上下文。Attention 由 0.853 ms 缩短到 0.797 ms。私有键合计少读 26,738,688 B，压缩投影、索引打分及 top-k 的计算量相同。

64 卡前五层均使用每卡 64 个请求、每请求 4 个验证位置、128K 上下文和路由 seed 1017。测量不含草稿与预热。启用三个开关后，前五层由 5.252044 ms 降到 5.184301 ms（1.29%），第 2 层由 1.334828 ms 降到 1.276954 ms。两次仿真均排空，完成 491,520 个专家贡献，回传有效载荷均为 4,954,501,120 B。全系统少读 1,944,643,584 B HBM。单核 SRAM 峰值为 99,999,744 B，整卡 HBM 占用为 21,936,220,536 B。

结果目录为 `outputs/ep64_index_compression_front5/`。`front5_timeline.html` 展示 64 卡阶段，`resource_timeline.html` 可展开 Card 0 的 Die、Core、矩阵和向量单元及搬运事件。`verification.json` 保存逐层对照，以及从原始区间统计的 Card 0 单元利用率。此处使用事件模型验证数据量和依赖顺序，完整 40 层对比沿用此前的实测仿真记录。

### 首个路由专家块与 Attention 重叠

`--moe-early-expert-tile` 在 G1–G6 复用第 0 个 Attention 暂存银行的尾部，每核使用 872,448 B。它容纳一个 32 行块的打包输入、反量化输入、局部投影和 K 分块暂存。G0 同时保留路由权重暂存。需要索引暂存的层沿用原调度。该开关需要已有的分批交接、接收端追加和非 MX 的分块矩阵乘路径。

首块等待组成它的全部接收写入、目标卡进入当前层，以及相同专家组的前序暂存释放。它沿用原有 Cube、Vec、SRAM 和 HBM 服务。首块计算完成前，普通专家暂存和面板缓存保持原来的依赖关系。后续各块沿用原来的到达顺序，回传仍按每条贡献完成后发出。

按上一节的前五层命令加 `--moe-early-expert-tile`，将输出目录改为 `outputs/ep64_early_expert_front5_repro`。指定 `--layers 1` 可复跑单层对照。

在 64 卡、每卡 64 请求、128K 上下文、seed 1017 的冷启动对照中，第 0 层从 0.858763 ms 降到 0.842517 ms，前五层从 5.184301 ms 降到 5.118097 ms（1.28%）。1,536 个专家首块使用了暂存尾部，其中 1,510 个在本卡 Attention 暂存释放之前读完输入，591 个已提交输出。两次仿真都完成 491,520 个专家贡献，专家矩阵乘工作量和 MoE 通信载荷一致，所有事务排空。每核 SRAM 峰值仍为 99,999,744 B。

`outputs/ep64_early_expert_front5/` 保存仿真摘要、核验结果和交互式泳道。独立的 64 卡单层探索在 `outputs/ep64_early_expert_analysis/layer0_followup_probes.json`，与五层结果分开计时。

### Engram 查表和键值投影预取

官方模型先按输入 token 计算 n-gram 哈希，再由 Engram 的查表和键值投影生成键和值。只有最后的门控需要当前层收到的隐藏状态。`--engram-prefetch` 将这条独立支路放到前一层。各目的卡使用每 Die 已有的第二个辅助核进行 Engram 通信。结果先写入请求卡 HBM 的打包暂存，再在辅助核做 FP8 反量化，按逻辑行序写回。八个计算组分别等待自己的专家暂存释放，读取同一份展开的输入并执行各自的投影列。门控等待投影和上一层残差都就绪。

该数据流沿用固定的表分片和均衡哈希近似。打包行暂存、展开行暂存分别计入每卡 HBM，共 4,767,744 B。反量化在辅助核独立 SRAM 区执行，矩阵输入和中间结果使用现有主核暂存区，并避开仍待回传的专家结果。

复跑前五层时，在上一节配置加 `--engram-prefetch`，输出目录使用 `outputs/ep64_engram_prefetch_front5_repro`。用 `--layers 2` 可做无草稿、无预热的第 0–1 层对照。

在 64 卡、每卡 64 请求、128K 上下文、seed 1017 的对照中，原调度两层用时 1.916271 ms。首版预取沿用 MoE 的辅助端点，两层用时 2.137186 ms。改用空余端点并按组移交后，两层用时 1.759720 ms，第 0 层保持 0.842517 ms。两次对照的键值投影工作量一致，各处理 196,608 个专家贡献并将事务排空。

同一配置的前五层由 5.118097 ms 降到 4.955543 ms（3.18%）。其中第 1 层由 1.073754 ms 降到 0.917203 ms。两次均执行 491,520 个专家贡献，MoE 回传有效载荷为 4,954,501,120 B，事务全部排空。开启预取后，每卡 HBM 占用 21,940,988,280 B，每核 SRAM 峰值 99,999,744 B。最忙的一条服务器共享链路在整段五层窗口内达到原始单向线速的 47.59%。全系统矩阵单元和向量单元的忙时占比分别为 23.84% 和 32.64%，分母是 8,192 个主矩阵核和 8,704 个物理核各自的完整测量窗口。

`outputs/ep64_engram_prefetch_front5/` 保存阶段泳道、Card 0 的硬件泳道和仿真摘要。预取事件显示在发起管线的第 0 层。独立的 SuperScalarModel 核探针保存在 `outputs/ep64_cross_layer_analysis/native_wkv_comparison.json`。它用已量化的操作数测了 32×64×6144 投影和 19 行有效输入的填充对照，FP8 配显式 FP32 归约均逐字节通过。前五层模型沿用原矩阵乘计时。

### 索引层专家首块与跨块回传

`--moe-early-expert-index` 为 G3–G6 的每个主计算核从各自剩余 SRAM 中划出 872,448 B，用于索引层的首个 M32 专家块。已驻留的权重和索引工作区地址保持原位。输入写入和到达当前层后，首块可在本卡 Attention 的索引工作区仍占用时运行。后续块继续使用原暂存区和释放依赖。

`--moe-stream-return-tiles` 将横跨多个专家输出块、且完成时刻不同的回传桶按输出块切开。每个片段携带对应行的合并组掩码，等待自己的生产块，再预约原来的缓冲槽、链路和目的 HBM。各合并组只等覆盖本组的可见行。路由、专家计算行数和回传有效载荷沿用对照。分段可能增加包边界和 HBM 请求数。

沿用上一节的 B64 前五层配置，加入上述两个开关即可复现。输出目录使用 `outputs/ep64_index_overlap_stream_return_front5_repro`。隔离对照中，只启用跨块回传时，第 0 层从 0.842517 ms 降到 0.840723 ms。只为索引层开独立专家暂存时，前两层逐 tick 一致，第 2 层从 1.286476 ms 降到 1.264226 ms。

两个开关一起启用后，64 卡 B64 前五层由 4.955543 ms 降到 4.931240 ms（0.49%）。第 2 层的 256 个专家首块全部在本卡 Attention 暂存释放前读完输入。全程保留 491,520 个专家贡献和 4,954,501,120 B 回传有效载荷，事务均已排空。每卡新增 55,836,672 B 暂存，每核 SRAM 峰值仍为 99,999,744 B。硬件泳道和核验结果保存在 `outputs/ep64_index_overlap_stream_return_front5/`。

`outputs/ep64_stream_return_analysis/` 保留两个隔离实验。用服务器内软件中转做跨服务器 Dispatch，隔离用例的跨服务器有效载荷少 17.9%，从最后一波就绪到接收排空少 19.1 µs。SuperScalarModel 的 N32 索引打分探针中，缓存 FP8 键并在设备上转换查询后，输出与参考逐字节一致。N64 的 FP8 路径和直接 FP4 装载仍有未通过项。完整前五层沿用原索引计时和 dispatch 路径。

### 服务器内中转的整层对照

`--moe-server-relay-dispatch` 按请求归属卡、目的服务器和就绪波次对主干专家的激活去重。每个中转包最多携带 20 个不同的 MXFP8 激活行和各专家的路由记录。包使用已有的辅助核 SRAM 通信槽，跨服务器后经服务器内 mesh 分发给专家。每个子包写入目的卡 HBM 后才进入专家输入队列，中转槽等所有子包发完才释放。同服务器内的原生派发和 Draft 沿用原路径。该开关需配合分波 Attention、MXFP8 派发和接收端追加布局。

64 卡、每卡 64 请求、128K 上下文、seed 1017，只测冷启动的主干第 0 层。两次运行仅切换中转开关，各完成 98,304 个专家贡献，矩阵单元的专家计算量和回传有效载荷一致，所有事务排空。

| 指标 | 直接派发 | 服务器内中转 |
|---|---:|---:|
| 第 0 层仿真时延 | 0.840723 ms | 0.899062 ms |
| 跨服务器派发有效载荷 | 454.202 MB | 372.837 MB |
| Attention 结束前可见的专家输入 | 29,613 行 | 49,231 行 |
| 专家回传分段 | 28,803 | 74,374 |
| 宿主运行时间 | 97.31 s | 136.82 s |

跨服务器派发有效载荷减少 17.9%，服务器内 mesh 的二次扇出增加 397.552 MB 有效载荷。当前回传沿用更细的派发行段，产生了更多通信槽预约。整层慢 6.94%，默认保持直接派发。前五层的已验证最佳值仍为 4.931240 ms。

复测时按上一节配置加 `--layers 1`，省略 `--engram-prefetch`，用 `--moe-server-relay-dispatch` 切换中转。两次输出分别在 `outputs/ep64_server_relay_control_layer0/` 和 `outputs/ep64_server_relay_layer0/`，后者的 `verification.json` 固定了控制变量、输出哈希、容量、贡献数和字节守恒检查。

### 就绪专家结果合包

`--moe-coalesce-ready-returns` 在源和目的的通信槽均可用时，合包已就绪且来自同一物理专家、发往同一请求卡的结果。每包最多取现有槽和网络分段上限允许的完整行。等待槽期间尚未完成的输出继续独立排队。每个非连续源地址都产生独立读取，目的 HBM 提交后，共用该包的原始片段才一起可见。各片段原有的合并依赖保留。

沿用上一节的 64 卡 B64 冷启动第 0 层，用该开关隔离对照。直接派发路径回传分段从 28,803 降至 28,559，整层从 0.840723 ms 变为 0.841070 ms。服务器内中转路径从 74,374 段降至 45,379 段，整层从 0.899062 ms 降至 0.863794 ms，宿主耗时从 136.82 s 降至 108.11 s。各组均完成 98,304 个专家贡献并排空，回传载荷均为 990,474,240 B。直接派发原回传仍用于前五层基线。四组摘要和控制变量见 `outputs/ep64_return_coalesced_layer0/verification.json`。

### Attention 输出行直接分发

`--attention-row-multicast` 让每组的行持有核直接把各自的行发给 `wo_a` 输出投影的各列持有核。组内沿用二维 mesh、原有 Calendar 和链路信用约束。多个目的核共享链路时，同一源行块只传一份，不同源行块分别按 flit 计费。源读取和目的写入都预约实际 SRAM 端口，组内所有投影核在现有 Attention bank 中收到完整输入后启动。该路径使用事件模型已有的聚合组播计时。

在单组 32 行的隔离对照中，原两段搬运用时 5.052 µs，直接分发用时 1.969 µs，物理链路字节之和从 6,131,520 B 降至 4,853,760 B。19 行尾块、不同源共享链路的 flit 字节及依赖均有回归验证。

在 64 卡、每卡 64 请求、128K 上下文、seed 1017 的冷启动前五层对照中，只切换输出行的搬运方式。时延从 4.931240 ms 降到 4.850026 ms（1.65%）。全系统 Cube 平均忙时从 23.96% 升至 24.36%，Vec 从 33.18% 升至 33.74%。两次均完成 491,520 个专家贡献，回传载荷均为 4,954,501,120 B，事务全部排空。每核 SRAM 峰值为 99,999,744 B，每卡 HBM 占用为 21,940,988,280 B。

```bash
bash outputs/ssm_mx_gate_up_analysis/run.sh --layers 5 --capture-card0 \
  --moe-adaptive-return-path --index-reuse-private-history --kv-split-compression-gate \
  --index-query-overlap-compression --moe-early-expert-tile --engram-prefetch \
  --moe-early-expert-index --moe-stream-return-tiles --attention-row-multicast \
  --output outputs/ep64_attention_row_multicast_front5_repro
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/render_tiled_front5.py \
  --run outputs/ep64_attention_row_multicast_front5_repro \
  --templates snapshot/ep64-b64/view_templates --hide-pe
```

摘要、全卡阶段图、Card 0 硬件图和原始采集位于 `outputs/ep64_attention_row_multicast_front5/`。其中的 `router_split_k_isolated.json` 另存一组单卡路由投影实验。在权重预驻留的 32 行用例中，六个核完成原投影需 18.60 µs。两个 K 分片使用同一 Die 的十二个核，计入输入搬运和 FP32 归约后需 11.56 µs。前五层仍使用原路由矩阵投影。

### MoE 路由投影沿输入维分片

`--moe-router-split-k` 将主干的 FP32（32 位浮点）路由权重按 5120 维输入拆成两个 2560 维分片。每片的 384 个输出列按 N64 分到六个核，同 Die 共用十二个核。再加 `--moe-router-die-local` 时，每个 Die 的六个核处理本 Die 持有的 1280 维输入。四个分片仍覆盖同一个权重张量，每层共 7,864,320 B。权重分片由逐核容量检查决定常驻或回填。在本轮五层中，两种分片均保留了其他公共权重分片的常驻位置。

每个分片只读取自己负责的 BF16 隐藏状态，FP32 部分和经片上网络移交给输出列持有核。归约后，将完整的 384 个分数送至负责相应行的辅助核，最后执行 top-k。输入、部分和以及辅助核的分数均使用已预留的波次暂存区，各自读写 SRAM。两种布局都沿用原有派发和回传路径，时间仿真继续消费 seed 1017 的合成路由。Draft 路由投影沿用原布局。

```bash
bash outputs/ssm_mx_gate_up_analysis/run.sh --layers 5 --capture-card0 \
  --moe-adaptive-return-path --index-reuse-private-history --kv-split-compression-gate \
  --index-query-overlap-compression --moe-early-expert-tile --engram-prefetch \
  --moe-early-expert-index --moe-stream-return-tiles --attention-row-multicast \
  --moe-router-split-k --moe-router-die-local --output outputs/ep64_router_die_local_front5_repro
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/render_tiled_front5.py \
  --run outputs/ep64_router_die_local_front5_repro \
  --templates snapshot/ep64-b64/view_templates --hide-pe
```

去掉 `--moe-router-die-local` 可复跑同 Die 的 12 核版本，去掉两个路由开关可复跑行组播基线。将 `--layers 5 --capture-card0` 改成 `--layers 1` 并省略 `--engram-prefetch`，可复跑第 0 层对照。

| 路由投影 | 主干第 0 层单测 | 主干第 0–4 层 |
| --- | ---: | ---: |
| 原六核 | 0.833510 ms | 4.850026 ms |
| 同 Die 12 核，两片 | 0.825383 ms | 4.711712 ms |
| 四个 Die 共 24 核，四片 | 0.806796 ms | 4.589578 ms |

三组均采用 64 卡、每卡 64 请求、128K 上下文、seed 1017，从冷状态运行。五层运行均完成 491,520 个专家贡献和 4,954,501,120 B 回传有效载荷，所有事务排空。四片方案比原基线降低 5.37%，逐卡 HBM 占用为 21,940,988,280 B，逐核 SRAM 峰值为 99,987,456 B。全系统 Cube 与 Vec 平均忙时占比分别为 25.75% 和 35.65%，基线分别为 24.36% 和 33.74%。

`outputs/ep64_router_die_local_front5/` 保存逐层核验、权重放置、全卡阶段图和 Card 0 资源图。该结果的测量窗口止于主干第 4 层结束。完整 Decode 步的 950DT 对比仍使用已有全步记录。

### 索引共享前缀与滑窗历史提前搬运

`--index-prefetch-immutable` 在压缩源层入口从辅助核读取共享索引前缀，每卡每层只展开一次。压缩格式先写进索引工作区的独立暂存，展开后的键仍进原来的常驻区域。两片波次工作区和压缩前缀暂存彼此分开。私有键读取沿用本波压缩 KV 提交依赖，打分仍等待查询、权重和两类键准备好。

`--swa-prefetch-history` 用于含压缩候选 KV 的层。滑窗（SWA，Sliding Window Attention）所需的历史行在稀疏索引选出位置之前读入并展开。选中的压缩 KV 和本波新位置各走原有数据生产路径，到达后展开至不同位置。注意力读取的是旧行快照和本波新 KV。环形缓存等历史读取完成才写入，波次完成等覆盖提交。两项预取沿用矩阵和向量成本模型，读写字节和计算量保持在原模型口径内。

在 64 卡冷启动三层试验中，对第 0–2 层全部尝试拆开滑窗读取，第 0–1 层合计增加 6.97 µs，第 2 层从 1.186451 ms 降至 1.149716 ms。之后将滑窗预取限定在有压缩候选的层。固定 seed 1017，小用例覆盖压缩比 2 和 1，核对旧行读取、环形覆盖、私有键可见性和字节守恒。

沿用四 Die 路由的前五层命令，再加 `--index-prefetch-immutable --swa-prefetch-history`，输出目录改为 `outputs/ep64_index_swa_prefetch_front5_repro`。

64 卡、每卡 64 请求、128K 上下文、seed 1017 的正式五层从 4.589578 ms 降到 4.556792 ms（0.71%）。第 0–1 层逐 tick 一致，第 2 层为 1.162772 ms，第 3 层多用 2.47 µs，第 4 层少用 11.58 µs。两次均完成 491,520 个专家贡献，回传载荷一致，事务全部排空。逐核 SRAM 峰值为 99,987,456 B，逐卡 HBM 占用为 21,940,988,280 B。Card 0 的原始事件确认滑窗旧行与选中 KV 合计读字节、滑窗写字节、索引私有键读取和压缩 KV 写入字节均守恒。

`outputs/ep64_index_swa_prefetch_front5/` 保存本次核验和离线泳道。覆盖主干第 0–4 层，不含草稿或预热。目录中的 `compression_split_k_probe.json` 是单卡单波的独立压缩投影实验。四 Die 的输入维拆分把压缩和门控的两条投影从 18.60 µs 降到 8.52 µs，计入输入搬运和 FP32 部分和归约。该实验使用预驻留权重，正式五层仍使用原压缩投影。

### 压缩投影在四个 Die 上就近执行

`--kv-compression-split-k` 作用于压缩比为 2 的源层。压缩和门控投影分别把 5120 维输入拆给四个 Die，归约使用 FP32。每个 Die 的同组 16 核各用八核完成一条投影，只取本 Die 的隐藏状态分片。压缩和门控的部分和送至 G0 的八个列持有核，写入互不重叠的暂存区，归约后在同一批核上池化。压缩 KV 写入完成之后，私有索引才能读取。按两波用例核对了每条投影的矩阵工作量、跨 Die 搬运和写入顺序。

沿用索引与滑窗预取的五层命令，加入 `--kv-compression-split-k` 并将输出目录设为 `outputs/ep64_compression_split_k_front5_repro`。

64 卡 B64、128K 上下文、seed 1017 的冷启动五层从 4.556792 ms 降到 4.533647 ms，缩短 0.51%。第 2 层从 1.162772 ms 降到 1.138667 ms，第 0–1 层逐 tick 一致。两次均完成 491,520 个专家贡献，回传字节一致，事务全部排空。四 Die 方案的逐核 SRAM 峰值为 99,991,552 B，逐卡 HBM 占用仍为 21,940,988,280 B。配置、逐层核验和泳道位于 `outputs/ep64_compression_split_k_front5/`。

`--moe-shared-ready-combine` 单独实验了按波次读取共享专家的结果。每个合并块只依赖自己的共享输出和路由专家回传，且沿用本卡 Attention 释放后的合并暂存。在相同 B64 第 0 层中，完成时刻与 0.806796 ms 的对照逐 tick 相同，HBM 读取请求增加 448 次，总读写字节一致。压缩投影对照未开启此开关。

原五层轨迹中，Card 0 的共享专家输入搬运比最后一个路由专家回传提交早完成 55.6–118.4 µs。该卡每层第一组与最后一组输出的完成时间相差 7.5–22.1 µs。测量范围和原始区间统计保存在 `baseline_card0_combine_windows.json`、`card0_group_completion.json`，均来自本轮对照的旧轨迹。

### 路由专家最后一个分块

同配置下，单跑第 0 层并记录所有卡上各合并组的最后依赖。全局最晚完成的是 Card 39 的第 224–255 行，等待 Card 23 的 G4 回传其最后一个专家分块中的 5 行。源专家在 796.456 µs 产出，数据在 801.013 µs 对请求卡可见，第 0 层在 806.796 µs 完成。四组单层对照分别尝试了接收槽就绪前预读、缩短传输批次、增加组内发送核、独立选择同路由器的收发端口。对整层的最大改善为 4 ns。依赖和对照数据分别保存在 `outputs/ep64_return_critical_combine_layer0_verified/critical_combine_groups.json` 和 `outputs/ep64_return_pipeline_analysis/verification.json`。

`--expert-prefetch-panel-weights` 把驻留权重的读取和反量化提到本波的缓冲获取之后，可与激活读取及准备重叠。矩阵乘仍等待 A、B 两个操作数可见，B 的两个缓冲仍等最后一个消费者释放才复用。该项在 64 卡 B64、128K、seed 1017 的冷启动第 0 层，从 0.806796 ms 降至 0.804516 ms，HBM 字节数与专家贡献数一致。独立五层对照从 4.533647 ms 降至 4.525357 ms，改善 0.18%，详见 `outputs/ep64_expert_weight_prefetch_front5/verification.json`。

`--expert-balanced-columns` 把路由专家 gate、up 的 2304 个输出列均分给原组的 16 个核。每核 144 列，依次执行 N64、N64、N16，原来每核为 128 或 192 列。放置、反量化缓存和矩阵调度共用该分片。尾列有独立的缓存字节偏移，并计入指令启动、解包和搬运。Draft、共享专家和 down 投影沿用原列分片。第 0 层降至 0.787878 ms，改善 2.34%。两次均完成 98,304 个专家贡献，Cube 矩阵工作量与 990,474,240 B 回传有效载荷一致，全部事务排空。

SuperScalarModel 探针实际执行了 BF16 M32/N16/K5120，使用十个 K512 块、19 个有效行和 seed 1059。输出与参考逐字节一致，全部事务排空。这个探针用 Vec 显式做 FP32 跨块求和。另试的 Cube 内部累加在显式 C 操作数检查处失败；两个低精度 K 分块方案使用相同输入和参考校验和，K512 通过，K1024 的 608 个有效输出均有偏差。五层时序仍采用既有 BF16 分块成本，没有采用这两条低精度控制路径。

单独测一个 BF16 M32/K512 分块，N16 和 N64 都通过逐字节校验。SuperScalarModel 的 Cube 缓冲区间分别为 811、2323 拍，比例为 0.349；WSE 事件模型的 Cube 预约分别为 180.375、529.475 拍，比例为 0.341。该对照核实了缩窄 N 时的相对收益。两个区间的定义不同，应分别保留绝对周期。原始记录与对照位于 `outputs/ep64_expert_panel_schedule_checks/native_bf16_tile_delta.json`。

复跑均衡列分片时，在压缩投影四 Die 的五层命令上追加 `--expert-balanced-columns`。只复测单层时使用 `--layers 1` 并去掉 `--engram-prefetch`。单层核验分别位于 `outputs/ep64_expert_weight_prefetch_layer0/` 和 `outputs/ep64_expert_balanced_columns_layer0/`。

五层对照用同一份拓扑、硬件、seed 1017 和 128K 上下文。每卡 64 个请求，每个请求 4 个主干验证位置，冷启动运行主干第 0–4 层。整步的 Draft 与采样在该窗口之外。

| 主干层 | 对照 ms | 均衡分片 ms |
| --- | ---: | ---: |
| 0 | 0.806796 | 0.787878 |
| 1 | 0.861872 | 0.867520 |
| 2 | 1.138667 | 1.139192 |
| 3 | 0.875314 | 0.854997 |
| 4 | 0.850998 | 0.847150 |
| 合计 | 4.533647 | 4.496737 |

两次均完成 491,520 个专家贡献和 4,954,501,120 B 回传有效载荷，所有事务排空。逐核 SRAM 峰值从 99,991,552 B 降至 99,725,312 B，逐卡 HBM 保持 21,940,988,280 B。Cube 和 Vec 的全系统忙时占比分别由 26.06%、36.10% 升至 26.69%、36.43%，统计分母为测量时长乘以 8192 个 Cube 或 8704 个 Vec 核资源。细分 N16 尾块后，系统事件数从 130,792,853 增至 146,472,422。两次采集的宿主运行时间分别为 671 s 和 806 s，机器同期运行其他试验，宿主耗时只作为运行记录。原始事件、核验与离线泳道位于 `outputs/ep64_expert_balanced_columns_front5/`。

均衡分片的第 0 层重新追踪了全部 512 个合并组。最后一个合并组依赖的专家分块在 700.131 µs 产出。接收槽在 710.456 µs 释放，发送槽直到 768.293 µs 才释放。随后数据按原路径搬运，在 782.095 µs 对请求卡可见。允许接收槽就绪前预读后，第 0 层从 787.878 µs 降至 785.162 µs；改用组内两个发送核，第 0 层为 791.032 µs。各组均使用同一硬件配置和通信槽容量，回传字节一致。原始时间戳、槽位和对照见 `outputs/ep64_expert_panel_schedule_checks/return_slot_comparison.json`。

最佳五层的 `source_snapshot.tar.gz` 包含该次运行的 57 个 Python 文件，归档中的每个文件均与 `summary.json` 中的 SHA-256 一致。工作树后续还验证了 up 缓存与索引层早启动的共存。

### mHC 范数分片与全扫描 KV 流水

`--mhc-distributed-norm` 在持有 160 列 BF16 残差的每个主计算核上算本地 FP32 平方和。平方和归约与现有系数投影可以并行。两边完成后再缩放系数并执行 Sinkhorn。归一化前后的搬运经过原有 SRAM 端口和 NoC。Attention 和 FFN 的 24 个 FP32 系数各有独立的按行保留区，供对应的后处理读取。每卡 batch 64 时，各主核额外预留 49,152 B。第 0 层从 787.878 µs 降至 777.264 µs。

`--attention-stream-kv-queries` 用于有全扫描索引的压缩源层。每条查询在本核自己的选中 KV 与共享滑窗历史可用后开始 QK（查询与键的点积），同一核上的下一条查询可同时做反量化。每波新增位置只展开一次，两个查询的选中 KV 放进不同地址区间。两条查询仍分别执行原有 QK、Softmax 和 AV（概率与值的矩阵乘）。第 2 层在 mHC 分片对照上从 1,123.926 µs 降至 1,116.618 µs，累计前三层为 2.755480 ms。第 0–1 层在加入 KV 开关前后逐 tick 一致。

原生 SuperScalarModel 对照使用 M32 × 160 的 BF16 残差分片、19 个有效行和 seed 1017。分 K128、K32 后在 TileReg（局部矩阵寄存器）中转发转换和平方结果，最后执行两段平方和的相加。输出与独立参考逐字节一致，26 个块退休，事务排空，端到端 1,954 核周期。该单核探针验证了局部分片的数值和执行路径。64 卡运行使用事件模型的向量服务成本。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tests/native_mhc_norm_shard.py \
  --ssm ../.wse-toolchains/wse8-decode/ssm \
  --output outputs/ep64_index_wave_analysis/native_mhc_norm_repro_new --trace
```

`--tree-plan-cache-entries 1024` 将静态路由、各边字节数及无竞争服务量保存在宿主机的有界缓存。每次传输仍按自己的依赖、Calendar 和链路占用预约。单卡固定 256 个位置的交替对照中，开关各跑三次，层 2/4 的宿主耗时中位数分别从 0.320/0.242 s 降到 0.227/0.184 s。模型时刻、事件计数、HBM 与逐资源统计均一致。64 卡第 0 层的模型时刻和事件数也相同，宿主记录来自有其他任务运行的窗口。

只开 mHC 范数分片的五层由 4.496737 ms 降至 4.424124 ms，缩短 1.61%。Cube 和 Vec 的整机忙时占比分别从 26.69%、36.43% 变为 27.13%、37.03%。两次均完成 491,520 个专家贡献，回传有效载荷相同，按原容量限制排空。分片后的逐核 SRAM 峰值为 99,774,464 B。

叠加按查询 KV 流水与宿主路由树缓存后，五层为 4.412297 ms。相较原五层缩短 1.88%，相较只开 mHC 缩短 11.83 µs。第 2 层为 1.116618 ms，仍是五层中最慢的一层。64 卡 B64（全局 4,096 请求）、128K、seed 1017 保持一致。三组的路由专家矩阵工作量与 4,954,501,120 B 回传有效载荷一致，逐卡 HBM 占用为 21,940,988,280 B。最新 Cube 和 Vec 的整机忙时占比为 27.20% 和 37.13%。这次测量止于主干第 4 层。完整步的 950DT 对比仍沿用此前单独运行的记录。

用 `bash outputs/ep64_index_wave_analysis/reproduce_front5.sh` 复跑组合方案。输出目录 `outputs/ep64_mhc_stream_kv_front5/` 保存两份对照核验、可展开的离线泳道、原始事件和 58 个哈希匹配的 Python 源文件。单卡与原生核探针位于 `outputs/ep64_index_wave_analysis/`。

开启 `--expert-up-panel-cache` 与索引层早启动时，先保留索引层专家分块所需的地址，再从各核剩余容量给 up 缓存分配空间。使用均衡列分片的第 0 层从 0.787878 ms 降至 0.783653 ms，额外改善 0.54%。逐核 SRAM 峰值是 99,725,312 B，专家贡献和回传载荷与对照相同。该组合只测了第 0 层，记录位于 `outputs/ep64_expert_balanced_up_cache_layer0/`。

### mHC 系数与 Attention、MoE 并行

官方模型第 0 层 Attention 的输入使用首路 one-hot 系数。后续 Attention 读取上一层 FFN 生成的输入混合系数，FFN 读取本层 Attention 生成的系数。每个子层的残差后处理仍等待自身生成的后处理系数和子层输出。

`--mhc-carried-mix` 按这个依赖安排波次，允许当前子层的系数投影和输入混合走两条并行支路。投影、范数归约及归一化使用各自的 SRAM 暂存区。投影暂存等 FP32 部分和读取完成后释放，范数和归一化暂存随对应波次释放。每个 32 行波次的系数按层和迭代版本检查。完整步路径还在输出归一化前安排最后一次输入混合。

对照为 64 卡、每卡 64 请求（全局 4,096）、每请求 4 个验证位置、128K 上下文、seed 1017。从冷状态运行主干第 0–4 层。两组使用相同的合成专家路由和事件成本。测量窗口排除草稿、预热和最终输出头。

| 主干层 | 对照 ms | 系数并行 ms |
| --- | ---: | ---: |
| 0 | 0.777264 | 0.748114 |
| 1 | 0.861598 | 0.837484 |
| 2 | 1.116618 | 1.096298 |
| 3 | 0.835517 | 0.824882 |
| 4 | 0.821300 | 0.801220 |
| 合计 | 4.412297 | 4.307997 |

累计缩短 2.36%。各完成 491,520 个专家贡献，跨卡回传有效载荷均为 4,954,501,120 B，所有服务排空。整机 HBM 读写量相同，逐卡占用 21,940,988,280 B。逐核 SRAM 峰值从 99,774,464 B 升至 99,880,960 B。Cube 和 Vec 整机忙时占比分别由 27.20%、37.13% 升至 27.86%、38.03%。

从工作树根目录执行 `bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh outputs/ep64_mhc_carried_front5_repro` 可复跑。核验、源文件快照、全卡阶段图和 Card 0 硬件泳道位于 `outputs/ep64_mhc_carried_front5/`。

### Engram 投影输入分段搬运

`--engram-segment-wkv-input` 把每组的一次 256 行读取拆成八个 32 行请求。各请求写入同一输入缓冲的独立地址段，共享原有整卡 HBM 和各目标核 SRAM 端口。投影等本组所有地址段可读后才启动。每段都计入原有首包时延。

在上述 64 卡五层对照上，Card 0 的 Engram 输入仍搬运 402,653,184 B。HBM 服务时间由 41.87 µs 增至 53.07 µs，最长排队由 396.92 µs 降至 56.09 µs，最后一段提前 63.26 µs 到齐。以各卡第 0 层 MoE 完成为基准，Engram 投影完成的中位等待由 106.37 µs 降至 36.56 µs。

第 0 层完成时刻逐 tick 一致，第 1 层从 0.837484 ms 降到 0.782051 ms。第 2–4 层分别多用 5.21、5.63、8.19 µs，五层合计从 4.307997 ms 降到 4.271593 ms，缩短 0.85%。两次的 Engram 矩阵工作量、整机 HBM 读写量、专家贡献数、回传载荷及容量峰值相同，全部服务排空。143 项测试通过。运行摘要和交互泳道位于 `outputs/ep64_engram_segment_front5/`。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_engram_segment_front5_repro --engram-segment-wkv-input
```

按 mHC 对照的 Card 0 原始事件统计，每层有 1,270–1,310 笔 MoE 分发读取、分发落盘和回传提交。三类请求共占约 286–294 µs 的 HBM 端口预约，其中约 89% 来自当前事件模型对每笔事务计入的 200 ns 首包等待。这是端口预约统计，层时延应从仿真依赖和完成点计算。离线回放在沿用各事件就绪时刻、并要求每笔回传不迟于原完成时刻的前提下，将不同接收核上的结果合批，每层可少占用 53–57 µs 的 HBM 端口。回放记录位于 `outputs/ep64_engram_segment_analysis/return_batch_headroom.json`。

### MoE 小笔 HBM 请求合批

`--moe-return-pair-hbm` 将同一请求卡、不同 SRAM 接收核的两个已接收片段提交到同一笔 HBM 写。两个原始输出范围各自保留地址，片段可见性和接收槽释放都以联合写入完成为准。提交策略最多按一个 HBM 首包时延放宽早到片段的预估完成时间；超出该窗口就先提交。网络分包沿用原协议。

`--moe-dispatch-pair-hbm` 在发起分发前，从同一请求卡的其他发送端点选取一个可同读的完整桶。两个桶分别等路由、输入和收发槽就绪，共用一笔 HBM 读取；后续网络传输和专家接收地址由各桶独立提交。分发合读用于主干，草稿分发沿用原流程。两项都使用原有硬件参数和通信槽容量。

64 卡、每卡 64 请求、128K 上下文、seed 1017 冷启动的五层对照中，只开回传合批时，整机合出 1,012 笔双片段提交，五层由 4.271593 ms 变为 4.283036 ms。Card 0 每层仅有 1–9 笔成功组合。上一版离线回放能同时检查全部已知片段；在线调度还要遵守接收槽占用和提交窗口，回放节省的端口占用不可直接换算成整层时延。回传范围、字节和可见性核验位于 `outputs/ep64_return_pair_hbm_front5/return_trace_verification.json`。

同时开启分发合读和回传合批后，五层用时 4.153132 ms，较对照缩短 2.77%。整机在分发阶段合成 57,726 笔双桶 HBM 请求，HBM 读请求从 202,282 笔降到 144,556 笔。Card 0 每层的分发读取预约从 90.5–94.1 µs 降到 48.1–53.6 µs。五层各完成 491,520 个专家贡献，跨卡回传有效载荷均为 4,954,501,120 B，整机 HBM 读写字节相同，所有事务排空。逐核 SRAM 峰值为 99,880,960 B，逐卡 HBM 占用为 21,940,988,280 B。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_dispatch_return_pair_hbm_front5_repro --engram-segment-wkv-input \
  --moe-dispatch-pair-hbm --moe-return-pair-hbm
```

交互泳道、58 个文件的源快照和地址及字节核验位于 `outputs/ep64_dispatch_return_pair_hbm_front5/`。146 项回归通过。此次测量覆盖主干前五层。完整 decode 的 950DT 比较沿用原整步记录。

只开启分发合读的消融结果为 4.153422 ms，较对照缩短 2.77%，与双开关相差 0.290 µs。57,658 笔双桶合读使整机 HBM 读请求降到 144,624 笔。Cube 忙时由 28.10% 升到 28.90%，Vec 由 38.35% 升到 39.47%。后续基线选用分发合读，回传保留原提交方式。四组模型时间和核资源占用可在 `outputs/ep64_return_pair_hbm_analysis/phase_comparison.json` 中对照。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_dispatch_pair_hbm_front5_repro --engram-segment-wkv-input --moe-dispatch-pair-hbm
```

### 分发落盘合批与索引前缀提前打分

`--moe-dispatch-pair-store-hbm` 在分发合读时优先选择同一目的卡、不同接收核的两个桶。两路网络传输分别预约，专家接收地址分别分配。如果联合写回能在原提交窗口附近完成，就共享一次 HBM 预约。两个桶在写入完成后才对专家可见，接收槽同时释放。对照中整机合出 3,054 笔双桶写入，五层从 4.153422 ms 降到 4.141351 ms，缩短 0.29%。Card 0 每层分发写入的端口预约从约 90–94 µs 降到 86–91 µs。

`--index-early-prefix-score` 在查询及逐头权重已就绪后先给共享前缀的完整 N64 块打分。跨越共享前缀和私有键的末块等待当前键写入，在同一行主序分数缓冲的尾列落位。最终 Top-K 在两段都完成后读取。第 2 层每个工作核按 448+64 个键位置分段，第 20 层为 960+64。B64 单卡的固定调度对照中，第 2 层 Attention 从 621.425 µs 降至 585.340 µs，第 20 层从 869.543 µs 降至 849.996 µs。两组都保持打分工作量和 HBM 读字节。第 20 层数据来自单卡探针。

64 卡、每卡 64 请求、128K 上下文、seed 1017 的冷启动五层对照中，提前打分使第 2 层从 1.076981 ms 降到 1.036789 ms。第 0–1 层逐 tick 一致。五层从 4.153422 ms 降到 4.114032 ms，缩短 0.95%。Cube 和 Vec 整机忙时分别为 29.18%、39.85%。两项实验各完成 491,520 个专家贡献和 4,954,501,120 B 跨卡回传有效载荷。HBM 读写总字节及容量峰值与对照一致，全部事务排空。148 项回归通过。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_index_early_prefix_front5_repro --engram-segment-wkv-input \
  --moe-dispatch-pair-hbm --index-early-prefix-score
```

`outputs/ep64_index_early_prefix_front5/` 保存五层核验、源快照和可展开泳道。独立落盘合批对照位于 `outputs/ep64_dispatch_store_pair_front5/`。两项各自与同一基线比较。

基线最忙的跨服务器单向端口在五层承载 132,033,984 B 线上字节。按原始线速 56 GB/s 计算，单端口最低发送时间为 2.358 ms。保持该端口流量时，达到五层 3 ms 要求它在全窗口内至少有 78.6% 的时间用于传输。该下界来自已有路由字节，不含仲裁等待和链路传播，详见 `outputs/ep64_dispatch_store_analysis/link_service_floors.json`。

### 跨服务器分发端口选择

`--moe-adaptive-dispatch-path` 查询已有八条同编号收发端口路径的可用时刻，选最早可以启动的一条。同一时刻可用时保留原路径。这个策略使用事件模型已知的链路预约，占用、传播和 credit 仍按原网络实现计算。同服务器 mesh 和专家回传沿用各自的策略。

以已开启分发合读和索引前缀提前打分的 4.114032 ms 为对照。64 卡、每卡 64 请求、128K 上下文、seed 1017 冷启动的五层降到 4.087227 ms，净省 26.805 µs。118,827 个跨服务器分发事务中有 79,016 个换端口。Card 0 关联跨服务器分发的事务数和线上字节逐层一致。两组各完成 491,520 个专家贡献，跨卡回传有效载荷为 4,954,501,120 B，全部事务排空。

基线和候选最忙的单向共享端口分别发送 131,529,344 B 和 133,369,920 B。总延迟有下降，热点端口的字节略有上升。核验及泳道在 `outputs/ep64_adaptive_dispatch_front5/`。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_adaptive_dispatch_front5_repro --engram-segment-wkv-input \
  --moe-dispatch-pair-hbm --index-early-prefix-score --moe-adaptive-dispatch-path
```

Card 0 详细采集在生成事件记录之前筛选轨道。用同一 64 卡、每卡 8 请求的冷启动第 0 层交替跑两次旧采集和两次新采集，仿真时刻、资源统计及解压后 trace 的 SHA-256 一致。宿主耗时中位数为 32.31 s 和 29.11 s。详细记录在 `outputs/ep64_adaptive_dispatch_analysis/capture_filter_b8_no_engram/verification.json`，测量窗口省略下一层的预取。

### 路由专家独立暂存

`--moe-separate-expert-staging` 在路由专家的每个核上为两个 M32 输入块、已展开权重和输出回传保留 7,573,504 B SRAM。新地址与 Attention 暂存分开。各层复用地址前等待上一层的 SRAM、HBM 回传读取结束。逐核容量峰值为 99,958,784 B。

独立测试沿用 4.114032 ms 的五层对照，关闭跨服分发端口选择。64 卡、每卡 64 请求、128K、seed 1017 冷启动的五层用时 4.130855 ms，增加 16.823 µs。共有 306 个专家输入块在本卡 Attention 释放前到齐，最早的专家输出仍落在释放时刻之后。两次的路由专家矩阵工作量、HBM 读写字节及回传载荷相同，491,520 个贡献均已提交。原始事件、容量与跨层地址核验位于 `outputs/ep64_separate_expert_staging_front5/`。后续性能对照继续使用 4.087227 ms 的跨服端口选择方案。

### 优先使用请求所在服务器的专家副本

`--moe-replica-owner-server` 保持 384 个逻辑专家、64 个冗余副本的位置和专家权重格式。若专家 0–63 的某份权重与请求同服务器，则执行这份；否则仍按请求卡号、输入行号及层号的奇偶性分流。每行选中的六个逻辑专家保持一致。该策略也可用于草稿层，其副本落在既有 G2 槽。

64 卡、每卡 64 请求、128K、seed 1017 冷启动的主干前五层从 4.087227 ms 降至 4.024365 ms，改善 1.54%。五层的跨服专家输入从 430,005 行降到 419,710 行，分发线上字节从 2,802,788,032 B 降到 2,735,631,552 B。每层的 448 个路由专家槽均有任务，五层合计提交 491,520 个贡献，全部服务排空。原有 SRAM 和 HBM 放置保持逐项一致。Cube 和 Vec 的整机忙时占比分别从 29.37%、40.08% 升至 29.83%、40.70%，分母为测量时长乘以对应资源数。

最忙的单向共享端口按 56 GB/s 算出的纯发送时间下界从 2.382 ms 降到 2.325 ms。把分发和回传总字节均摊到全部 64 个上联发送端口，下界仍为 2.239 ms，详见 `outputs/ep64_replica_owner_server_front5/server_link_service_floor.json`。按相同合成路由回放，如果每个输入在每个目的服务器只发送一次，跨服分发可从 419,710 行进一步降到 346,435 行。该回放只核对重复载荷，实际分发还需计入端口、组播及接收槽，相关口径位于 `outputs/ep64_adaptive_dispatch_analysis/dispatch_dedup_headroom.json`。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_replica_owner_server_front5_repro --engram-segment-wkv-input \
  --moe-dispatch-pair-hbm --index-early-prefix-score --moe-adaptive-dispatch-path \
  --moe-replica-owner-server
```

核验、逐层事件和离线泳道位于 `outputs/ep64_replica_owner_server_front5/`。数值来自合成路由的事件级时序模型，测量窗口为主干第 0–4 层。

### HBM 首包命令流水敏感性

`--hbm-pipeline-first-access` 将 HBM 首包等待与数据传输分开预约。目的或来源 SRAM 端点各有一个命令槽，从命令发出持有到传输结束，最多 136 个事务可同时占用端点槽。200 ns 首包等待和数据服务都计入每笔事务，读写仍共享每卡 10 TB/s 的聚合数据端口。一个命令关联多个 SRAM 时，同时占用对应端点槽。数据阶段继续预约所有相关 SRAM 端口，完成后才释放消费者，命令槽本身只记录描述符。

这是对 HBM 控制器排程的敏感性假设。现有原生 WSE 探针也将 200 ns 与带宽预约分开，但它在带宽服务后加响应时延，且使用不同的端口适配。本项的命令槽深度和时间位置需要进一步用匹配直连配置的探针校准。常规对照继续使用原预约方式。

以同一个 4.087227 ms 五层对照为基线，单独打开首包命令流水得到 3.975902 ms，缩短 111.325 µs（2.72%）。两组均提交 491,520 个贡献，回传字节、HBM 读写总字节和存储容量一致。逐核 SRAM 峰值 99,880,960 B，逐卡 HBM 占用 21,940,988,280 B。Cube 和 Vec 整机忙时占比为 30.19% 和 41.30%。

Card 0 原始事件核对了数据端口与单端点命令槽的互斥。五层中同时在途的独立 HBM 命令峰值为 9 笔。Card 0 的 HBM 端口预约时间从 1,830.04 µs 降至 471.61 µs，两次均传输 3,363,809,056 B。整段时延随之缩短 111.325 µs。泳道在核下面单独显示 HBM 命令槽，HBM 聚合端口继续显示数据服务。152 项固定部署及调度回归均通过。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_hbm_pipeline_first_access_front5_repro --engram-segment-wkv-input \
  --moe-dispatch-pair-hbm --index-early-prefix-score --moe-adaptive-dispatch-path \
  --hbm-pipeline-first-access
```

运行摘要、两类端口的原始事件核验与泳道位于 `outputs/ep64_hbm_pipeline_first_access_front5/`。

### 主干跨层残差流水

`--decode-layer-wave-handoff` 按请求归属卡记录每个 32 行合并块的残差完成点。下一层优先处理已完成的行块，块号仍决定物理地址、Attention 双缓冲和后续路由掩码。读残差前等待同一块的上一层写回，也等待上一层占用的专家暂存。HBM、SRAM 的专家回传读取完成后才可复用对应输出区域。

每个主计算核保留一份按行分片的四路 BF16 残差，B64 时为 81,920 B。合并输入与共享专家结果在现有 workspace 的末尾分别分区，合计 143,360 B/core。Engram 层保留整批投影和门控。索引工作区与合并区有地址冲突的层继续走整批交接。实验不使用 HBM 首包流水敏感性开关。

64 卡、每卡 64 请求、128K、seed 1017 的五层实测为 4.107636 ms，比 4.024365 ms 对照慢 83.271 µs。第 2–4 层分别有 128 块可提前启动，提前量中位数分别为 14.27、8.17 和 8.93 µs。这些时间量的是单卡释放点。五层 Cube 忙时占比由 29.83% 降至 29.23%。每核 SRAM 峰值 99,962,880 B，HBM 流量、491,520 个专家贡献及回传载荷与对照相同。对照仍沿用整卡交接。原始事件及交互泳道位于 `outputs/ep64_decode_wave_handoff_front5/`。

逐卡以它自己上一层 MoE 完成为零点，第 2–4 层的 Attention 完成中位数分别推迟 41.87、38.40 和 38.34 µs。明细位于 `outputs/ep64_decode_wave_analysis/handoff_phase_attribution.json`。

`--decode-layer-wave-ready-bank` 让已完成的块选择较早能开始的双缓冲，两个缓冲同一时刻可用时优先选原行号对应的缓冲。KV、路由、残差地址都继续用原行号。前一使用者释放后才复用同一缓冲。

同配置五层时延为 4.007699 ms。相对固定缓冲绑定节省 99.937 µs，相对整卡交接基线节省 16.666 µs。第 2–4 层改用另一缓冲的块数分别为 210、210、226。每层仍有 128 个块提早于本卡上一层整体完成获取缓冲。Card 0 原始事件逐层核对了对应残差写回和下一层 SRAM 读的依赖。五层 Cube、Vec 整机忙时占比分别为 29.96%、40.88%。156 项固定部署相关回归通过。核验、源快照及交互泳道位于 `outputs/ep64_decode_ready_bank_front5/`。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_decode_ready_bank_front5_repro --engram-segment-wkv-input \
  --moe-dispatch-pair-hbm --index-early-prefix-score --moe-adaptive-dispatch-path \
  --moe-replica-owner-server --decode-layer-wave-handoff --decode-layer-wave-ready-bank
```

### 索引共享键块的核内复用

`--index-keep-prefix-tile` 对历史前缀的完整 N64 键块启用核内复用。最多八个查询共用一块键，每个查询仍读自己的 M32×K128 输入。跨越共享前缀和私有键的尾块继续按查询读取。五层模型只调整 SRAM 读流量，矩阵时序仍用原 BF16 服务成本。B64 第 2 层的每个 32 查询波次，每核 448 个共享键位置由 3,670,016 B 账面读流量降到 2,293,760 B，后者包含 458,752 B 键和 1,835,008 B 查询。

原生 SuperScalarModel 探针用八个不同的查询矩阵、一个共享键块、变化的 E8M0 指数和非零输入。在种子 1017 和 2027 上，BF16 保留键块从 18,458 拍降到 14,835 拍，所有 FP32 得分与独立参考逐字节一致。原构建用种子 1059 重测 BF16，也得到同样的周期数。E8M0 为每 32 个数提供一份二次幂缩放因子。

带块缩放的 MX 矩阵指令，在复用键块且初始数据已无损展开为 FP8 时耗时 9,864 拍。从打包 FP4 开始并在同一个程序中执行键和查询转换时，耗时 14,578 拍。该 MX 探针使用隔离的 SSM 构建来修正 K128 的 B 操作数缩放寻址。原生 FP4 的打包 B 输入仍在搬运单元的布局校验处失败。原生探针只覆盖点积及其输入和写回，五层模型仍使用 BF16。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tests/native_index_mx_reuse.py --queries 8 --seed 1059 --modes bf16 \
  --ssm ../.wse-toolchains/wse8-decode/ssm \
  --binary ../.wse-toolchains/wse8-decode/ssm/bin/wse_ssm_probe_event_vec_v3 \
  --output outputs/index_reuse_native_bf16_repro
```

隔离构建命令、补丁、输出哈希和原生泳道在 `outputs/ep64_index_mx_analysis/`。五层复跑在上述五层命令中追加 `--index-keep-prefix-tile`。

64 卡、每卡 64 个请求、128K 上下文、seed 1017，冷启动运行主干第 0–4 层。五层从 4.007699 ms 降到 4.004800 ms，其中第 2 层从 1.007710 ms 降到 1.003266 ms。Card 0 第 2 层索引打分的 SRAM 读取从 4,294,967,296 B 降到 2,885,681,152 B。整机 HBM 读写字节及跨卡回传有效载荷一致，共提交 491,520 个专家贡献。第 0–1 层的完成时刻逐 tick 一致。验证和无 PE 轨的交互泳道位于 `outputs/ep64_index_keep_prefix_front5/`。

### MoE 回传源缓冲释放

`--moe-return-source-retirement` 让发送槽在每个回传分片均完成首跳服务后复用。在首跳启用传播重叠时，以尾部完成发出为准。否则沿用首跳保守传播占用。接收 SRAM 写入仍等整个路由的尾部到达。接收槽在高带宽内存（HBM）提交以后释放。

独立两层对照沿用同一 B64 布局、输入和路由，将上述五层命令中的测量范围改为 `--layers 2`，只追加 `--moe-return-source-retirement`。累计用时从 1.443709 ms 降到 1.440910 ms，196,608 个专家贡献均已提交，事务排空。单槽四分片的回归同时核对了首跳释放时间、接收可见性以及采集模式与普通模式的等价性。两层明细见 `outputs/ep64_source_retirement_front2/`。

### 四路分发合读和选择性服务器内转发

`--moe-dispatch-four-way-hbm` 在已有双桶合读的基础上，允许同一请求卡的四个发送端点共用一次 HBM 读。每多加一个桶，都重新检查全部桶的路由、输入及收发槽就绪时间。整批读完相对单桶的额外等待仍受原来的首包延迟限制。各桶的链路预约、接收地址和落盘依赖独立。

`--moe-server-relay-dispatch --moe-relay-duplicate-rows` 只中转同一激活行发往同一远端服务器多个专家的情况。单次使用的行直接发往专家卡，继续走原双桶合读。已有的中转 SRAM 槽按整包预约。选包内贡献最多的一张目的卡作为中转卡，减少服务器内二次搬运。直发分片与中转窗口使用不同的回传标识，防止彼此覆盖。

五层路由回放中，选择性转发与全量中转都把跨服务器派发有效载荷从 2,219.426 MB 降到 1,832.534 MB。选择性转发的服务器内二次搬运有效载荷为 560.988 MB，原全量中转为 1,941.912 MB。回放只统计有效载荷。实际运行还会预约 SRAM、HBM 和网络，按报文计算线上字节。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_dispatch_four_way_hbm_front5_repro --engram-segment-wkv-input \
  --moe-dispatch-pair-hbm --moe-dispatch-four-way-hbm \
  --index-early-prefix-score --index-keep-prefix-tile --moe-adaptive-dispatch-path \
  --moe-replica-owner-server --decode-layer-wave-handoff --decode-layer-wave-ready-bank
```

选择性中转的独立两层对照在同一命令里加 `--layers 2`，用 `--moe-server-relay-dispatch --moe-relay-duplicate-rows` 代替四路开关，并使用新的输出目录。

实跑沿用 64 卡、每卡 64 个请求、128K、seed 1017，从冷状态执行主干。四路合读的前五层从 4.004800 ms 降到 3.968664 ms，节省 36.14 µs。整机 HBM 读请求从 139,549 降到 119,126，读写总字节一致。共完成 17,520 笔四桶合读、8,075 笔三桶合读，全部 491,520 个专家贡献已提交。Cube 和 Vec 忙时占比从 29.98%、40.91% 升到 30.25%、41.28%。仿真记录与可展开泳道位于 `outputs/ep64_dispatch_four_way_hbm_front5/`。

选择性中转的两层对照把跨服派发有效载荷从 887.760 MB 降到 733.352 MB，同时增加 223.677 MB 的服务器内二次转发。两层时延由 1.443709 ms 增至 1.657588 ms。Card 0 的两层派发落盘从 816 笔增至 1,504 笔，专家回传落盘从 862 笔增至 1,593 笔。减少的跨服字节抵不过更多小段的服务开销。中转运行提交了 196,608 个专家贡献，并排空全部事务。仿真记录、代码快照和核验在 `outputs/ep64_dispatch_duplicate_relay_front2_r2/`。后续五层对照沿用直接派发与四路合读。

### 优先回传下一层可接续的验证位置

`--moe-return-early-wave-priority` 只在下一层能按块接续时启用。以回传数据及两个有限通信槽的最早可用时间划分 4 µs 窗口。同一窗口内优先预约覆盖前两个 32 行验证块的报文。源数据、链路预约和目的 HBM 提交仍沿用原依赖。

64 卡 B64、128K、seed 1017 的冷启动五层从 3.968664 ms 降到 3.893831 ms，节省 74.83 µs。第 3 层每卡第一个块领先整卡完成的时间中位数从 14.96 µs 增到 64.07 µs，第二个块从 10.56 µs 增到 56.27 µs。整机 HBM 读写字节和跨卡回传载荷一致，491,520 个专家贡献全部提交。Cube 和 Vec 整机忙时占比分别为 30.83% 和 42.09%。在四路合读命令中追加该开关即可复跑。核验与交互泳道位于 `outputs/ep64_early_wave_return_priority_front5/`。

### 复用同一索引版本的解包后 KV

检查点的非索引源层沿用上游索引源发布的选中位置。压缩 KV 在该区间也沿用同一源层。`--attention-selected-kv-cache` 让索引源层在 G0–G6 的查询持有核保存这些位置的 BF16 键值。缓存键包括请求所在卡、验证块、计算组及由 decode 轮次、KV 源和索引源组成的版本。覆盖同一地址前等待上一次 Attention × Value（AV，即概率乘值矩阵）读完。G7 和放不下的验证块沿原路径读取 HBM。

每份选中数据前留四行，供各层填自己的新滑窗行。前 128 个滑窗位置沿用本层缓冲，后续 4 个滑窗位置和 512 个选中位置连续存放。保留原顺序，不增加 QK 和 AV 的乘加量。每核预留量由实际 SRAM 余量决定，所有搬运在 SRAM 端点计入。仿真使用 WSE SRAM 端口时间。原生 SuperScalarModel 对照另测量了 Tile 读取、写回及退役成本。

原生两组种子中，完整拼接一块 128×512 BF16 数据与只更新前四行都逐字节匹配。端到端单核探针分别用 14,191 拍和 597 拍。只更新前四行时，给外部访存加入 10 ns 响应延迟会增加到 2,116 拍。对接原生 AV 时，K128×N64 值块与 8 个头的已知概率相乘，核输出也与独立参考逐字节一致。探针的命令、退役计数及内存校验见 `outputs/ep64_selected_kv_analysis/`。

独立 B64 五层对照从 3.968664 ms 降到 3.944676 ms。第 3–4 层合计减少 29,595,009,024 B HBM 读，HBM 写字节和 491,520 个专家贡献一致。G0–G6 每核为七个验证块预留 7,397,376 B，整卡最高的单核占用仍是 99,962,880 B。完整边界块拼接对照耗时 3.949170 ms。四行方案将相应搬运字节降到原来的 1/32。

单卡第 2–4 层 Attention 和本地路由前端的隔离对照从 1.389922 ms 降到 1.314626 ms。把四行搬运补到原生探针的 597 拍或 2,116 拍，隔离场景的完成时刻一致。该敏感性测量排除了专家执行和跨卡回传。五层复跑在四路合读命令中追加 `--attention-selected-kv-cache`。结果、源快照与交互泳道位于 `outputs/ep64_selected_kv_prefix_front5/`。

### Attention 行组播按源预约

`--attention-shifted-row-multicast` 将已就绪的每个 SRAM 行源作为独立组播流，按这份数据的逐跳传播在已有链路上预约。共有边仍对同一源的行只传一份，多个源仍竞争同一条物理链路。每条分支保留原有 credit 带宽约束和 Calendar 时间窗口，下一阶段等待所有尾部数据到达。实验仅替换 Attention 行组播的预约方式。

采用同一 B64 对照的前两层，时延由 1.442705 ms 变为 1.442941 ms。Card 0 每层的 352 条定向链路逐条保持线上字节相同。组播链路的累计预约约少 31.7%，这是各链路占用时间之和。调度改变只使第 0 层提前 2.63 µs，前两层累计时间基本持平。继续使用原组播方式。证据位于 `outputs/ep64_shifted_row_multicast_front2/verification.json`。

### 专家回传分两路发送

`--moe-return-two-sram-senders` 将已完整驻留在 SRAM 的专家返回块按持有 N64 输出列的 16 个核拆成两组。每组的 8 个核汇聚到本组已有的发送端点，经原有网络送到请求卡的两个辅助核。两路各持有自己的有限通信槽。请求卡等两路到达后发起一次 HBM 写，写回范围按原 N64 列布局互补。两个接收槽都在写回结束后释放。溢出到 HBM 的块沿用原单路流程。

64 卡 B64、128K、seed 1017 冷启动前五层用时 4.048002 ms，较 4.024365 ms 对照慢 23.637 µs。两路处理了全部 482,488 行跨卡贡献，Card 0 的组内回传汇聚线上字节从 379,064,704 B 降到 331,749,248 B（少 12.5%）。整机回传槽就绪时间复查入队从 173 万次升至 411 万次。两组提交的专家贡献、跨卡有效载荷及 HBM 读写总字节相同。逐包核验确认 Card 0 的 2,177 笔两路写回均等待两笔 SRAM 接收。常规对照继续使用单路。核验和交互泳道位于 `outputs/ep64_two_sram_senders_front5/`。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_two_sram_senders_front5_repro --engram-segment-wkv-input \
  --moe-dispatch-pair-hbm --index-early-prefix-score --moe-adaptive-dispatch-path \
  --moe-replica-owner-server --moe-return-two-sram-senders
```

### 跨层回传优先与 KV 复用联测

64 卡、每卡 64 请求、128K 上下文、seed 1017，从冷状态执行主干第 0–4 层，无草稿和预热。四组运行沿用同一硬件配置、专家映射和合成路由。仅改变回传优先级和选中 KV（键值缓存）的跨层复用。

| 配置 | 五层模型时间（ms） | 整机 HBM 读（GB，十进制） |
| --- | ---: | ---: |
| 四路分发合读对照 | 3.968664 | 187.632 |
| 回传优先 | 3.893831 | 187.632 |
| 选中 KV 复用 | 3.944676 | 158.037 |
| 同时开启 | 3.849586 | 158.037 |

联测节省 119.078 µs，超过两项独立节省量之和 20.257 µs。第 0–4 层按整机累计完成时刻作差，分别为 0.698946、0.715278、0.995971、0.720977、0.718414 ms。全系统提交 491,520 个专家贡献并排空事务。HBM 写仍为 27,806,695,424 B，跨卡回传有效载荷仍为 4,940,677,120 B。每核 SRAM 峰值 99,962,880 B，每卡 HBM 分配 21,940,988,280 B。Cube 忙时占比为 31.19%，Vec 为 38.77%。Vec 忙时占比下降伴随重复的 KV 解包工作减少。

Card 0 原始轨迹覆盖上述五层。共享专家的合并输入从 HBM 读回 SRAM，比该层第一块路由汇聚的数据就绪至少早 25.49 µs。Attention 的 `wo_b` 部分和每个 32 行块写一次 HBM、读一次 HBM，共 1.449 µs。第 2 层有 272.50 µs 的模拟时间里至少一个 Cube 在进行索引打分。整机最忙的跨服单向共享端口按实际线上字节和 56 GB/s 计算，纯发送下界为 2.315 ms。

复跑命令如下。运行摘要、双因素对照、缓存和回传核验、59 个仿真源文件快照及无 PE 子轨的交互泳道均在输出目录。详细泳道收录 2,333,780 条 Card 0 及相关链路事件。五层用时距 3 ms 还差 849.586 µs，完整 decode 与 950DT 的吞吐差距需另外实测。

```bash
bash outputs/ep64_engram_segment_analysis/reproduce_front5.sh \
  outputs/ep64_wave_priority_kv_prefix_front5_repro --engram-segment-wkv-input \
  --moe-dispatch-pair-hbm --moe-dispatch-four-way-hbm --index-early-prefix-score \
  --index-keep-prefix-tile --moe-adaptive-dispatch-path --moe-replica-owner-server \
  --decode-layer-wave-handoff --decode-layer-wave-ready-bank \
  --attention-selected-kv-cache --moe-return-early-wave-priority
```

### 原生索引打分的键块复用窗口

单核探针模拟一个验证块的 32 个不同查询。每个查询有 32 个头，乘同一个 N64×K128 键块。直接保留同一键块供全部 32 个查询连续使用时，BF16 和块缩放 MX（共享缩放因子）路径均出现数值错误。每 8 个查询用 BlockISA 的串行 SYS 块同步并重新装载键块以后，两组种子 1059、2027 均与独立 FP32 点积参考逐字节一致。16 查询一组的 BF16 对照也出现数值错误。

| 32 查询的原生输入格式 | 每查询重载（core cycles） | 每 8 查询同步并重载（core cycles） |
| --- | ---: | ---: |
| BF16 | 82,875 | 60,540 |
| 已展开 FP8 和 E8M0 缩放 | 47,962 | 39,777 |
| 从打包 FP4 开始，在程序内展开 | 65,060 | 57,012 |

MX 使用修正 K128 缩放地址的隔离构建。同样的非零 FP4 值和缩放用于各格式，FP8 展开保留 FP4 数值。可复现记录在 `outputs/ep64_joint_overlap_analysis/`。这些周期包含真实搬运、同步和退役，只覆盖单键块的点积。快速模型的索引还包括多键块流水、ReLU、按头加权和 top-k 选择，因此五层联测保留原时序。

### 联测后的 HBM 命令排程对照

在回传优先和选中 KV 复用同时开启的配置上，追加 `--layers 3 --hbm-pipeline-first-access`。默认方式在首包等待期间预约聚合 HBM 数据端口。对照方式在相同带宽和首包延迟下，让各核用一个有限描述符等待，实际传输开始后再占聚合数据端口。

前三层累计时间由 2.410194 ms 降到 2.357629 ms，节省 52.566 µs。Card 0 聚合端口预约时间总计从 1,049.565 µs 降到 279.731 µs。端口预约缩短远大于系统时延变化。逐层校验了同卡总 HBM 字节、数据端口互斥、逐核描述符槽互斥，以及描述符释放与 SRAM 传输完成的时刻。Card 0 同时在途的描述符峰值是 130 个，一笔事务可同时持有多个描述符。共提交 294,912 个专家贡献并排空，逐核和逐卡容量与对照一致。证据位于 `outputs/ep64_joint_hbm_issue_front3/`。这组数据覆盖主干前三层，HBM 排程仍作为敏感性选项。

### 按候选波次的末包选择回传优先级

`--moe-return-ready-wave-priority` 保留原来的 4 µs 端点就绪时间窗口。每张卡预测各 32 行块所需的最后一包最早何时能进入收发槽，优先处理预测最早的两个块。实际发包继续检查当前收发槽和链路，合并仍等待这些数据在 HBM 可见。该估计使用模拟器已有的路由和生产者完成时刻，未建立运行时预测协议。

64 卡、每卡 64 请求、128K 上下文、seed 1017。主干冷启动五层由 3.849586 ms 降至 3.833144 ms，缩短 16.442 µs。在采用该策略的 256 个卡层实例中，245 个选择了不同于原方案的块。第 2 层每卡最早两个可进入 Attention 的块，相对本卡上一层 MoE 完成时刻的提前量中位数从 46.04、32.46 µs 增到 55.73、48.89 µs。两组的 HBM 读写字节、跨卡回传载荷和 491,520 个专家贡献一致，逐卡、逐核容量一致。核验和可展开泳道位于 `outputs/ep64_ready_wave_return_front5/`。

复跑时在“跨层回传优先与 KV 复用联测”的命令末尾追加 `--moe-return-ready-wave-priority`。

### 同 Die 的第二个回传接收核

`--moe-return-dual-aux` 在主接收核的通信槽会延迟发包时，可以使用本 Die 另一辅助核已有的槽。两个核共享原有 Die 外部端口，Engram 也继续使用原有槽和端口。接收核及实际 NoC 路径进入仿真事件。目的地址及 HBM 提交条件沿用单核接收路径。

五层独立对照中，180,486 行由备用核接收，回传槽重新入队由 2,000,434 次降至 1,114,549 次，但时延从 3.849586 ms 增至 4.091584 ms。第 0 层快 1.651 µs，第 1 层慢 194.698 µs。默认提交顺序下，Engram 查表在专家返回之后预约，且与这些返回共用辅助核槽。64 卡的 Engram 打包数据可见时刻中位数从 99.342 µs 推迟到 759.362 µs，键值投影在各卡第 0 层 MoE 完成后的等待中位数从 41.831 µs 增至 216.967 µs。HBM 读写、回传载荷、贡献数和容量一致，两个五层运行均已排空。详见 `outputs/ep64_dual_aux_return_front5/`。

`--engram-lookup-before-returns` 将依赖已就绪 token 的哈希、查表和写回先提交。Engram 键值投影仍在原位置预约，等展开数据可见和各组原有工作区释放后执行。原固定接收核配置打开该选项后，前两层逐 tick 一致。双接收核配置的前两层由 1.607270 ms 降至 1.399840 ms，改善 207.430 µs，相对原固定接收核对照快 14.384 µs。Engram 打包数据可见时刻的中位数回到 99.342 µs，投影等待中位数降到 36.554 µs。Card 0 原始轨迹核对了数据预约顺序、投影输入依赖及各类 HBM 字节。两组均完成 196,608 个专家贡献并排空。

复跑在“跨层回传优先与 KV 复用联测”的命令末尾追加 `--layers 2 --engram-lookup-before-returns`。加入 `--moe-return-dual-aux` 可重跑双接收核。结果位于 `outputs/ep64_engram_issue_front2/` 与 `outputs/ep64_engram_issue_dual_front2/`。

### 跨服务器激活复用与打包专家权重的边界

对五层合成路由逐行复算后，同一输入到同一远端服务器的路由最多命中两个专家。派发中有 73,275 次重复，可去重载荷的上限为 386,892,000 B。若回传在远端做 FP32 局部加权和，两份 BF16 输出和一份 FP32 部分和等大，这批路由的回传载荷节省上限为 0 B。结果依赖 seed 1017 的合成路由；未用它外推真实路由。逐层路由计数与仿真相符，记录在 `outputs/ep64_return_priority_analysis/wire_bounds.json`。

在原始和带 K128 缩放寻址修正的 SuperScalarModel 构建中运行了 M32×N64×K512 的门控形状探针。BF16 对照与 FP32 参考逐字节一致，E4M3×打包 E2M1 的本地操作数路径仍未通过。将右操作数按普通行布局或 M32 布局加载时，Cube 要求右操作数使用 N8。直接转换成 N8 时，搬运单元的整字节映射无法表达所需的 4 位重排，触发偏移唯一性断言。用 SSM 自带的布局寻址函数核对该尺寸，16,384 个原始字节的两个半字节分别落在不同的 N8 目标字节中。保留原仿真中的反量化成本。探针和日志位于 `outputs/ep64_return_priority_analysis/native_rhs_layout_seed1017/`。

### 回传与 Engram 优化的五层合跑

在动态回传优先级的五层对照上，同时打开双辅助核接收和提前提交 Engram 查表。前两层累计由 1.411659 ms 降至 1.401239 ms，五层由 3.833144 ms 增至 3.896512 ms。第 3、4 层分别增加 21.984、50.160 µs，盖过前两层的收益。两组均提交 491,520 个专家贡献，跨卡回传有效载荷、HBM 读写总量和容量一致，所有事务排空。五层基线继续采用 3.833144 ms 的动态回传优先级配置。证据位于 `outputs/ep64_ready_wave_dual_aux_engram_front5/`。

### 原生读取打包 FP4 专家权重

在独立的 SuperScalarModel 源码副本中修正了三处。搬运单元按半字节生成 N8 布局映射，两个半字节完整且各出现一次才发出该字节。当前实验要求一个目标字节的两个半字节来自同一外部缓存行。Cube 的本地 N8 右操作数缓冲只登记本次实际读取的 K、N 分块，防止相邻 K 块复用同一份数据。原始工具链和 WSE 五层时序模型保持现有路径。

在 1.65 GHz 的原生单核探针中，E4M3 激活乘打包 E2M1 权重，使用真实 BlockISA 指令、E8M0 缩放和向量单元的 FP32 跨块累加。N16、N32、N64 的完整 K5120 投影均与独立参考逐字节一致，且内存请求全部排空。测试包括 19 个有效行的尾块、满 32 行及覆盖全部三位 E4M3 尾数的输入。

| M32×N64×K5120，seed 2027，同输入同二进制 | 核周期 | 退休块 | 内存事务 |
| --- | ---: | ---: | ---: |
| 向量单元先展开权重，再进行块缩放乘法 | 105,353 | 1,004 | 13,666 |
| 直接搬运打包 FP4 | 55,479 | 194 | 5,665 |

直接加载缩短 47.34% 的核周期。为同一个打包用例的外部 SRAM 事务附加 10 ns 延迟后，周期增至 141,069，输出保持逐字节一致。当前核探针耗时包含实际搬运和排空，后续接入系统时需分清核内处理和 WSE 内存服务的计时。Cube 内部跨 K 累加探针尚未通过，保留验证通过的向量 FP32 累加。

补丁、构建和链接哈希、输入输出及原生泳道位于 `outputs/ep64_packed_n8_native/`。从固定源码重建和核验的入口如下。

```bash
bash outputs/ep64_packed_n8_native/reproduce_build.sh outputs/ep64_packed_n8_repro
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tests/native_expert_mx_chain.py \
  --ssm ../.wse-toolchains/wse8-decode/ssm \
  --binary outputs/ep64_packed_n8_repro/ssm/bin/wse_ssm_probe_packed_n8 \
  --output outputs/ep64_packed_n8_repro/full64 --panels 10 --cols 64 --seed 2027 \
  --valid-rows 32 --mode mx --accumulator vec --dense-e4m3 --packed-rhs --trace
```

### FP4 直读的系统时序与核内累加

`--expert-mx-profile` 支持按 N16、N32、N64 三种列宽装入原生测量。模型在 SRAM 端口计入打包激活、权重及缩放因子的读取。在数据返回之后另计搬运尾段，两个操作数都可见后才运行 Cube。尾段从原生轨迹的最后一次外部响应量到相应装载结束，避免重复计入外部 SRAM 服务。每核沿用共享搬运资源，取同一列宽十个 K512 分块中的最大尾段。早启动的第一个专家块保留原 BF16 工作区。该选项只改变普通主干路由专家的 gate 和 up 投影。

第二个隔离补丁修正了 `TMATMULMX.ACC` 的 C 寻址。以普通 Tile 句柄引用前一块 FP32 结果时，C 仍是第一个数学操作数，A、B 和各自缩放也要按这个顺序取数。C 留在核内 Tile 寄存器（CellReg）中，Cube 直接接续累加。原生对照使用 1.65 GHz、M32、K5120，覆盖 N16、N32、N64、19 个有效行及满 32 行。六组补测和主对照都逐字节匹配参考，事务排空。

| 单核 M32 × N × K5120 | 每个 K 块由 Vec 合并（拍） | Cube 从 CellReg 接续累加（拍） |
| --- | ---: | ---: |
| N16 | 32,658 | 28,124 |
| N32 | 39,303 | 32,566 |
| N64 | 55,479 | 35,267 |

N64 采用相同 seed 2027 和数学输入，核周期缩短 36.43%，外部事务从 5,665 减到 2,817。该原生路径在系统模型里对每个 M 块保留两个 C 分片，A、B 双缓冲及两份在途 M 块最多使用 101,376 B CellReg，低于探针配置单处理单元的 256 KiB。模型采用原生 Cube 忙区间的成本，末块另计一次搬运供输出转换。`K=1024` 的打包单块在三个列宽、两个 seed 下均出现错误，因此仍使用 K512。Cube 内专用累加器与 CellReg 是两条路径，本实验采用已经通过数值核验的 CellReg。

可在原生重建脚本的输出目录后加 `cell` 选择第二个补丁，然后将探针命令的 `--binary` 更新为新目录下的 `ssm/bin/wse_ssm_probe_packed_n8_cubec`，并使用 `--accumulator cell`。原生输入、输出、周期和源补丁位于 `outputs/ep64_packed_n8_native/`。五层实验的逐层时延来自 WSE 事件级仿真，仍采用固定专家放置与 seed 1017 的合成路由。

64 卡、每卡 64 个请求、128K 上下文、seed 1017，无草稿和预热。打包权重直读再用 Vec 逐块合并的五层由 3.833144 ms 增至 4.712364 ms。相同输入下使用 CellReg 累加，前两层为 1.420510 ms，逐块 Vec 方案为 1.774023 ms，原基线为 1.411659 ms。三条路径都保留源专家计算块、合并依赖和各层路由。五层的直读及原基线各提交 491,520 个贡献，跨卡载荷与 HBM 字节相同，所有事务排空。

同一基线单独开启 HBM 首包命令流水，五层缩短到 3.763460 ms（降 1.82%）。核验包括每层路由、全系统的 HBM 读写和回传载荷，以及 Card 0 描述符槽、端口互斥和可见性。Card 0 的 HBM 端口预约时间之和从 1,672.884 µs 降到 419.884 µs，实际模型用时缩短 69.684 µs。该差距反映端口服务与其他工作的重叠。逐核 SRAM 峰值 99,962,880 B，逐卡 HBM 占用 21,940,988,280 B。

这一版最忙的跨服共享发送端口在五层内发送 130,049,024 B（线上字节）。按 56 GB/s 单向线速，纯发送下界为 2.322 ms，实际发送占五层窗口的 61.71%。在这条链路承载相同字节时，3 ms 的窗口要求其发送占比至少为 77.41%。Card 0 第 2 层有 255.65 µs 的仿真时间在进行索引打分，其中至少一个 Cube 活跃。相关证据都可从这一版的 `overlap_diagnostic.json` 和原始事件追溯。

第二条优化让 gate 和 up 的同一 K 分块复用一次 MXFP8 激活和缩放搬运，两个投影分别读权重并维护自己的 FP32 结果。在真实 SSM 探针中，两份 N64 输出都与独立参考逐字节一致，合计周期从 68,530 降到 47,735。N16 的 19 行尾块为 53,883 → 32,327 拍，N32 满块为 51,519 → 32,560 拍。系统模型保留两条 K 累加链、两组 B 双缓冲及各自输出，每个 PE 的最大 CellReg 预算为 168,960 B。

64 卡五层的共用激活方案耗时 3.857938 ms，比 3.833144 ms 的同输入对照多 24.794 µs。层 0 与层 3 分别少 1.749、3.777 µs，层 1 与层 4 分别多 14.889、15.157 µs。整机在专家 gate 和 up 路径少重复读取 118,755,901,440 B 的激活和缩放，HBM 读写总字节、回传载荷和 491,520 个专家贡献一致，全部事务排空。Cube 的窗口平均忙时从 31.32% 到 35.09%，Vec 从 38.92% 到 28.56%。原生单核探针的收益主要体现在向量和搬运工作减少，系统的最终完成时刻还受专家输出波次和跨服回传约束。原始事件、源代码哈希和无 PE 子轨的泳道位于 `outputs/ep64_packed_rhs_shared_a_front5/`。

```bash
bash outputs/ep64_packed_n8_native/reproduce_system.sh \
  hbm-pipeline outputs/ep64_ready_wave_hbm_pipeline_front5_repro
bash outputs/ep64_packed_n8_native/reproduce_system.sh \
  packed-shared-a outputs/ep64_packed_rhs_shared_a_front5_repro
```

运行记录和无 PE 子轨的五层泳道位于 `outputs/ep64_ready_wave_hbm_pipeline_front5/` 和 `outputs/ep64_packed_rhs_front5/`。CellReg 的独立两层对照位于 `outputs/ep64_packed_rhs_cell_front2/`。

### 同一交换设备独立选择跨服收发口

`--moe-independent-server-ports` 对分发和回传分别选择发送端口（TX）和接收端口（RX）。一条流的两个端口仍属于同一台物理交换设备。模拟器在每台交换设备上分别求两侧链路最早的可用时刻，跳到两侧都可能可用的下一个时间边界，直至找到整个路径可以预约的时刻。原有传播、credit 及链路带宽继续约束预约。相同时刻保留原默认路径。

单测固定源、目的和消息长度，随机生成了 12 组已有预约，将结果与每组 32 条合法路径的逐路检查对照。另用 32,760 B 消息，让第二台设备只有 TX5 和 RX6 能同时使用，核对采集开关前后的完成时刻、线上字节和链路统计。

64 卡、每卡 64 个请求、128K、seed 1017、无预热。以 HBM 首包流水的 3.763460 ms 为同输入对照，主干前五层降到 3.745272 ms，缩短 18.189 µs。分发和回传分别有 58,362 和 111,825 笔跨服务器传输使用不同编号的收发端口。两次仿真的 HBM 总字节、回传有效载荷及 491,520 个专家贡献相同，事务排空。最忙的共享接收口传送 135,014,976 B，按 56 GB/s 的纯传输下界为 2.411 ms。时序、地址范围、链路租约核验和无 PE 子轨的交互泳道位于 `outputs/ep64_independent_ports_front5/`。

512 次独立路径选择、1,452 个已有租约的宿主微测中，分侧求解与逐查 32 条路径的起始时刻完全相同。五轮中位耗时较逐路枚举缩短 2.69 倍。这组测量只比较两种寻找路径的实现。

```bash
bash outputs/ep64_packed_n8_native/reproduce_system.sh hbm-pipeline \
  outputs/ep64_independent_ports_front5_repro --moe-independent-server-ports
```

### 索引查询跨两个共享键块复用

每核把八个查询的 BF16 矩阵留在局部寄存器中，连续处理两个共享历史键块。不同查询仍执行独立 M32 指令，各自写对应分数。每对键块完成后等待所有读写退役，再装下一组。原生 BlockISA 的普通 M32 矩阵指令限制为 32 行，直接把多条查询拼成 M64、M128 或 M256 会触发合法性检查。让同一份查询跨七个键块连续驻留也出现数值错误，因此当前只保留经过数值验证的两块方案。

在 1.65 GHz 的 SuperScalarModel 单核探针中，每个键块为 N64、K128。两种方案用相同的八个查询和键值，全部输出与独立参考逐字节一致。七键块在 seed 1017、2027 下均从 106,237 拍降到 81,476 拍。十五键块在 seed 1059 下从 227,186 拍降到 169,227 拍。受控对照的原生核周期包含真实访存、同步和退役。

`--index-keep-query-pairs` 只修改共享前缀的 SRAM 读取量，模型沿用现有 Cube 服务成本和 Top-K（选取最高分候选）的依赖。第 2 层每个核的七个完整共享键块只需读取四次查询矩阵。跨越共享前缀和私有键的末块仍分别读取。按两份键块、八份查询和十六份 FP32 分数计算，局部寄存器峰值上界为 229,376 B，小于单处理单元的 256 KiB。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python \
  outputs/ep64_index_query_batch/probe_query_residency.py \
  --ssm ../.wse-toolchains/wse8-decode/ssm \
  --binary ../.wse-toolchains/wse8-decode/ssm/bin/wse_ssm_probe_event_vec_v3 \
  --seed 1017 --queries 8 --panels 7 --key-window 2 \
  --output outputs/ep64_index_query_batch/repro_seed1017_n7
bash outputs/ep64_packed_n8_native/reproduce_system.sh hbm-pipeline \
  outputs/ep64_index_query_pairs_front5_repro --index-keep-query-pairs
```

64 卡、每卡 64 请求、128K、seed 1017、无预热。单独开启该项后，前五层由 3.763460 ms 降到 3.742689 ms。第 0–1 层逐 tick 一致，第 2 层由 975.153 µs 降到 958.657 µs。按模拟器 SRAM 账目，64 卡共减少 51,539,607,552 B 的查询读取。矩阵工作量、HBM 读写字节和回传载荷保持一致，491,520 个专家贡献全部提交并排空。原始事件、核验和五层泳道位于 `outputs/ep64_index_query_pairs_front5/`。

### 专家回传列分片独立归集

`--moe-return-stream-sram-shards` 将专家各核的列分片分别发给原发送核。每片到达后可写入现有发送槽的对应列范围，发送核的单 SRAM 端口仍逐笔服务，远端回传等所有列写完。分片各自封包，线上字节包含各包填充。

Card 0 五层基线中有 2,188 组完整的 16 列分片读取，各层的完成时差中位数均为 0 µs，最大值为 0.767 µs。单消息四行对照中，给一个 SRAM 分片端口加入 20 µs 的先到负载，独立归集使结果提前 0.210 µs。空载时结果反而晚 0.037 µs。真实 B64 前两层由 1.372051 ms 增至 1.377711 ms，196,608 个专家贡献仍全部提交。保留原整组归集。核验与等待统计位于 `outputs/ep64_stream_sram_return_front2/`。

### 跨服交换入口暂存回传分片

`--moe-buffered-return-switch` 把跨服回传分成到交换设备和从交换设备发出两段。每个入口用原 4,096 flit 信用额度计算统一大小的槽。当前回传分片最大 32,760 B 有效载荷，对应 630 个线上 flit，每个入口容纳 6 个槽，占用至多 241,920 B。分片进入后等数据齐全及目的 SRAM 的接收槽可用，才能沿原出口路径继续发送。信用额度在分片离开入口缓冲、经过原入口链路的反向传播时间后归还。这是对现有信用池的分区假设。

受控测试验证了共享入口只有一个槽时的信用等待，也验证了目的接收槽被占用时，源端可以提前把两段回传数据搬到交换入口，目的 SRAM 仍等两段传输结束才写回。

```bash
bash outputs/ep64_packed_n8_native/reproduce_system.sh hbm-pipeline \
  outputs/ep64_buffered_switch_return_front2_repro \
  --moe-independent-server-ports --moe-buffered-return-switch --layers 2
```

### 两侧端口与查询复用联测

64 卡、每卡 64 请求，128K 上下文，合成路由 seed 1017。冷启动仅测主干第 0–4 层。两侧端口选择与索引查询复用同时启用后，五层用时 3.726400 ms，较只选端口的 3.745272 ms 少 18.872 µs，较只复用查询的 3.742689 ms 少 16.290 µs。两组核验均确认 491,520 个专家贡献已提交。Cube 与 Vec 的全窗口忙时占比分别为 32.22% 和 40.15%，分母分别为 8,192 个主矩阵核及 8,704 个物理核乘以测量窗口。

Card 0 的 G0、G6 在五层中始终先于 G1–G5 结束路由专家的 Cube 工作。最后一个路由专家 Cube 结束后，Card 0 跨服接收端仍有 66–90 µs 的实际在传区间，按八个接收端口的区间并集计。现有路由的跨服 MoE 分发和回传，即使实现理想的八端口分摊，五层也需要至少 2.244 ms 的单向线上服务。实跑最忙的 56 GB/s 端口传送了 134,396,224 B，对应 2.400 ms。端口服务可以与算子重叠，不能相加得到整段耗时。原始事件、容量与载荷核验、分析脚本和交互泳道保存于 `outputs/ep64_independent_query_pairs_front5/`。

```bash
PYTHON=../.wse-toolchains/wse8-decode/venv/bin/python \
  bash snapshot/ep64-b64/run.sh --front5 outputs/ep64_independent_query_pairs_front5_repro
```

### 回传分段对照

固定上述 B64 配置，只比较前两层。原 32,760 B 回传分段用时 1.372051 ms。固定改为 16,380 B 后，用时 1.374086 ms。选择 `--moe-return-fill-link-gaps` 时，只有整个对齐前半段能沿原路径放进原预约之前的空档，才将前半段提前，后半段保留原预约起点。两段全部到达后才能写接收 SRAM。拆分位置对齐 52 B 有效载荷，保持线上总字节。该策略实际拆分了 13,326 个分段，用时 1.376814 ms。两组均提交 196,608 个专家贡献并排空，常规配置继续用原分段。原始结果及验证位于 `outputs/ep64_independent_query_return16k_front2/` 和 `outputs/ep64_adaptive_return_gap_front2/`。

```bash
bash outputs/ep64_packed_n8_native/reproduce_system.sh hbm-pipeline \
  outputs/ep64_adaptive_return_gap_front2_repro \
  --moe-independent-server-ports --index-keep-query-pairs \
  --moe-return-fill-link-gaps --layers 2
```

### 同 Die 的注意力头组分担选中 KV 解包

`--attention-share-selected-kv-on-die` 只作用于压缩键值（KV）源层的 SRAM 缓存填充。6 个缓存组组成 3 对。每对按查询行分工，读取并解包各自一半的 FP4，随后从各核 SRAM 经同 Die 的 NoC 把 BF16 结果写入对方原有的缓存位置。下一代填充仍等旧版本的最后一个读者完成。G6 与 G7 的缓存布局不同，继续分别处理。

64 卡 B64 同配置的前三层用时由 2.336528 ms 增至 2.340597 ms。前两层逐 tick 一致。第 2 层少 22,020,096 行解包、6,341,787,648 B HBM 读取，同时增加 22,548,578,304 B 的 Die 内 NoC 有效载荷。核验覆盖逐查询地址、版本、接收可见性、矩阵计算量、路由计数和容量。原填充方式继续用于五层基线。采集和复核脚本位于 `outputs/ep64_die_shared_selected_kv_front3/`。

```bash
bash outputs/ep64_packed_n8_native/reproduce_system.sh hbm-pipeline \
  outputs/ep64_die_shared_selected_kv_front3_repro \
  --moe-independent-server-ports --index-keep-query-pairs \
  --attention-share-selected-kv-on-die --layers 3
```

### 入口层分发窗口

在两侧端口与查询复用的 B64 配置上，前两层都采用 128 行分发窗口时，第 0 层从 694.516 µs 缩至 639.691 µs，第 1 层由 677.535 µs 增至 740.223 µs，两层累计慢 7.863 µs。第 0 层在本卡 Attention 结束前抵达目标的专家输入从 33,865 行增至 62,616 行。第 1 层也有更多输入提前抵达，但这一阶段的提前量没有转化为整层收益。控制变量、分发时序和 HBM 请求数见 `outputs/ep64_independent_query_split_dispatch_front2/verification.json`。

`--moe-split-dispatch-entry-only` 将分发窗口限制在主干第 0 层。分片前后，合并同一目标专家的行数与原路由一致。

入口层单独拆分的五层对照为 3.747556 ms，比 3.726400 ms 基线慢 21.157 µs。第 0 层仍提前 54.825 µs，第 1 层增加 91.779 µs，后面三层追回了部分差距。两组路由行数和逐核容量相同，491,520 个专家贡献均已提交并排空。记录与泳道位于 `outputs/ep64_entry_split_dispatch_front5/`。

```bash
PYTHON=../.wse-toolchains/wse8-decode/venv/bin/python \
  bash snapshot/ep64-b64/run.sh --front5 outputs/ep64_entry_split_dispatch_front5_repro \
  --moe-split-dispatch --moe-split-dispatch-entry-only
```

### 保留选中 KV 后的专家 up 面板缓存

同时开启 `--expert-up-panel-cache` 和选中 KV 缓存时，分配器先确定 KV 的缓存位置和波次数，再把各核剩余 SRAM 分给专家 up 投影的 BF16 权重面板。只有完整放入缓存范围的面板可以复用。写回、读出和跨层地址复用仍计入时序。

64 卡 B64、128K、seed 1017 的冷启动前两层由 1.372051 ms 增至 1.377354 ms。Card 0 的 up 解包事件由两层共 29,760 次减少到 15,259 次，专家矩阵工作量、路由行数和选中 KV 布局一致。196,608 个专家贡献全部提交。结果位于 `outputs/ep64_protected_up_cache_front2/`。

### HBM 端口的并发份额

`--hbm-concurrent-shares` 将同一张卡的 10 TB/s HBM 数据预算记为十份 1 TB/s 的可预约带宽。不同 SRAM 端点的请求可以占用不同份额。需要更多带宽的请求占用多份，读和写共用这十份。每个 SRAM 的 1 TB/s 限制、命令描述符、首次访问等待和数据可见性保持原设置。份额用于记账，表示可并发的共享吞吐。

单元测试覆盖十路并发、第十一路排队、跨卡独立、两份额同时找空档、读写顺序以及未采集模式与采集模式一致。64 卡 B64 的冷启动前两层由 1.372051 ms 变为 1.379628 ms。Card 0 两层各有十份同时工作，同层 HBM 字节与基线一致。196,608 个专家贡献全部提交，事务排空。该模型保留为可选路径。结果位于 `outputs/ep64_shared_hbm_front2/`。

```bash
PYTHON=../.wse-toolchains/wse8-decode/venv/bin/python \
  bash snapshot/ep64-b64/run.sh --front5 outputs/ep64_shared_hbm_front2_repro \
  --hbm-concurrent-shares --layers 2
```

### Engram 按块交接给 Attention

`--engram-wave-handoff` 在同一批哈希表记录解包后，以 32 行为单位执行 Wkv 投影。相邻块顺序复用 SRAM Bank 0 中的输入和投影临时区。各块的投影结果保存在 Bank 0 的不相交区域。每个残差块等自己的专家合并和 Wkv 投影完成后执行 Engram 门控，再交给下一层 Attention。先到的块可使用 Bank 1，Bank 0 等所有 Engram 门控读完投影后才释放。该开关沿用现有的逐行状态版本以及归属卡布局。

64 卡 B64、128K、seed 1017 的冷启动前两层由 1.372051 ms 降到 1.323341 ms，节省 48.710 µs。Layer 1 首块 Attention 的暂存获取时间比本卡最后一块门控完成时间早 90.392 µs，取 64 卡中位数。Card 0 的 Wkv 投影乘加和 HBM 输入字节逐项一致。新路径在 SRAM 中显式写回完整的四路残差。两组逐核容量一致，196,608 个专家贡献均已提交，所有事务排空。两层证据保存在 `outputs/ep64_engram_wave_handoff_front2/`。

在相同条件下运行前五层，耗时由 3.726400 ms 降到 3.677580 ms，节省 48.820 µs。Cube 和 Vec 的全窗口忙时占比分别为 32.65% 和 40.71%。491,520 个专家贡献均已提交，活动资源全部排空。原始事件、运行配置、核验和 2,388,062 条明细事件的交互泳道位于 `outputs/ep64_engram_wave_handoff_front5/`。

```bash
PYTHON=../.wse-toolchains/wse8-decode/venv/bin/python \
  bash snapshot/ep64-b64/run.sh --front5 outputs/ep64_engram_wave_handoff_front5_repro \
  --engram-wave-handoff
```

### 索引点积同时复用查询与缩放因子

在同一个核的 SuperScalarModel 探针中，输入包含八个查询和七个 N64 键块，点积形状为 M32×N64×K128。种子 1017 和 2027 均使用非零 FP4 值与变化的 E8M0 缩放，两组结果都与独立参考逐字节一致。FP8 使用同值展开，核耗时如下。

| 核执行路径 | 周期 |
| --- | ---: |
| BF16，每两个键块复用查询 | 81,476 |
| 每个键块重读查询的 FP8 路径，含 FP4 展开 | 80,256 |
| 每两个键块复用查询和缩放的 FP8 路径，含 FP4 展开 | 67,584 |
| 每两个键块复用查询和缩放，FP8 数据已展开 | 57,410 |

FP4 展开计入时，带缩放指令的路径比复用查询的 BF16 路径少 17.05% 的核周期。探针使用修正 K128 缩放地址的隔离构建。核算子之外的查询量化、整机调度、按头加权和 top-k 仍沿用整机模型原路径。程序、逐字节校验和原生轨迹位于 `outputs/ep64_index_mx_multi_panel/`。

查询及缩放连续复用三块键时，七键块的打包 FP4 起点从 81,476 周期降至 62,662 周期，种子 1017 和 1059 均通过逐字节核对。十五键块、种子 2027 的对照由 169,227 周期降至 125,497 周期。两组节省 23.09% 和 25.84%。这些时延均为单核、单活动 PE 的原生测量。

### 四处理单元的索引窗口与整机验证

`--index-mx-prefix` 用带 E8M0 缩放的 E4M3 数据执行完整的不可变历史键块。键从已有 FP4 数据展开，查询在投影后先旋转，再按 32 元素做 FP4 量化，最后把相同数值装入 E4M3。查询分片经卡内网络汇聚和广播。混合私有键的尾块继续读 BF16 键，查询也还原为同值 BF16。索引分数和 Top-K 接口保持原格式。快速模型计入 SRAM 读写、片上流量和格式转换，其中查询旋转和量化的 Vec 成本采用解析计数。

原生四处理单元（PE）对照使用 M32×N64×K128、每 PE 8 个查询和 7 个键块。一次保留 8 个查询出现逐字节差异。拆成两个 4 查询窗口后，seed 1017 和 2027 的全部 4 PE 均与独立参考匹配，每 PE 恰有 7,168 个点积运算周期。seed 2027 的四 PE Cube 发射跨度为 81,705 周期，同形状 BF16 对照为 152,880 周期。跨度包含发射间隔，测量终点是最后一次 Cube 发射。原生程序和构建记录在 `outputs/ep64_index_mx_four_pe/`。隔离版 gfsim 使用已验证的 K128 缩放寻址修正，并在输出转储前排空内存请求、导出缓存。源码工具链目录保持原样。

四查询窗口每个 PE 的 Tile 寄存器预算为 140,544 B。八查询窗口先前的整机灵敏度试验由 3.677580 ms 降至 3.640021 ms，其中第 2 层缩短 27.439 µs。该窗口的全尺寸四 PE 探针有数值差异，仅作时序对照。

### 跨服回传使用有限入口缓存

`--moe-elastic-return-switch` 允许回传先进入已有交换机端口。在端口信用额中留出直通报文的往返信用后，一个入口最多同时保存 5 个最大分片。入站和出站按同一线速推进，收到首个完整 flit 后即可转发，剩余分片连续到达。端口较早的入口空档只有在目的可见时刻不晚于原直通路径时才使用。缓存归还包含反向传播时间。假设原信用额可供这两种路径分区，链路速率和 SRAM/HBM 配置沿用原值。

64 卡、每卡 64 请求、128K 上下文、合成路由 seed 1017、无预热。单独开启该开关时，前两层从 1.323341 ms 降至 1.317293 ms。36,018 个分片使用入口缓存，196,608 个专家贡献全部提交。HBM 读写总字节和回传有效载荷与对照一致，所有事务排空。原始事件、源码归档和核验位于 `outputs/ep64_elastic_switch_front2/`。

同时采用四查询索引窗口和有限入口缓存后，主干前五层由 3.677580 ms 降到 3.632308 ms，减少 45.272 µs。第 2 层从 953.230 µs 降至 924.406 µs。两次都提交 491,520 个专家贡献并排空，HBM 读写总字节和跨卡回传有效载荷相同。每核 SRAM 峰值为 99,962,880 B，每卡 HBM 占用为 21,940,988,280 B。核验及无 PE 子轨的交互泳道位于 `outputs/ep64_validated_mx_elastic_front5/`。

最忙的跨服端口在五层内发送 137,123,712 B。56 GB/s 单向线速对应 2.449 ms 纯发送时间，当前五层窗口内的线速利用率为 67.41%。按相同流量和端口分配，3 ms 要求该端口的利用率达到 81.62%。把主干第 0 层再分成两个提前派发的窗口，单层少用 53.553 µs，但同条件前两层由 1.317293 ms 增至 1.349081 ms。第 1 层各卡的分发最后落盘时刻中位数提前了 51.98 µs，MoE 完成时刻中位数推迟 46.20 µs。该组合留在对照目录 `outputs/ep64_elastic_entry_split_front2/`。

以下命令重跑四查询窗口和回传联测，并按同一份时序事件生成可展开的 HTML 泳道。

```bash
out=outputs/ep64_validated_mx_elastic_front5_repro
python_bin=../.wse-toolchains/wse8-decode/venv/bin/python
PYTHON="$python_bin" bash snapshot/ep64-b64/run.sh --front5 "$out" \
  --engram-wave-handoff --index-mx-prefix --moe-elastic-return-switch &&
  "$python_bin" designs/wse_parallel/tools/render_tiled_front5.py --run "$out" \
  --templates snapshot/ep64-b64/view_templates --hide-pe
```

### 同一目的服务器的重复激活

`--moe-server-fabric-multicast` 只处理同一个验证位置发往同一远端服务器多个专家的路线。每份激活经过一次源端发送和一次目的端上联接收，再由目的服务器交换端口向各专家卡复制。各分支仍占用原有网卡、Die 外部接口和片上链路。各专家使用原接收槽，等待输入范围写入 HBM 后才开始计算。白皮书讨论了 Reticle 内的片上组播。跨服交换端口的复制能力是本次灵敏度试验的假设。 [WSE 架构白皮书](https://github.com/PTO-ISA/wse-model/blob/1361e38550a7a208a1a5928a1af082c48c88bf6c/docs/design/wse-system-architecture-whitepaper.md)

在四查询索引窗口和有限回传入口缓存的对照上，64 卡、每卡 64 请求、128K、seed 1017 的主干前两层由 1.317293 ms 降至 1.230482 ms。跨服上联少传 29,244 份激活，减少 154,408,320 B 有效载荷。专家映射和回传数据格式沿用对照。196,608 个专家贡献全部提交，所有事务排空。核验和原始轨迹位于 `outputs/ep64_fabric_multicast_front2/`。

同配置运行主干第 0–4 层，组播试验由 3.632308 ms 降至 3.502910 ms，提交并排空 491,520 个专家贡献。73,275 份激活在上联去重，共少传 386,892,000 B 激活有效载荷，回传仍为 4,940,677,120 B。最忙的 56 GB/s 单向端口传送 127,673,088 B，对应 2.280 ms 纯发送时间。若流量及端口分配保持相同，五层 3 ms 要求该端口利用率达到 76.0%，试验中为 65.1%。Card 0 第 1–4 层各有 81–98 µs 在回传，且对应层的矩阵和向量单元均空闲。该统计取本卡活动区间的并集。摘要、核验、重叠统计和交互泳道位于 `outputs/ep64_fabric_multicast_front5/`。

### 软件中转与 Engram 查表的辅助核槽竞争

软件中转使用目的服务器现有卡内的辅助核，再经服务器内八卡 mesh 分发。默认提交次序下，中转报文占用了同核 SRAM 通信槽，下一层 Engram 查表排到其后。`--engram-lookup-before-dispatch` 在 token 就绪后先预约查表的请求、返回和打包写回。Engram 投影仍等待数据可见以及原矩阵工作区释放。

以 3.632308 ms 单播配置作对照，软件中转加查表提前预约在同样的 64 卡 B64、128K、seed 1017、无草稿和预热条件下，主干第 0–4 层用时 3.499888 ms，缩短 132.420 µs（3.65%）。查表打包结果就绪时刻的 64 卡中位数为 76.385 µs。所有 491,520 个专家贡献均已提交，全部服务排空。两组的 HBM 写入字节、回传载荷、逐核容量和矩阵单元累计忙时一致。去重少读 386,892,000 B HBM 激活。矩阵单元的全窗口忙时比例由 31.32% 升至 32.50%，向量单元由 43.00% 升至 44.38%。这一轮仿真只计主干前五层。DeepInfer 的 950DT 曲线用完整 decode 计吞吐。

```bash
out=outputs/ep64_relay_early_engram_front5_repro
python_bin=../.wse-toolchains/wse8-decode/venv/bin/python
PYTHON="$python_bin" bash snapshot/ep64-b64/run.sh --front5 "$out" \
  --engram-wave-handoff --index-mx-prefix --moe-elastic-return-switch \
  --moe-server-relay-dispatch --moe-relay-duplicate-rows --engram-lookup-before-dispatch &&
  "$python_bin" designs/wse_parallel/tools/render_tiled_front5.py --run "$out" \
  --templates snapshot/ep64-b64/view_templates --hide-pe
```

事件、源码归档、运行摘要及交互泳道位于 `outputs/ep64_relay_early_engram_front5/`。

软件中转版本中，最忙单向上联端口传送 128,974,464 B，在 56 GB/s 线速下需 2.303 ms，实际利用率为 65.81%。若流量及端口分配保持相同，3 ms 对应 76.77%。将已采集的五层按物理时刻叠加后，Card 0 的第 1–4 层各有 55–91 µs 正在回传，同时采集范围内的所有 Cube、Vec 均空闲。第 2 层累计有 165 µs 在索引打分，其中约 46 µs 和本层分发或回传同时进行。按活动区间并集统计，同一时刻只计一次。链路忙时和计算忙时可重叠，不能相加推算端到端时延。数据见同目录的 `overlap_comparison.json`。

`--engram-lookup-sram-slots` 也可独立启用。该开关为每卡 8 个辅助核各预留 8 个有限通信槽。B64 下每槽 28,672 B，每卡增加 1,835,008 B SRAM 占用。两类流量使用同样的 SRAM 端口、HBM 带宽和链路。两层同配置对照中，软件中转用时由 1.387999 ms 降至 1.234098 ms，64 卡的 Engram 打包结果就绪中位数由 664.576 µs 提前至 92.975 µs。查表结果及专家输出继续在对应的提交点可见。196,608 个专家贡献均已提交，HBM 总读写字节与回传载荷一致。核验见 `outputs/ep64_relay_engram_slots_front2_r1/verification.json`。

跨服回传的接收槽预约也做了独立对照。`--moe-return-head-gate` 允许发送端利用已有传播时间提前出发，首个 flit 仍等接收槽可用后才抵达。五层为 3.633530 ms，相对原基线慢 1.222 µs。核验见 `outputs/ep64_return_head_gate_front5/verification.json`。

在软件中转和查表提前预约的配置上，`--moe-dispatch-source-retirement` 进一步让源卡发送槽在上联流首跳发完后释放。中转槽等所有分支的首跳都发完才释放，各分支仍等自己的传输尾部和 HBM 提交完成才对专家可见。独立两层对照由 1.231621 ms 降到 1.228112 ms，节省 3.508 µs。196,608 个贡献完成并排空。该结果的核验位于 `outputs/ep64_relay_retire_front2/verification.json`，五层结果使用前述配置。

### 分发与回传交错的两层对照

对照沿用上述 64 卡 B64、128K、seed 1017 配置，带软件中转、Engram 提前查表和首跳释放发送槽。只测主干第 0–1 层，无草稿和预热。固定分组方案先分发每卡两个副本组和一个轮换的普通专家组。包含这些专家输入的中转包仍整包发送。三组各自收到完整输入后，先预约计算与回传，再恢复剩余组的分发。每个专家仍使用原 M32 分块和接收地址，所有回传仍等实际专家输出。预留槽方案只给第一批回传使用辅助核原有八槽中的后四槽，其余槽留给随后提交的分发。

| 两层配置 | 仿真时延 | 共用一次权重读取的配对数 |
| --- | ---: | ---: |
| 原提交顺序 | 1.228112 ms | 8,055 |
| 固定专家组交错 | 1.540729 ms | 3,720 |
| 固定专家组交错，预留分发槽 | 1.338939 ms | 6,549 |
| 原分发顺序，先回传最先到齐的八分之一专家，预留分发槽 | 1.238177 ms | 8,055 |

按 Card 0 网卡链路的活动区间并集统计，分发和回传的重叠时长由两层合计 5.37 µs 增至 67.16 µs，预留槽时为 91.43 µs。整层仍变慢。固定分组降低了同一专家的输入到达密度，原有 FP4 权重面板复用随之减少。保留槽缓解了这个问题。三组执行的矩阵块数、HBM 总读写字节和回传有效载荷一致，196,608 个专家贡献均已提交并排空。原始事件和核验位于 `outputs/ep64_interleaved_dispatch_return_front2/` 和 `outputs/ep64_interleaved_dispatch_reserved_front2/`。

`--moe-interleave-ready-experts` 保持原有分发候选顺序，只在八分之一有输入的专家已排完全部输入后，先为这批专家预约计算和回传。权重配对数、逐核容量、HBM 总读写字节和回传有效载荷与对照一致，196,608 个贡献全部提交并排空。两层仍多耗时 10.065 µs，继续使用原提交顺序作为当前五层配置。核验位于 `outputs/ep64_interleaved_ready_experts_front2/`。

`--expert-pair-wait-us 8` 允许后续完整 M32 输入块等待一个即将到齐的同尺寸块，共用下一次权重读取。首块和不足 32 行的尾块沿用原配对条件。单卡单专家对照中，多等 5.20 µs 后，尝试配对的两个块中后一个提前 7.93 µs，前一个推迟 20.83 µs。在原 64 卡两层调度中，8 µs 内没有新增配对，时延、配对数和事件数均与 1.228112 ms 的对照一致。记录位于 `outputs/ep64_panel_pair_delay_probe/` 和 `outputs/ep64_expert_pair_wait8_front2/`。

```bash
out=outputs/ep64_interleaved_dispatch_reserved_front2_repro
PYTHON=../.wse-toolchains/wse8-decode/venv/bin/python \
  bash snapshot/ep64-b64/run.sh --front5 "$out" --layers 2 \
  --engram-wave-handoff --index-mx-prefix --moe-elastic-return-switch \
  --moe-server-relay-dispatch --moe-relay-duplicate-rows \
  --engram-lookup-before-dispatch --moe-dispatch-source-retirement \
  --moe-interleave-dispatch-return --moe-interleave-reserve-dispatch-slots
```

### 索引工作区和跨层回传

旧的回传冲突检查未计入 MXFP8 查询缓冲。对 65,536 个位置的混合精度索引，第二个 Attention 缓冲原来用到 7,852,032 B，和从 7,774,208 B 开始的专家回传缓存重叠 77,824 B。当前位置重建路径直接把分数表送入分层 Top-K，不单独写每核候选表。去掉这块 131,072 B 的预留后，第二个缓冲止于 7,720,960 B，和回传缓存相隔 53,248 B。回传缓存仍保留 352 行。地址检查和执行共用同一份配置推导。需要显式候选表或空间仍有冲突的索引层继续使用原有等待条件。逐层地址和容量见 `outputs/ep64_index_sram_layout_verified_front5/address_audit.json`。

`--moe-return-focus-wave` 按源和目的槽可用时刻、原链路的发送时间与传播时间估计最早能完成的验证块。在原 4 µs 就绪窗口内，该块的回传优先于第二个块。链路、信用额度及 SRAM/HBM 提交规则沿用基线。64 卡 B64、128K、seed 1017、无草稿和预热的前三层，从 2.147909 ms 降到 2.139934 ms，缩短 7.975 µs。294,912 个专家贡献均完成并排空。核验位于 `outputs/ep64_focus_return_wave_front3/`。

`--index-prefix-before-returns` 在上一层 Attention 释放工作区后准备下一层的不可变索引前缀。它使用原有 SRAM 预留，范围在专家结果合并区之下。只有可按验证块交接的压缩比 2 索引层走这一支路。查询和私有键仍等各自的残差和 KV 更新。

同样的 B64 前三层对照中，提前准备前缀将时延从 2.147909 ms 降至 2.139107 ms，节省 8.802 µs。Card 0 首次读取前缀 SRAM 的时刻由 1,115.28 µs 提前到 833.27 µs，首次索引打分由 1,229.53 µs 提前到 1,224.26 µs。查表前的残差和查询仍是打分的依赖。该轮保持原专家分块和 12,354 次权重配对，294,912 个贡献全部排空。轨迹和核验在 `outputs/ep64_index_prefix_early_front3/`。

只应用地址修正的五层复跑仍为 3.499888 ms，五个层结束时刻与旧结果逐 tick 一致。491,520 个专家贡献均已提交并排空，190 项回归通过。复跑可使用下面的命令。末尾加 `--moe-return-focus-wave` 或 `--index-prefix-before-returns` 可分别复测相应的调度方案。

```bash
out=outputs/ep64_index_sram_layout_verified_front5_repro
python_bin=../.wse-toolchains/wse8-decode/venv/bin/python
PYTHON="$python_bin" bash snapshot/ep64-b64/run.sh --front5 "$out" \
  --engram-wave-handoff --index-mx-prefix --moe-elastic-return-switch \
  --moe-server-relay-dispatch --moe-relay-duplicate-rows --engram-lookup-before-dispatch &&
  "$python_bin" designs/wse_parallel/tools/render_tiled_front5.py --run "$out" \
  --templates snapshot/ep64-b64/view_templates --hide-pe
```
