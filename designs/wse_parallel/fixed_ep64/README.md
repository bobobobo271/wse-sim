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

代码按全部43层和输出阶段生成事件。FP4+scale真实计入SRAM容量，Vec转换与BF16 Cube成本分别预约资源。N64分片可能不均匀，逐核上限100 MB。公共权重溢出时产生HBM及NoC refill；KV在owner HBM，选中工作集通过显式树传输。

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


## 当前配置与流水复现（mesh + 56 GB/s）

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
