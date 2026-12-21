# 从一次解码读懂 wse-sim

这套仿真器回答的是“给定部署、算子切分和硬件预算，一步解码要多长时间”。它把计算、搬运和通信拆成带依赖的事件，为每个事件预约硬件资源。输入只需要模型结构、路由和访问轨迹等数据，无需加载模型权重或实际生成文本。

## 从哪里开始读

```text
wse-sim/
├── wse_sim/                  运行时 Python 包
│   ├── __main__.py           命令入口
│   ├── config.py  data/      生成配置、读取并校验输入
│   ├── decode.py             选择计时范围、采集事件、统计利用率
│   ├── model/                层、算子、核、存储和通信
│   ├── engine/               资源预约和事件计时
│   ├── audit.py  report.py   泳道检查、整步验收和 950DT 对比
│   └── render.py  templates/ 生成 HTML
├── calibration/              与 SuperScalarModel 对照的独立实验
├── tests/                    回归测试
├── tools/                    分段实验、运行对比和泳道打包
├── results/                  发布时保存的结果
└── outputs/                  本地实验结果，Git 忽略该目录
```

从 [命令入口](wse_sim/__main__.py) 选择模式，再跟进 [decode.py](wse_sim/decode.py)。

| 模式 | 入口函数 | 含义 |
|---|---|---|
| `full` | `run_full_step()` | 调用 `w.run()`。先算草稿层 40–42，再算主干层 0–39，最后执行编号 43 的输出投影、采样与状态更新。等全部服务结束后计时。 |
| `front5` | `run_front5()` | 独立执行主干 0–4 层，跳过草稿，关闭后续层专用预取。用于同口径比较算子改动。 |
| `analyze` | `report()`、`render()`、`audit()` | 读取运行目录的摘要和原始事件流，重新生成图表及检查结果。只有整步运行生成 950DT 对比。 |

每卡 64 个请求，64 卡做专家并行（EP64），全局共 4,096 个请求。草稿每卡处理 192 行，主干每卡验证 256 行。完整一步中的前五层保留草稿和后续预取的影响，与单跑 `front5` 有不同的初始条件。

## 一层怎样执行

[config.workload()](wse_sim/config.py) 构造的对象是 [NoHBMWorkload](wse_sim/model/storage.py)。读整步循环时直接看 [Workload.run()](wse_sim/model/workload.py)，它维护每卡的前序依赖，依次提交嵌入、特定层的 Engram 查表、注意力和混合专家（MoE）。这里的 Python 调用顺序是提交顺序。已经产出的分块可以先交给下一阶段，实际重叠由各分块的就绪时间和资源冲突决定。

同一个 `w` 在不同文件中有多个同名方法。Python 按下面的顺序查找方法，`super()` 从当前类的下一个位置继续查找。这个顺序和算子的执行先后是两回事。

```text
NoHBMWorkload                 storage.py
  → AttentionMoEOverlapWorkload  attention_moe_overlap.py
  → PeerReturnWorkload           peer_return.py
  → PanelWorkload                dataflow.py
  → DataflowMixin                dataflow.py
  → PanelGemmMixin               panel_gemm.py
  → OptimizedWorkload            attention.py
  → WeightCacheMixin             weight_cache.py
  → GemmPipelineMixin            gemm_pipeline.py
  → Workload                     workload.py
```

例如，跟踪主干第 1 层的单卡请求时，先看 [attention_moe_overlap.py](wse_sim/model/attention_moe_overlap.py) 如何在第 0 层预取 Engram、在第 1 层消费结果。进入 `w.attention()` 后，该文件负责跟踪每批输出何时可用，[peer_return.py](wse_sim/model/peer_return.py) 检查复用的存储区是否还有读者，[attention.py](wse_sim/model/attention.py) 展开注意力计算。接着 `w.moe()` 通过路由把行送到专家，执行 Gate、Up、激活和 Down，再把结果送回请求所属卡。检查两阶段能否重叠时，从 `release_attention_bank()` 和 `prepare_moe_inputs()` 追踪同一批行。

## 改一个参数或算子，应该看哪里

| 问题 | 建议从这些文件开始 |
|---|---|
| 模型层数、索引复用、部署开关从哪来 | [model.json](wse_sim/data/model.json)、[profile.json](wse_sim/data/profile.json)、[config.py](wse_sim/config.py)。最终生效值看运行摘要的 `hardware`，配置加载时还会注入容量、带宽和核参数。 |
| 每卡 136 个核怎样分工 | [mapping.py](wse_sim/model/mapping.py) 将每个芯粒的 34 核分成两个 16 核主计算组和 2 个辅助核。全卡共 128 个主计算核和 8 个辅助核。 |
| 核内哪些资源可并行 | [core.py](wse_sim/model/core.py) 定义每核 4 个处理单元（PE）。每个 PE 有自己的矩阵单元 Cube、向量执行资源 Vec 和寄存器资源。前端及加载、存储端口由核内共享。 |
| 注意力在等什么 | [attention_dataflow.py](wse_sim/model/attention_dataflow.py) 管分块与缓冲，[index_score.py](wse_sim/model/index_score.py) 管索引打分，[selected_kv_cache.py](wse_sim/model/selected_kv_cache.py) 与 [storage.py](wse_sim/model/storage.py) 管键值缓存（KV cache）保留、刷新和分发。 |
| 专家矩阵乘为什么有空泡 | [panel_gemm.py](wse_sim/model/panel_gemm.py) 的 `_panel_gemm()` 展开分块读取、权重转换、累加和写回。[panel_costs.py](wse_sim/model/panel_costs.py) 提供快速路径的成本计划。修改依赖时还要核对 [_native.pyx](wse_sim/engine/_native.pyx) 的 `panels()`，用 [test_core.py](tests/test_core.py) 比较采集与快速路径。 |
| 片上容量、主机读、跨卡通信如何计费 | [storage.py](wse_sim/model/storage.py) 管片上静态存储器（SRAM）放置和主机请求，[ssd.json](wse_sim/data/ssd.json) 描述固态硬盘（SSD）服务假设。[network.py](wse_sim/model/network.py) 和 [topology.py](wse_sim/engine/topology.py) 定义路径，[dataflow.py](wse_sim/model/dataflow.py) 和 [peer_return.py](wse_sim/model/peer_return.py) 管派发、回传和接收。 |
| 校准数据怎样进入仿真 | [calibration/](calibration/README.md) 保存独立对照实验。[ssm_ops.py](wse_sim/model/ssm_ops.py) 等模块使用算子成本。完整解码由事件引擎推进，校准范围以具体算子和形状为准。 |

## 怎样核对 DeepInfer 的精度配置

[默认配置](wse_sim/data/profile.json)打开 `deepinfer_precision`，参照 DeepInfer 提交 `7008148` 和模型版本 `08c8657`。这里的精度指权重、激活、累加结果和通信数据的格式。仿真器据此选择计算吞吐、安排格式转换、统计读写及传输字节。它不计算具体的浮点值，接受率仍按 75% 设定。

| 路径 | 计算和存储方式 |
|---|---|
| [注意力输出投影](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L205-L243) | 上下文按每 32 个值共享 1 字节缩放因子的 8 位浮点格式（MXFP8）量化。第一段投影 `wo_a` 用 FP32 累加，归约后直接量化，第二段 `wo_b` 读取量化结果。每行 4,096 个值含缩放共 4,224 字节。 |
| 路由、键值压缩和输出头 | 路由器和压缩投影用 BF16（16 位浮点）权重。主干和草稿词表投影用 BF16 乘法，输出 FP32 分数，草稿的 Markov 修正还要读取这份分数。 |
| [混合专家分发与合并](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L409-L513) | 主干和草稿都在源端量化后分发，每行 5,280 字节。路由专家的 FP4 权重展开为 FP8，门控激活读取两份 BF16 结果，再量化给下投影。按合并接口的 BF16 输入建模跨卡返回，每行 10,240 字节。 |
| 注意力与索引 | 键值缓存按紧凑格式存储。WSE 展开后用 BF16 计算注意力，索引查询计入 FP4 量化，扫描按各自的执行路径计费。 |

存储容量按运行时布局核算。矩阵用 [specs()](wse_sim/model/workload.py) 枚举，词嵌入、归一化等参数由同一文件中的 `TEXT_PARAMETERS` 逐项分配。运行时会展开缩放因子，另存一份拼接的草稿键值投影，还要按页对齐各核分片。[精度测试](tests/test_precision.py) 单独核对检查点原始字节数和运行时读写。对照实验若要恢复跨机压缩返回，只需同时打开 `nohbm_return_mxfp8` 和 `nohbm_return_mxfp8_shards`，保留其余配置。

## 怎样核对矩阵和向量的计费

[Workload.gemm()](wse_sim/model/workload.py) 的普通矩阵乘法计算 `Y = XW`。每个输出分片按行块读取激活和权重，单独写回 FP32 结果。后续 `k_reduce` 按自己的输入和输出预约 SRAM。举例来说，单核 M=32、K=256、N=64、两输入均为 BF16 时，Cube 读 16 KiB 激活和 32 KiB 权重，写 8 KiB 结果。显式分块流水会单独写出各个 K 分块的部分和。

[通用向量公式](wse_sim/model/vector_cost.py) 按操作次数估算执行时间。每核 4 个 PE，每个 PE 有 32 个 FP32 通道。配置中的 `vec_bytes_per_cycle` 用每次操作 4 字节表示这 128 个通道的算术吞吐。按当前 60% 效率和 8 周期启动成本，执行 `f` 次操作用 `320 + ceil(40 × f / (128 × 0.6))` 个计时刻度。输入字节数只影响显式 SRAM 读取。前端、加载、存储和寄存器访问分别预约资源。已有 SuperScalarModel 模板的算子直接使用校准周期。

[回归测试](tests/test_cost_accounting.py) 固定操作次数和输出大小，单独改变输入字节数，再核对开启采集和关闭采集时的结束时刻及资源统计。

## 怎样解释泳道上的空白

[Scheduler.event()](wse_sim/engine/scheduler.py) 接收前序事件、资源名和服务时间。前序事件的最晚结束时刻决定何时具备执行条件，调度器再寻找足够长的可用区间。[reservations.py](wse_sim/engine/reservations.py) 和 [_native.pyx](wse_sim/engine/_native.pyx) 处理资源预约，[calendar.py](wse_sim/engine/calendar.py) 处理服务日历。`Done(id, end)` 把事件编号和完成时刻交给下游。`join()` 汇合依赖。1 个 tick 是 1/66 纳秒，在 1.65 GHz 下每个核周期有 40 个 tick。

例如两次 Cube 计算之间有空白，先查第二次计算依赖的激活读、权重转换和累加缓冲释放时间。若最后一项刚完成，优先检查缓冲复用。如果输入都已就绪，再看资源预约和发射约束。全系统平均忙时占比能定位高负载资源，具体等待原因仍需沿事件依赖检查。

[发布结果](results/index.html) 中，[阶段泳道](results/front5_timeline.html) 覆盖 64 卡，[硬件泳道](results/resource_timeline.html) 展示第 0 卡和关联外部链路。到 [summary.json](results/summary.json) 核对全系统数据时，`model_ticks / 66,000,000` 是模拟的毫秒数，`host_seconds` 是服务器执行仿真花的秒数。各条向量流水可以同时工作，忙时比例应分别看。

## 如何做一次受控优化对比

在仿真服务器上从仓库根目录执行以下命令。每次实验使用新目录，Python 环境需要安装本仓库及其本机扩展。分段工具为了支持逐项对照，默认关闭本次新增的优化，正常运行的 `front5`、`full` 则读取发布配置。

```bash
python tools/bench_layers.py 0 4 outputs/front-base
python tools/bench_layers.py 0 4 outputs/front-both --overlap --rotate
python tools/bench_layers.py 8 10 outputs/mid-base
python tools/bench_layers.py 8 10 outputs/mid-both --overlap --rotate
python tools/bench_layers.py 20 22 outputs/late-base
python tools/bench_layers.py 20 22 outputs/late-both --overlap --rotate
python tools/panel_gaps.py outputs/front-both > outputs/front-both/gaps.json
```

[bench_layers.py](tools/bench_layers.py) 的 `--overlap` 允许单个 32 行分块在转换和写回当前列时启动下一列计算。`--rotate` 让两个输入缓冲跨列连续轮换。`--in-place` 单独控制复用层就地读取所选 KV。中后段样本从重建索引的层起跑，前一层的残差在零时刻就绪，早先的资源争用随之清空。只能在同一层段内比较配置。

[panel_gaps.py](tools/panel_gaps.py) 对每个 PE 按时间排列全部 Cube 事件，仅统计同一层中相邻两次相同专家投影计算之间的空档。若中间有别的 Cube 计算，前后两次投影就不再相邻。输出按 PE 累加，除以 544 和 66,000 得到第 0 卡每个 PE 平均的微秒数。最后就绪的直接输入只能解释局部等待。判断优化是否有效，还要看整段用时。

选定候选后跑一次完整解码，再执行 `python tools/compare_decode.py results outputs/full`。[compare_decode.py](tools/compare_decode.py) 检查两次运行的验收结果、存储放置、专家矩阵运算量及 KV 行数。相邻完成时刻之差可以相加得到整步耗时。首张卡能进入第 0 层到最后一张卡完成第 4 层的时间，包含与草稿重叠的部分，单列为 `front5_envelope_ms`。
