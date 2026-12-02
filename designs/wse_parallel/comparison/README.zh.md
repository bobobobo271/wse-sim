# 64 卡 WSE-lite / 950DT 离线 Decode 比较

本目录执行 DeepSeek-V4.1-Flash-1017 的**分析级性能预测**：64 卡，初始上下文 131072，固定 nextn=3、接受率折算 75%。完整计入三层 draft、四十层 target、LM head、采样与通信，之后以 τ=3.25 折算生成速度。数据精度、容量来源和暂定成本见 [assumptions.zh.md](assumptions.zh.md)。

## 环境与统一入口

从 `wse-sim` 仓库根目录执行。需要 Python 3.14；本机已用 3.14.7。依赖版本固定在 `requirements.txt`。当前环境可以继续使用既有工具链里的 Python：

```bash
D="$(cd ../.wse-toolchains/wse8-decode && pwd)"
"$D/venv/bin/python" -m pip install -r designs/wse_parallel/comparison/requirements.txt
"$D/venv/bin/python" designs/wse_parallel/comparison/fetch_references.py
"$D/venv/bin/python" designs/wse_parallel/tools/run_comparison.py all \
  --output outputs/comparison
```

`all` 依次扫描六个并发和五组配置、捕获 B_total=2048 的完整迭代、绘图并调用官方 Trace Processor 验证。已存在的候选结果会复用；改变模型代码或配置时请使用新输出目录，防止混用版本。本次测试额外用三个独立宿主进程并行执行扫描；模型调度仍是确定性的。

分开运行：

```bash
"$D/venv/bin/python" designs/wse_parallel/tools/run_comparison.py run \
  --batch-size 2048 --ep 8 --optimized --capture --output outputs/comparison/trace
"$D/venv/bin/python" designs/wse_parallel/tools/run_comparison.py sweep --output outputs/comparison
"$D/venv/bin/python" designs/wse_parallel/tools/run_comparison.py render --output outputs/comparison
"$D/venv/bin/python" designs/wse_parallel/tools/run_comparison.py verify --output outputs/comparison
PYTHONPATH=designs/wse_parallel "$D/venv/bin/python" -m unittest comparison.test_contracts comparison.test_native -v
```

`--override '{"cube_efficiency":0.4}'` 等选项可以改变暂定硬件参数；敏感性对照应保存到独立目录。并行组只支持 EP8/16/32/64，跨卡 CP=1。硬件、模型和官方来源分别在 `configs/comparison/hardware.json`、`model.json`、`sources.json`。修改模型形状需要同时修改本轮工作负载中的显式算子表达式，目前不是任意模型配置编译器。

## 产物与 Perfetto

- `decode_pareto_950dt_vs_wse_lite.png/.svg`：官方 PNG 数字化点与预测曲线。
- `wse_candidates.csv`、`candidates.json`：全部扫描结果；每个配置子目录保留 summary 和 memory。
- `trace/wse_lite_decode.pftrace`：完整 64 卡原生 trace；`uuid/parent_uuid` 建立真实父子轨道。
- `trace/wse_lite_decode_focus.pftrace`：Card 0、layer 20 及相关路径、依赖完成点。
- `trace/events/layer_XX.jsonl.gz`：所有实际调度事件及完整字段。主 trace 为控制解析内存，只保留 `event_id/layer_id` 参数；完整字段按同一 ID 回查。focus 文件直接保留详细参数。
- `trace/trace_manifest.json`：覆盖、时钟、过滤范围及 flow 显示策略；`resources.json` 保存实际资源树。
- `perfetto_overview.png`、`perfetto_core_detail.png`、`perfetto_dataflow_detail.png`：从同一事件数据绘制的预览，明确区别于 Perfetto UI 截图。
- `perfetto_validation_*.json`：官方 Trace Processor 的原始输出和解析检查。

在 [Perfetto UI](https://ui.perfetto.dev/) 选择 **Open trace file**，先打开 focus 文件。沿 `System → Cards → Card 0 → Die 0 → Core 0 → Cube / Vec / MEM / SRAM` 展开，模型层通过 `layer_id` 查询。HBM 在卡级；片内 NoC 在 die 级；跨 die 链路在卡级；SU 卡间链路在 `System/Interconnect`。没有 process/thread 绑定来替代层级。

主 trace 较大；UI 内存不足时使用本机 Trace Processor，或先看 focus。示例：

```bash
.references/perfetto/trace_processor_shell --full-sort \
  outputs/comparison/trace/wse_lite_decode_focus.pftrace \
  -Q 'SELECT s.name,s.ts,s.dur,t.name FROM slice s JOIN track t ON t.id=s.track_id LIMIT 20'

"$D/venv/bin/python" designs/wse_parallel/comparison/event_query.py \
  --trace outputs/comparison/trace --layer 20 --event-id <所选事件的ID>
```

时间量子是 1/66 ns。主 trace 的整数纳秒时间只在输出时向下取整，原始事件保留 tick。资源区间表示服务或预约，`ready_tick` 与开始之间表示排队；树形电路预约可能保留分支空隙，不能直接把预约跨度解释为净传输忙时。概览使用每层/资源的包络，包络内部可以有空隙。

## 比较与验证条件

950DT 来源固定为 [DeepInfer 官方图](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/decode_pareto_ascend.png)，六点采用各轴 ±2 像素读图误差。吞吐换算直接按官方 [plot_pareto.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/sweep/plot_pareto.py)。只有共同速度范围内作分段线性读图，不向外推断。

测试使用固定 seed=1017、相同工作量和共享资源参数。扫描路径和采集路径比较模型 tick、事件数、算量/流量清单与资源统计；单资源测试只改变首包延迟或是否竞争，核分片测试保持形状和代价相同。所有候选逐核检查 SRAM 预算、逐卡检查 HBM；广播的双缓冲按合成路由峰值分配，容量不足时先减少常驻权重并增加 refill。

本轮的完整工作负载指性能工作量覆盖，不表示已经装载官方权重、生成文本或对本轮大 batch 作了 SSM 误差标定。此前原生核和八卡路径继续保留。
