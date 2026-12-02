# Engram 控制器排队和八卡精度复测

2026-12-01。复测使用上一轮封存的八卡 B=8、初始上下文 127、40 层单步 SuperScalarModel（SSM）程序。该程序的隐藏维为 32、专家数为 16。固定同一批输入、核校准、实体路由和 10 ns SRAM 首包延迟。快速侧读取去掉时戳的操作和请求批次，重新计算释放及完成时刻。

## 查表返回为什么会等

对第 1 层请求 7 的第一个打包行读取，32 笔 HBM 事务平均往返 1,339,633 ticks。请求发出到抵达控制器平均 67,891 ticks，HBM 服务为 13,233 ticks，其余时间出现在回包阶段。最慢一组中，HBM 已完成的数据等了约 60 微秒才发上第一跳，进入链路后的传播约 0.75 微秒。原生 WSE 的同源队列需等前一条流排空才接受下一条开始发送。热点控制器的后续回包因此会一起等候。

按链路平均带宽分摊时，每批会较早释放源端，漏掉回包排队。按整批的往返串行化又会把原本能穿插的请求绑定在一起。逐事务窗口版本保留原生请求的大小和端点，每次响应释放一个槽位，允许下一个请求进入。控制器按提交顺序持有源端发送权到排空。网络仍推进批次和事务边界；每个事务内的链路传播和 Calendar（周期时隙）都用批量公式求解。

## 同一缩小负载的精度对照

| 重放方法 | 整步预测 | 整步误差 | 逐请求相邻层最大绝对误差 | 低于 10% 的请求层 | Engram 最大绝对误差 |
|---|---:|---:|---:|---:|---:|
| 上一轮隔离路由 | 20.009 ms | −2.72% | 13.03% | 304 / 320 | 18.68% |
| 有限请求窗口加共享链路 | 20.056 ms | −2.49% | 11.97% | 307 / 320 | 16.37% |
| 整批同源排空 | 21.594 ms | +4.98% | 8.44% | 320 / 320 | 16.24% |
| HBM 回包按队列排空 | 20.855 ms | +1.39% | 5.51% | 320 / 320 | 21.49% |
| HBM 逐事务释放槽位 | 20.525 ms | −0.21% | **4.32%** | **320 / 320** | **19.29%** |

原生整步为 20.569 ms。各版事务数均为 9,128,582，网络有效载荷及线上字节也与原生相等。逐事务版本还有三个局部 Engram 区间高估超过 10%，都在第 1 层。Engram 区间从其首个哈希操作完成算到输出可见，口径小于一整层。留出的八卡单层、量化 MoE 和独立 Engram 整段误差分别为 +6.99%、+4.91% 和 +1.78%。留出用例继续使用原核校准。

逐事务版本在新进程独立加载，整个 40 层的完成时刻与首次执行逐字节相同。已导出批次的加载、服务参数整理和模拟分别用时约 1.4、9.1 和 9.2 秒。模拟预热一次并测量三次，9.2 秒为中位数。原生参考来自此前写 trace 的一次周期执行，宿主计时范围不同。

## 完整尺寸生产计划

按审计后的 HBM 地址访问 FP8 行和独立 E8M0 尺度。每个控制器收到自己的行请求，两类读服务完成后才能发回数据。同一个 HBM 路由器等上一条逻辑流排空再发下一条，独立控制器可并发。拥有请求的卡在本地写入、读出并解包，再释放 WKV 投影。解包生成 PyPTO 中间表示，解包和门控的生产时长仍采用解析模型。行轮转和每卡八端口条带是模拟放置假设。

固定八卡、B=8、初始上下文 127、seed 1017 和完整模型形状，采用同一份合成决策。单步和三步输出全部保留，分别为 8 和 24 个 token。三步的 968 个控制器请求通过行地址、权重和尺度配对、返回依赖以及容量检查。

| 完整尺寸运行 | 旧预测时延 | 新预测时延 | 准备 | 加载 | 宿主仿真 | 绘图 |
|---|---:|---:|---:|---:|---:|---:|
| B=8 单步 | 101.504 ms | 99.818 ms | 1.395 s | 0.309 s | 9.156 s | 0.089 s |
| B=8 三步 | 286.800 ms | 279.141 ms | 2.829 s | 0.927 s | 28.427 s | 0.089 s |

两行是完整尺寸的快速模型预测和宿主实测。相同权重放置、初始状态、请求决策和输出 token 逐项对齐。完整尺寸的同负载 SSM 端到端时延与宿主加速比仍待验收。缩小尺寸的 Engram 原生对照也保留逐组件超标项。

小尺寸八卡三步封存决策回放也通过了 5,760 个专家贡献、960 次滑动窗口更新、72 次长期 KV 追加、912 次版本化读取及 16 条跨步反馈检查。

## 复现

```bash
cd /Users/bo/Documents/ChatGPT/Pycircuit/pyCircuit-wse-parallel
D=../.wse-toolchains/wse8-decode
O=docs/gates/logs/wse8-engram-contention
PYTHONPATH=designs/wse_parallel "$D/venv/bin/python" \
  -m fast_runtime.native_batch_replay \
  --workload docs/gates/logs/wse8-multicore-causal/b8-40-historic/batch_workload.json \
  --sram-latency 660 --shared-links --source-fifo hbm-rolling \
  --output "$O/repro"

PYTHONPATH="$D/pypto/python" "$D/venv/bin/python" \
  designs/wse_parallel/tools/run_decode.py all \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8.yaml \
  --backend event-cost --fidelity fast --value-mode synthetic \
  --batch-size 8 --context-len 127 --decode-steps 1 --seed 1017 \
  --trace-level summary --output outputs/engram-wse8
```

原生逐事务证据在 `lookup-txn-stages.json` 和 `lookup-return-links.json`。原生对照及逐层误差在 `hbm-rolling-b8-40-historic-score.json`。完整尺寸的泳道、Perfetto、时序和容量表在 `b8s1-final/` 与 `b8s3-final/`。概要 trace 保留第 0 步的两个 Engram 层及第 2 层资源事件。
