# Attention 的多头 KV 组播精度

用同一份 DeepSeek-V4.1-Flash-1017 全尺寸合成负载做通信对照，固定八卡、批大小 8、初始上下文 127、连续三步及种子 1017。每个查询头由一个核处理。每次分发由归属核读出一份 BF16（16 位脑浮点）KV（键值缓存），片上网络在分叉处复制，63 个远端核分别写入本地 SRAM（静态随机存储器）。归属核直接使用本地数据。核频 1.65 GHz，网络频率 2 GHz。网络每 16 个时隙中给集合通信 12 个，给 PGAS（分区全局地址空间）访存 4 个。每条有向链路的输入缓冲为 16 个 flit（链路流控单元）。

## 八头原生闭环

维度 512，每头 64 个已选位置，种子 1017 生成非零输入，SRAM 首响应 10 ns。物理核为一张卡上的 0、1、8、33、34、35、54、63，横跨两个 die。PyPTO 生成 BlockISA 程序，在 SuperScalarModel（SSM）的八个核实例运行。七个远端 KV 缓冲从零开始，由同一笔 WSE 组播写入。七个端点均完成本地 SRAM 写入后，探针才开放远端头的读取。输出窗口以实际原生算子完成为终点，结束信号和排空时间单独保留在原生摘要中。

| 指标 | 原生 | 离散事件模型 |
| --- | ---: | ---: |
| 最后一个头输出可见 | 529.615 µs | 530.880 µs |
| 逐链路线传总量 | 2,824,640 B | 2,824,640 B |

整组时延误差 +0.24%，单头最大绝对误差 0.39%。原生八份输出均与独立参考逐字节一致，退休 131,097 条指令和 22,552 个块，385,818 笔请求和响应全部排空。原生最晚 SRAM 写入完成为第 72,006 tick，远端最早读取为第 142,692 tick，单位均为 1/66 ns。

关闭系统 trace 后，原生单次宿主仿真为 243.052 s，结果、模型时钟和事务计数与开启 trace 相同。关闭快速模型的记录，预热后测 20 次，宿主中位数为 1.235 ms。两边都单独取仿真阶段，局部用时比约 19.7 万倍。快速模型计算时延和流量，原生运行同时执行数值指令。原生单次运行前段与其他精度测试交叠。

## 63 个远端接收者的原生网络对照

从全尺寸密封负载读取实际路由、释放时刻和有效载荷。原生 WSE 按网络时钟推进。重放的释放时刻向后取整到一个网络周期，保留 Calendar 相位。两次生产争用窗口包含原 trace 上与目标组播占用同一注入端、接收端或有向链路的直接竞争流量，来源为 HBM（高带宽内存）返回。人工压力用例在同一卡的另一 die 释放第二棵树，两波均走集合通信时隙。

| 用例 | 目标最后到达时延，原生 | 目标最后到达误差 | 目标端点最大误差 | 误差小于 10% | 顺序反转对数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 独立，1,024 B，尾块 1 位置 | 30.5 ns | −1.64% | 1.89% | 63/63 | 0 |
| 独立，2,048 B，尾块 2 位置 | 45.5 ns | 0.00% | 0.00% | 63/63 | 0 |
| 独立，65,536 B，整块 64 位置 | 858.0 ns | 0.00% | 0.00% | 63/63 | 0 |
| 生产组播 34873，与一笔 HBM 返回重叠 | 859.5 ns | −0.47% | 0.47% | 63/63 | 0 |
| 生产组播 187564，与两笔 HBM 返回重叠 | 858.0 ns | 0.00% | 0.00% | 63/63 | 0 |
| 同优先级双树压力，主树 65,536 B | 1554.0 ns | +8.66% | 19.07% | 56/63 | 470 |

各用例的注入与接收有效载荷、实际路径和逐链路线传总量与原生一致。第一个生产争用窗口有两个端点对在快速模型中同时完成，原生可以区分顺序。双树压力下的小树有 3 对顺序反转，最大端点时延误差 3.04%。主树最后到达在 10% 内，逐端点时延和顺序未达标。当前模型以整棵树同时申请多条共享链路，再按分支补传播时间。共享分支的等待因此会作用到其他分支。

冻结窗口只比较指定的竞争业务。在第一个生产用例中，窗口内的 HBM 返回时延对齐，但原始完整生产 trace 中同一笔返回耗时约为窗口内的两倍。该项只作为组播侧验证，完整 HBM 竞争域需要另外回放。

## 全尺寸回归和流量修正

修正前，归属核既从本地 SRAM 获得输入，也被计入组播接收者。新导出的负载移除了 3,776 个这样的零跳网络目的端。用同一份八卡三步负载复跑，网络接收有效载荷减少 **217,694,208 B**，从 122,708,026,464 B 降至 122,490,332,256 B。注入字节、实际链路线传字节、其他计数及逐步输出保持一致。共完成 745,808 个操作、24 个输出 token，累计预测时延 **4622.808 ms**。

本次快速运行用时为准备 3.63 s、加载 1.27 s、宿主仿真 25.75 s、绘图 0.23 s。测量期间后台有原生对照运行。这是单次运行的记录。八卡全负载相对于同负载原生 SSM 的端到端误差和宿主加速仍待验收。

## 复现

从工作树根目录运行。详细网络对照使用流量修正前的密封包和原始事件，最后一条生成修正后的密封包及泳道图。

```bash
D=../.wse-toolchains/wse8-decode
W=designs/wse_parallel
L=docs/gates/logs
O="$L/wse8-attention-fanout-repro"
P="$L/wse8-router-push/wse_ssm_probe"
PROD="$L/wse8-attention-sram/split-b8s3/bundle"
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"

"$PY" "$W/tests/attention_multicast_pipeline.py" --ssm "$D/ssm" \
  --binary "$P" --output "$O/heads8" --lanes 0 1 8 33 34 35 54 63
mkdir -p "$O/heads8-quiet"
WSE_PROBE_DISABLE_SYSTEM_TRACE=1 \
  "$P" "$O/heads8/bundle" "$O/heads8-quiet/execution" 660 1 8 event
"$PY" "$W/tools/run_decode.py" simulate --backend event-cost \
  --bundle "$PROD" --trace-level detail --output "$O/detail"
"$PY" "$W/tests/attention_fanout_accuracy.py" --bundle "$PROD" \
  --trace "$O/detail/timed_trace.json" --native "$L/wse8-engram-card/wse_network_windows" \
  --heads "$O/heads8" --heads-quiet "$O/heads8-quiet" \
  --competing-op 34873 187564 --output "$O"
"$PY" "$W/tools/run_decode.py" all --backend event-cost \
  --config "$W/configs/deepseek_v41_flash_1017_wse8_fast.yaml" \
  --batch-size 8 --context-len 127 --decode-steps 3 --seed 1017 \
  --value-mode synthetic --trace-level summary --output "$O/b8s3"
```

已执行的工作负载、ELF 与反汇编、原生与快速时序、逐端点误差及流量修正明细在 `docs/gates/logs/wse8-attention-fanout/`。八卡三步产物包括 `b8s3/swimlane.html`、`b8s3/perfetto.json`、`b8s3/overview.svg`、`b8s3/summary.json` 及 `b8s3/bundle/memory_report.json`。
