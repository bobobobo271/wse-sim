# Engram 投影的 136 核放置和网络对照

2026-12-01。这个用例沿用生产方案的四个 die、每 die 34 核。完整 WKV（键和值的投影矩阵）有 25,600 个输出列。前 120 核各算 192 列，后 16 核各算 160 列。原生算子采样使用一个 K128 输入分块，完整投影的输入维度为 6,144。

## 已验证的编译和放置

PyPTO 导出 54,368 个操作和 136 份 BlockISA 镜像。每个核的 FP8 权重和 E8M0 指数尺度均位于其本地 SRAM，权重 3,276,800 B，尺度 3,200 B。最大单核地址分配加原生运行状态预留为 11,861,120 B。该容量只对应 K128 样本。所有镜像、地址段和依赖均通过 bundle 校验，没有权重溢出到其他核或 HBM。导出和校验共 116.10 秒。原生运行的进度与最终状态由 `k128-full-card/` 保存。

原生适配器按来源核查找请求和响应，用到期时间索引未来的端口服务。到期或需要重试的事务仍按原有 `(src_id, txn_id)` 顺序提交。冻结的两个双核用例分别覆盖等待外部分片和本核先成为关键路径。新旧适配器的系统事件、输出和统计逐字节一致。此处的优化用于原生参考适配器，八卡生产快速引擎继续使用离散事件和批量传输。

## 生产尺寸的片上通信

两侧采用同一组物理端点和路由。核 0 广播 `6144 × 2 B` 的 BF16 输入，覆盖其余 135 个核。回收用例让远端核分别发送 384 B 或 320 B，使用同一归属核的共享接收端口。网络频率 2 GHz，Calendar 每 16 个周期给这类流量 4 个槽，每条有向链路设 16 个在途 flit（流控传输单元）的信用。分批回收用例把相邻 die 的就绪时间错开两个 Calendar 周期。三个用例独立运行，单独量化网络传输，不计核执行或 SRAM 服务。

| 用例 | 原生总时延 | 预测总时延 | 总时延误差 | 单目的完成时刻误差小于 10% |
| --- | ---: | ---: | ---: | ---: |
| 广播到 135 个核 | 536 ns | 535 ns | −0.19% | 135 / 135 |
| 135 个分片同时回收 | 2,128 ns | 2,183 ns | +2.58% | 15 / 135 |
| 按 die 错开回收 | 2,128 ns | 2,183 ns | +2.58% | 22 / 135 |

三个用例的路由、注入字节、接收字节和实际链路字节均一致。广播的单目标最大绝对误差为 1.37%。两组回收的单目标最大绝对误差均为 306.35%，发生在最早完成的一个分片，原生 63 ns，预测 256 ns。对于原生完成时间不同的 9,045 对分片，同时回收时有 6,632 对在快速模型中反序，另有 166 对并列。共享接收口的总负载预测准确，单流仲裁的误差仍明显。

原生链路窗口显示，在同时回收时第 3 个 die（从 0 编号）的 34 个分片于第 1,182 至 1,901 个网络周期完成。现有快速模型给出第 3,693 至 4,366 周期。这个差异已经出现在到达边 `1 → 0` 的发送窗口，值得继续对照逐跳信用释放与竞争仲裁。当前结果保留每条流在参考和快速模型中的完成点，供后续模型用同一批用例复测。

## 复跑

```bash
D=../.wse-toolchains/wse8-decode
W=designs/wse_parallel
L=docs/gates/logs/wse8-engram-card
O=outputs/engram-card-check
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W/frontend:$W/kernels:$W"

"$PY" "$W/tests/fast_accuracy.py" network --native "$L/wse_network_windows" \
  --output "$O/network" --link-windows --network-case engram_wkv_broadcast \
  engram_wkv_gather_incast engram_wkv_gather_staggered

"$PY" "$W/tests/quant_linear_pipeline.py" --ssm "$D/ssm" \
  --binary "$L/wse_ssm_probe_fresh" --input-features 128 --output-features 25600 \
  --card-layout --tiled --resident-weight --kind FP8E4M3FN --output "$O/native"

"$PY" "$W/tests/engram_tp_accuracy.py" --case "$O/native" --early-gates \
  --profile docs/gates/logs/wse8-engram-tp-accuracy/frozen-singles-gates.json
```

原生网络原始记录、精度比较、核镜像来源和文件哈希在 `docs/gates/logs/wse8-engram-card/`。随后 136 核 K128 原生运行正常结束，输出逐位一致，端到端时延和共享 SRAM 的修正见[信用区间跳过与 136 核对照](credit_period_reference.zh.md)。完整 K6144 的投影和同负载八卡完整 decode 仍各需独立的端到端对照。
