# 路由投影的分块与原生对照

每个路由投影核执行 `[1,5120] × [5120,48]`，输入先从 BF16 转成 FP32。旧的 BlockISA 降低路径每 128 个 K 元素把权重拷入临时区，再以 64 列计算。直接用 48 列执行时，SuperScalarModel（SSM）的矩阵单元 CUBE 拒绝结果的 CELL 描述符。新路径每个 K128 分块发出合法的 N32 和 N16 矩阵乘，两条指令都直接读取原权重面板，行步长为 192 B。两个列片各占各自的输出范围，沿 K 的 FP32 加法顺序保持一致。临时区只保留 256 B 的累加块和 256 B 的部分结果块。

快速配置用批量区间记录 FP32 操作数读取、CUBE 运算、临时区读写、向量单元 VEC 的 K 归约，以及结果写入。SRAM（静态随机存储器）端口仍与同核其他访问共享。原生核逐块执行，快速轨迹合并一张面板内的各类服务区间，按无缓存命中的上界计临时区访问。投影仍等待两份 FP32 转换结果提交，回传仍等待投影结果写完。

## 原生精度

从相同 PyPTO 源生成 BlockISA ELF，在真实 SSM 和 WSE_parallel 上执行。每核使用独立操作数，种子为 1017。固定核频率 1.65 GHz、片上网络频率 2 GHz、SRAM 端口带宽 1 TB/s，控制变量为每个 SRAM 事务的首响应延迟 10 或 20 ns。同一负载在两种延迟下复用 ELF 和数据。只有独立的 K=1024 单核样本用于确定 N32 和 N16 的 CUBE 块占用，分别为 435 和 253 核周期。以下对照检查原生地址、128 B 事务、原生指令占用和数据可见顺序，计时从投影首次请求操作数到最后一次对应 SRAM 服务完成。

| 用例 | 每核 K | 样本数 | 时延误差 |
| --- | --- | ---: | ---: |
| 八核并发，初始化 FP32 操作数 | 256、512、1024、1536、2048、3072、4096、5120 | 16 | −3.20% 至 −2.33% |
| 八核并发和额外完整宽度单核，先在设备内执行两次 BF16 转换 | 同上 | 18 | −0.10% 至 +1.22% |

第二行的原生投影会淘汰前一次权重转换留下的 192 条脏行。诊断重放补齐这 24,576 B 后再计算误差。生产模型按单写约定，在这四个 K=5120 转换后样本上直接与原生对比，偏差为 −1.99% 至 −1.69%。较窄面板中这笔固定重复流量所占比例更高，单写模式的原生基准应使用第一行。完整宽度每核的两组 CUBE 合计 27,520 周期，39 次 VEC 加法合计 507 周期，所有对照的两类单位占用均逐项吻合。所有算子完成并排空，合成输入上的 FP32 输出逐字节等于独立参考。

## 完整八核路由

先单独换降低路径做原生 A/B。单核完整宽度、10 ns 的转换加投影模型时间由 47,708,560 tick 降至 23,963,960 tick（−49.77%），原生事务由 59,112 降至 28,153。两个版本使用相同输入值和数值验收条件。一个系统 tick 为 1/66 ns。

完整路由用一个请求、一张卡、八核、10 ns 首响应，执行激活读取、BF16 权重转换、八块投影、归属核拼接、排序和权重归一化。新旧原生程序的 384 个 logits 和前六名排名均逐位吻合参考，归一化权重最大绝对误差为 `2.98×10⁻⁸`。激活拉取和分片读取的有效字节一致。模型时延由 825.97 µs 降至 464.47 µs（−43.77%），全部事务排空。这个用例的原生归属核使用 SRAM 拉取，生产配置的组播和主动回传继续使用独立的原生网络对照。

## 八卡快速回归

B=8、初始上下文 127、三步、种子 1017，合成决策覆盖 40 层和输出词表投影。960 个投影实例启用新成本。24 个输出 token 与之前相同。HBM（高带宽内存）、片上网络和卡间流量计数一致。本地 SRAM 服务增加 307,200,000 B，来自每核每次投影的 312 条 128 B 临时区事务和结果写入对齐。预测累计时间从 4,251.109 ms 变为 4,252.831 ms（+0.041%）。准备、加载、宿主模拟及绘图分别耗时约 2.97、1.01、21.51、0.18 s。封存包独立重放后，摘要、时序轨迹与计划验证逐字节一致。

单步用同一合成决策，预先加载两版计划后在同一进程交替模拟。每种配置预热一次，计时三次，统计包括调度与摘要轨迹采集。宿主时间中位数为 7.06 s 和 6.94 s。单步预测批时延为 1,499.58 ms 和 1,500.85 ms。

这里验收了局部投影的核时延、共享端口服务和真实降低后的完整八核路由。生产式组播、激活与权重转换在同一核上重叠的完整路由窗口，以及同负载全模型端到端误差与宿主倍数仍待配对。

## 复现

从工作树根目录运行。原生 ELF、请求、占用切片和对照评分位于 `docs/gates/logs/wse8-router-panel/`。

```bash
D=../.wse-toolchains/wse8-decode
W=designs/wse_parallel
O=docs/gates/logs/wse8-router-panel-repro
B=docs/gates/logs/wse8-target-shards/compact/wse_ssm_probe
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"
for K in 1024 5120; do
  "$PY" "$W/tests/router_cast_fixture.py" --ssm "$D/ssm" --binary "$B" \
    --projection --lengths "$K" --latency 660 1320 --output "$O/split$K"
done
"$PY" "$W/tests/router_cast_fixture.py" --ssm "$D/ssm" --binary "$B" \
  --projection --cores 8 --lengths 256 512 1024 1536 2048 3072 4096 5120 \
  --latency 660 1320 --output "$O/split-tp8"
"$PY" "$W/tests/router_cast_fixture.py" --ssm "$D/ssm" --binary "$B" \
  --projection --fp32-operands --cores 8 --lengths 256 512 1024 1536 2048 3072 4096 5120 \
  --latency 660 1320 --output "$O/clean-tp8-final"
"$PY" "$W/tests/router_panel_accuracy.py" --root "$O"
"$PY" "$W/tests/full_router_pipeline.py" --ssm "$D/ssm" --model "$D/model" \
  --binary docs/gates/logs/wse8-packed-experts/wse_ssm_probe_quiet \
  --tp 8 --hidden 5120 --sram-latency-ticks 660 --output "$O/full-router-tp8"
"$PY" "$W/tools/run_decode.py" all --backend event-cost \
  --config "$W/configs/deepseek_v41_flash_1017_wse8_fast.yaml" \
  --batch-size 8 --context-len 127 --decode-steps 3 --seed 1017 \
  --value-mode synthetic --trace-level summary --output "$O/b8s3"
```
