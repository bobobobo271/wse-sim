# 512 维 attention 的 SRAM 服务对照

现有计算模型覆盖矩阵单元 CUBE 和向量单元 VEC 的块占用。原生记录显示，当前 PyPTO 降低路径的 QK 评分还包含密集的 KV（键值缓存）转置、面板读写和取指。以单头 512 维、64 个选中位置为例，原生 QK 窗口为 30,088,080 tick，其中数据 SRAM 服务占 29,087,982 tick，约 96.7%。一个 tick 为 1/66 ns。两次试用原生 TTRANS 转置指令都在指定模拟周期上限内未完成，交付继续采用数值验证通过的显式转置路径。

## 实现与边界

快速后端保留每 64 个位置一块的在线更新。每个阶段先按 64 B 取指和 128 B 数据读请求占用核的共享 SRAM 端口，再推进核内控制、CUBE 或 VEC。计算后单独提交 SRAM 写入，消费者等待写回。方向相同的请求以批次推进。控制成本来自原生阶段窗口扣除 SRAM 服务和已有计算块占用的余额。后续块沿同一条最大值、分母和输出累加依赖链更新。组播、跨核接收和外部 KV 读取保持既有事件边界。

校准用 64、65、66、129 个选中位置在 10 ns 下的同形状原生程序。其中 1 和 2 位置尾块的 QK、PV 分别由单个原生 CUBE 块执行，实测为 498 和 310 核周期。已有合法矩阵 ISA 和 PyPTO 依赖保持不变。默认快速计划对 512 维头、64–258 个选中位置、尾块长度为 0、1 或 2 的窗口应用该模型。其他形状延续计算和显式组播模型。生产路径的批次包含已观测到的当前降低路径中间访问，省去原生探针用来验证算子边界的同步写入。

## 原生留出

所有用例采用种子 1017、一个活跃 SSM 核、1.65 GHz 核频、2 GHz 网络时钟，使用真实 PyPTO 降低出的 BlockISA ELF。Q 和 KV 已备妥，静态随机存储器（SRAM）首响应为 10 或 20 ns。20 ns 对照保持 129 位置用例的 ELF 和输入不变。每笔存储服务按事务身份核对地址、大小和方向，输出与独立参考逐字节相同，指令、块及事务全部退休或排空。计时到最终结果可见，结束信号的剩余开销单独保留在原生摘要中。

| 选中位置 | SRAM 首响应 | 原生窗口 | 同步开销对齐后的整段误差 | 最大分阶段误差 |
| --- | ---: | ---: | ---: | ---: |
| 130 | 10 ns | 1079.747 µs | +0.002% | 6.62% |
| 193 | 10 ns | 1605.906 µs | −0.013% | 4.77% |
| 258 | 10 ns | 2134.034 µs | +0.007% | 2.58% |
| 129 | 20 ns | 2059.930 µs | +0.018% | 8.20% |

生产批次按口径省去探针同步时，四组整段仍在 0.15% 误差内。最宽留出用例的真实分配量为 2,720,000 B，低于该窗口 2,883,584 B 的模型上界和每核 4,000,000 B 的工作区预留。

129 位置的 10 ns 样本另外用同一 ELF 关闭系统事件输出重跑。原生宿主仿真为 57.689 s。快速局部模型关闭轨迹，预热一次再测 20 次，宿主中位数 0.333 ms。计时从载入完成后开始，约为 17.3 万倍的单头窗口用时比。

## 跨 die 双头与八卡回归

独立的双头用例在同一卡的物理核 0、34 上并行运行，各处理一个 512 维头和 64 个选中位置。输入仍用种子 1017，SRAM 首响应 10 ns。归属核通过原生 WSE 网络分发 65,536 B 的 BF16 KV，目的核等到 SRAM 写入完成后才读取。两个输出均与独立参考逐字节相同，原生与快速模型的逐链路线传字节均为 1,694,784 B。最后一个头的输出就绪分别为 **529.761 µs** 和 **530.880 µs**，快速模型高估 **0.21%**。这个用例的跨 die 分发只有一个远端头。

完整形状八卡回归固定 B=8、初始上下文 127、三步、种子 1017 和相同的合成决策。覆盖 40 层、输出词表投影和 20,800 个本地 attention 阶段。两版的 24 个输出 token、HBM 服务字节和网络流量一致。新增 1,297,215,848,448 B 本地 SRAM 服务，三步预测累计时延从 **4204.181 ms** 变为 **4622.808 ms**（+9.96%）。新配置的准备、加载、宿主模拟和绘图分别耗时 3.26、1.14、22.92、0.20 s，控制组单次宿主模拟为 23.18 s。新封存包在独立进程中重放时，摘要和时序轨迹逐字节一致。

另跑了 B=1、初始上下文 32,768 的完整单步。其中 2,000 个 attention 计算阶段，24 个符合新配置，其余使用既有计算模型。完整 64 头并发、长上下文全部形状、整机同负载误差和加速比仍需原生验收。

## 复现

从工作树根目录运行。原生运行和逐阶段评分位于 `docs/gates/logs/wse8-attention-sram/`。

```bash
D=../.wse-toolchains/wse8-decode
W=designs/wse_parallel
L=docs/gates/logs
O="$L/wse8-attention-sram-repro"
P="$L/wse8-router-push/wse_ssm_probe"
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"
for S in 65 66 129 130 193 258; do
  "$PY" "$W/tests/sparse_attention_pipeline.py" --ssm "$D/ssm" --binary "$P" \
    --heads 1 --cols 512 --rows "$S" --max-cycles 6000000 --output "$O/d512-s$S"
done
mkdir -p "$O/d512-s129-20" "$O/quiet129"
ln -s "$PWD/$O/d512-s129/bundle" "$O/d512-s129-20/bundle"
"$P" "$O/d512-s129-20/bundle" "$O/d512-s129-20/execution" 1320 1 8 cycle
WSE_PROBE_DISABLE_SYSTEM_TRACE=1 \
  "$P" "$O/d512-s129/bundle" "$O/quiet129/execution" 660 1 8 cycle
for S in 65 66; do
  T=$(jq -r '.cores[0].cycles' "$O/d512-s$S/execution.summary.json")
  A="$O/tail$S-cube"
  mkdir -p "$A"
  WSE_SSM_COMPACT_UNIT_TRACE=1 GFSIM_CORE_TRACE_PREFIX="$A/ssm" GFSIM_CORE_TRACE_IDS=0 \
    GFSIM_CORE_TRACE_WINDOW="$((T-40000)):$((T+1))" \
    "$P" "$O/d512-s$S/bundle" "$A/execution" 660 1 8 cycle
done
"$PY" "$W/tests/attention_multicast_pipeline.py" --ssm "$D/ssm" \
  --binary "$P" --other-lane 34 --output "$O/multicast-crossdie"
"$PY" "$W/tests/attention_sram_accuracy.py" --root "$O" \
  --calibration-64 "$L/wse8-online-attention/native-d512-s64" --quiet-129 "$O/quiet129" \
  --multicast "$O/multicast-crossdie"
"$PY" "$W/tools/run_decode.py" all --backend event-cost \
  --config "$W/configs/deepseek_v41_flash_1017_wse8_fast.yaml" \
  --batch-size 8 --context-len 127 --decode-steps 3 --seed 1017 \
  --value-mode synthetic --trace-level summary --output "$O/b8s3"
```
