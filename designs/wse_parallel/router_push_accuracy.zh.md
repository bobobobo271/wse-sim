# 组播路由的原生耦合对照

本页保留 `single-write` 和诊断策略 `ssm-reference` 的历史对照。当前快速配置使用 `ssm-local`，对应的完整投影、归属核留出精度及八卡复跑见[核算子验证清单](all_core_operator_accuracy.zh.md#完整文本专家路由)。

完整宽度文本路由由归属核发送 10,240 B 的 BF16 激活，再由投影核各自返回 192 B 的 FP32 logits 分片。原生 SuperScalarModel（SSM）探针现在可从封存包读取这些 SRAM 复制描述符，在同一个原生 WSE_parallel 实例中推进组播、分片回传和核的 SRAM 请求。复制占用真实的源和目的端口。数据到达网络目的地后还要完成目标 SRAM 写入，消费运算等待数据可见。整个过程中，投影、拼接、打分、排序及权重归一化仍执行 PyPTO 生成的 BlockISA 指令。

第 0 层的八个投影核位于同一 die，归属核同时计算一个分片。第 4 层的八个投影核跨 die，归属核只负责发送、回收和评分。两组固定 K=5120、384 个候选专家、top-6、1.65 GHz 核、2 GHz 片上网络和相同的非零合成输入种子 1017。第 4 层还复用同一封存包与 ELF，将 SRAM 首响应延迟由 10 ns 改为 20 ns。所有原生用例检查 384 个 logits、前六名专家和归一化权重，并核对端口地址、线传字节、数据可见顺序及排空。

## 归属核成本

快速模型加入拼接、带偏置的 sqrt-softplus 和 top-6 归一化三个阶段。每个阶段保留两类成本。SRAM 数据和指令读取进入真实共享端口。窗口扣除端口服务后的控制开销用归属核的标量执行资源 SPE 表示，向量与标量的内部重叠合并在这个区间里。成本从同样具有 384 个候选专家的 K=256 原生样本取得，使用 10 和 20 ns 两组首响应。完整宽度样本独立验证时延。诊断性原生探针用到的同步门铃只在对照模式下计入。

快速计划在归属核预留 256 KiB，覆盖分片接收、拼接和排序。原生跨 die 用例的这些对齐后数据区合计 243,968 B。端口写入需要活跃预留，最后一项归一化完成后释放。启用该模型后，拆开的评分和 top-6 事件可在泳道图中追溯。

## 时延与流量

对照从激活源端首次读起，截止到归一化权重有效。每个子阶段在前一阶段的各自终点对齐计算相对误差。原生对齐重放使用相同的组播树、返回路径和有效字节数，并计入 SSM 当前缓存模型的重复写、探针同步请求和可执行文件的转换顺序。快速模型从这些规则推导释放时刻。

| 工况 | 投影结束 | 回传与拼接 | 评分 | Top-6 与归一化 | 完整路由 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 0 层，同 die，10 ns | −0.53% | +8.61% | −0.68% | +3.57% | +0.31% |
| 第 4 层，跨 die，10 ns | −0.21% | +5.74% | +1.47% | +3.52% | +0.56% |
| 第 4 层，跨 die，20 ns | −0.82% | +1.34% | +0.16% | +1.68% | −0.33% |

只对网络固定原生注入时刻时，三组的组播最后到达时刻均一致。分片回传的最后到达时刻分别相差 0、33 和 33 tick，一个 tick 为 1/66 ns。同 die 和跨 die 的原生与快速模型线传字节分别同为 95,424 B 和 376,768 B。网络对照保持原始注入间隔，完整路由对照根据各自的核和存储事件产生注入时刻。

`single-write` 对 BF16 展开结果按单次写入建模。与含重复写的 SSM 原始轨迹对比，三个完整路由窗口分别低估约 18.8%、18.6% 和 21.5%。`ssm-reference` 将观测到的缓存写回、诊断同步请求和核内转换顺序写入封存包。独立模拟时直接读取包中的事件依赖和流量。两种策略覆盖相同的逻辑工作负载，计入的物理 SRAM 服务各自遵循所选策略。

在同 die、10 ns 用例上，关闭原生系统事件记录后重跑同一 ELF。SSM 的宿主模拟用时 153.874 s，模型时间、数值、退休量和网络统计与记录版一致。按原生策略封存的快速窗口关闭轨迹输出，预热后 20 次调度用时的中位数为 0.410 ms。两边均从已加载工作负载开始计时。这一完整宽度路由窗口的宿主用时比约为 37.6 万倍。

## 八卡回归

B=8、初始上下文 127、三步、种子 1017，使用合成决策。两个封存包均执行完整 40 层和输出词表投影，覆盖 960 个归属核路由，产出 24 个 token 并排空事务。两包的决策、token 值、高带宽内存和网络流量一致。两者的逐核动态暂存峰值均为 7,876,352 B，低于 8,000,000 B 的暂存预留。

| 快速配置 | 三步累计模型时间 | 准备 | 包加载 | 宿主模拟 | 绘图 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `single-write` | 4204.181 ms | 3.03 s | 1.04 s | 22.32 s | 0.20 s |
| `ssm-reference` | 4346.126 ms | 3.03 s | 1.04 s | 22.27 s | 0.19 s |

参考策略比单写策略多计 7,551,790,080 B 的本地 SRAM 服务，累计预测时间增加 3.38%。参考策略封存包在独立进程重放后，模型摘要和时序轨迹逐字节一致。经过原生配对的是完整宽度路由窗口，整机同负载的端到端误差和宿主加速比仍待验收。

## 复现

下列命令从工作树根目录运行。耦合探针的编译和链接参数已保存为 `docs/gates/logs/wse8-router-push/commands.json`，包含所用的完整 SSM 和固定版本的 WSE_parallel 库。macOS 上对本地链接后的可执行文件用 `codesign --force --sign -` 签名。

```bash
D=../.wse-toolchains/wse8-decode
W=designs/wse_parallel
O=docs/gates/logs/wse8-router-push-repro
P=docs/gates/logs/wse8-router-push/wse_ssm_probe
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"
for L in 0 4; do
  "$PY" "$W/tests/full_router_pipeline.py" --ssm "$D/ssm" --model "$D/model" \
    --binary "$P" --tp 8 --hidden 5120 --push-router-layer "$L" --output "$O/layer$L"
done
mkdir -p "$O/layer4-20"
ln -s "$PWD/$O/layer4/bundle" "$O/layer4-20/bundle"
"$P" "$O/layer4-20/bundle" "$O/layer4-20/execution" 1320 1 9 event
mkdir -p "$O/quiet-layer0"
WSE_PROBE_DISABLE_SYSTEM_TRACE=1 \
  "$P" "$O/layer0/bundle" "$O/quiet-layer0/execution" 660 1 8 event
for POLICY in single-write ssm-reference; do
  "$PY" "$W/tools/run_decode.py" all --backend event-cost \
    --config "$W/configs/deepseek_v41_flash_1017_wse8_fast.yaml" \
    --batch-size 8 --context-len 127 --decode-steps 3 --seed 1017 \
    --value-mode synthetic --trace-level summary \
    --router-memory-policy "$POLICY" --output "$O/$POLICY"
done
"$PY" "$W/tests/router_push_accuracy.py" --root "$O" \
  --bundle "$O/single-write/bundle" --reference-bundle "$O/ssm-reference/bundle" \
  --quiet-layer0 "$O/quiet-layer0"
```
