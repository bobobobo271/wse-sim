# 路由 BF16 转换的精度对照

完整宽度路由将 BF16 激活和常驻权重转为 FP32，再执行投影。每个参与核处理 5,120 个激活元素和一个 5,120 × 48 的权重面板。快速模型分别记录 SRAM 读取、搬运控制、向量转换和 SRAM 写入。投影读取等待两份转换结果写完。SRAM 请求按 128 B 计量，调度时合并成有明确起止时刻的服务区间。

## 原生对照方法

测试从 PyPTO 的 `tensor.cast` 生成真实 BlockISA ELF，在 SuperScalarModel（SSM）与 WSE_parallel 耦合仿真中运行。每核运行一个独立转换，输入为种子 1017 生成的有符号 BF16 值。输出与独立 FP32 参考逐字节比较，并检查指令、块退休及事务排空。核频率 1.65 GHz，片上网络（NoC）频率 2 GHz，系统时间单位为 1/66 ns。每组延迟对照复用同一 ELF、数据和映射，只修改 SRAM 首响应延迟。

计时从首个操作数数据请求开始，到末次结果写入 SRAM 完成为止。SRAM 统计只筛选操作数和结果地址。取指若与数据窗口重叠，其开销反映在残差中。SSM 原生追踪给出向量转换指令 `TCVT` 的占用周期，WSE 原生事件给出 SRAM 端口服务区间。窗口减去两者得到搬运控制残差。拟合只用 256、1024、2048、4096 元素在 10 和 20 ns 下的 8 组观测。模型每块最多 4096 个元素，按 256 元素对齐。向量耗时为每块 12 核周期加每 32 个对齐元素 1 周期。搬运控制耗时为每个对齐元素 13 tick 加每块 1177 tick，再取整到核周期。

## 留出结果

带符号误差用（预测时延 / 原生时延）− 1 计算。八核组的时延从最早请求到最晚结果写入，八个本地 SRAM 端口并行工作。

| 对照负载 | SRAM 首响应延迟 | 组数 | 数据窗口时延误差 |
| --- | --- | ---: | ---: |
| 单核 3840、4352、5001、5120 元素 | 10、20 ns | 8 | −1.28% 至 +5.71% |
| 八核，每核 5120 元素 | 5、10、20、40 ns | 4 | −1.53% 至 +2.64% |
| 单核 8192 元素，含原生重复写诊断 | 10、20 ns | 2 | +1.45% 至 +3.69% |
| 单核 5120 × 48 权重面板，含原生重复写诊断 | 10、20 ns | 2 | +0.99% 至 +1.71% |

5120 元素的原生向量转换为 184 核周期，完整权重面板为 8400 核周期，快速模型逐项一致。八核激活在默认 10 ns 下，原生数据窗口为 240,419 tick，预测为 242,616 tick，相差 +0.91%。首响应延迟加到 40 ns 后，误差为 −1.53%。

### 权重面板的重复写

原生适配器写穿后仍保留部分脏行，随后淘汰时再次向同一地址写入。8192 元素对照只打开缓存诊断，64 条原生淘汰记录的地址和重复写地址逐一匹配，净增 8192 B，且原生执行摘要一致。完整面板每核逻辑读取 491,520 B，逻辑写入 983,040 B，原生另写了 958,464 B。对照表中的完整面板时延将这些重复写计入同一流量账本。快速 decode 使用一份结果写入，完整面板在原生单写条件下的时间仍需独立对照。

## 完整尺寸八卡

运行使用八卡、批量 8、初始有效上下文 127、种子 1017、完整 40 层与输出词表投影。合成决策用于闭合时序重放。后端仍按组件和批量服务区间推进。三步结束后共得到 24 个输出 token，事务排空。三步累计预测时延由 4,235.298 ms 变为 4,251.109 ms（+0.37%）。新运行准备、封存包加载、模拟和绘图分别耗时 2.93、1.00、20.78、0.19 s。

单步对照重新封存两份计划，只切换 `router_cast_service`。同一进程交替运行，每种模式预热一次、计时三次，宿主计时包含调度和摘要轨迹收集。模拟宿主时间中位数为 6.94 s 和 6.92 s。单步预测时延由 1,570.07 ms 变为 1,499.58 ms（−4.49%）。两版的决策文件一致，输出 token 值和共有流量计数保持一致。

这组证据覆盖本地转换阶段及其对生产调度的影响。同核上激活与权重搬运重叠的细粒度时序、带跨核组播的完整路由窗口，以及全形状 decode 的同负载端到端精度和宿主加速比仍需原生配对。

## 复现

从工作树根目录运行。原始原生数据、评分、绑定的软件版本及哈希位于 `docs/gates/logs/wse8-router-cast/`。

```bash
D=../.wse-toolchains/wse8-decode
W=designs/wse_parallel
O=docs/gates/logs/wse8-router-cast-repro
B=docs/gates/logs/wse8-target-shards/compact/wse_ssm_probe
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"
"$PY" "$W/tests/router_cast_fixture.py" --ssm "$D/ssm" --binary "$B" \
  --cores 8 --lengths 256 1024 2048 4096 3840 4352 5001 5120 \
  --latency 660 1320 --output "$O/independent8"
"$PY" "$W/tests/router_cast_fixture.py" --ssm "$D/ssm" --binary "$B" \
  --cores 8 --latency 330 660 1320 2640 --output "$O/tp8-final"
"$PY" "$W/tests/router_cast_fixture.py" --ssm "$D/ssm" --binary "$B" \
  --lengths 245760 --latency 660 1320 --output "$O/panel"
"$PY" "$W/tests/router_cast_fixture.py" --ssm "$D/ssm" --binary "$B" \
  --lengths 8192 --latency 660 1320 --output "$O/k8192"
mkdir -p "$O/eviction-control"
SL2_VIZ_TRACE="$PWD/$O/eviction-control/sl2.ndjson" "$B" \
  "$O/k8192/bundle" "$O/eviction-control/execution" 660 1 1 cycle
"$PY" "$W/tests/router_cast_accuracy.py" --root "$O"
"$PY" "$W/tools/run_decode.py" all --backend event-cost \
  --config "$W/configs/deepseek_v41_flash_1017_wse8_fast.yaml" \
  --batch-size 8 --context-len 127 --decode-steps 3 --seed 1017 \
  --value-mode synthetic --trace-level summary --output "$O/b8s3"
```
