# 快速核时延校准

2026-11-30。离散事件后端已接入 `ssm-single-pe-v1`。新导出的执行计划记录该核成本配置，已封存的旧计划沿用其原配置。计时仍由完成事件推进。每条计算事件用 `core_cost_basis` 标明采用的成本，运行摘要统计各类阶段的数量。

## 核内模型

SuperScalarModel（SSM）每个处理单元（PE）的 CUBE 矩阵执行粒度为 M16×N4。一次乘加微操作覆盖的 K 维在 FP32、BF16（Brain Floating Point）和 FP8 中分别为 8、16、32。模型按实际填充后的维度计算微操作数，再计算启动、连续发射、K 分组间隔和尾部。M16、M32 两种 CELL 寄存器布局的发射与写回分开建模。大矩阵按 M32、K128、N64 的上限拆分，遵循原生分块路径的 K 尾块切分和 N 填充。卡内张量并行（TP）按最慢输出分片累计所需 CUBE 块的时长。分片间执行重叠、部分和的向量累加及核外访存由各自的验证范围约束。

向量执行单元（VEC）按已识别的原生指令选成本。FP32 加法、乘法和指数的工作量随向量重复次数变化，行归约随列长变化。快路径同时给出占用发射窗口和输出可用时间。复合归一化、排序取前 K、量化，以及 FP4/FP8 打包权重计算仍沿用解析成本。打包专家的现有 SSM 实现走解包、反量化和 FP32 矩阵乘，单条 FP8 指令的系数只用于显式声明的原生 FP8 运算。各类范围记录在 `costmodel_coverage.json`。

## 10% 门槛

使用真实 PyPTO/BlockISA，固定 seed 1017、单 PE、1.65 GHz 核频率、10 ns 外部 SRAM（静态随机存储器）首包延迟和 SSM 周期调度。每个隔离算子都检查数值、指令退休和事务排空。计算区间内没有输入或结果地址的在途外部事务。取 14 个上一轮留出样本和 18 个未用于确定 M32 系数的新增形状。将每个形状交给实际离散事件调度器，并检查依赖屏障在算子完成时才启动。

| 用例 | SSM（核周期） | 原快速模型 | 校准后 |
|---|---:|---:|---:|
| FP32 矩阵乘 1×64×128 | 595 | 80 | 595 |
| FP32 矩阵乘 32×32×128 | 531 | 80 | 531 |
| BF16 矩阵乘 16×64×16 | 99 | 20 | 99 |
| FP32 逐元素乘 4×128 | 28 | 21 | 28 |
| FP32 行求和 4×256 | 288 | 42 | 298 |
| FP32 自然指数 1×512 | 75 | 21 | 76 |

32 个隔离用例逐项通过 10% 门槛。18 个矩阵乘的完成时延和发射跨度与参考一致。14 个向量用例最大时延误差为 3.47%，发射跨度最大误差为 5.88%。相同样本中旧模型的最大时延误差为 90.99%。独立验证与原始二进制和 trace 的关系见 `core_gate.json`。

另复跑 FP32 矩阵乘 M33×K261×N159。M、K、N 三个轴均跨 tile 且含尾块。原生 SSM 执行 24 个 CUBE 块，数值与参考完全一致，71,295 个请求与响应配对并排空。24 个 CUBE 块的核内区间合计 10,424 周期，批量模型得到 10,436 周期（+0.12%），24 个块逐个比较的最大误差为 2.90%。该对照只计 CUBE 块区间。原生程序中的外部传输、暂存复制和独立 VEC 部分和有各自的开销。

## 八卡 decode 复跑

使用同一份冻结计划、合成张量、seed 1017、8 卡、B=8、初始上下文 127、40 层和 3 步，每版预热一次，交错各测三次。单进程单宿主线程运行，宿主耗时包括模拟和摘要采集，排除加载、校验、写盘和渲染。

| 指标 | 原核成本 | SSM 校准核成本 |
|---|---:|---:|
| 预测模型时延 | 179.287 ms | 179.353 ms |
| 宿主仿真耗时中位数 | 21.304 s | 21.408 s |
| 有效事件数 | 1,129,883 | 1,129,883 |

两版各输出相同的 24 个 token，流量一致，均排空。新模型的 76,944 个核计算阶段中，6,216 个阶段使用 SSM 标定的 CUBE 块组合，其余 70,728 个阶段使用原解析模型。整机预测增加约 0.066 ms，宿主中位时间增加约 0.49%。

完整尺寸计划中的专家和复合向量算子还有解析阶段。10% 门槛适用于本报告的原生核窗口，整层和八卡端到端精度仍需相同程序与分片的 SSM 配对验证。

## 复现

在 `pyCircuit-wse-parallel` 根目录，使用锁定依赖中的 PyPTO 和完整 SSM 构建。主核用例的 ELF、中间表示、置入数据和原生 trace 位于 `docs/gates/logs/wse8-core-calibrated/new-holdout/`。原精度报告保留了 [前一轮基线与工具链](fast_core_accuracy.zh.md)。

```bash
DEP=../.wse-toolchains/wse8-decode
PY="$DEP/venv/bin/python"
SSM="$DEP/ssm"
BIN="$SSM/bin/wse_ssm_probe_cost_event_v1"
export PYTHONPATH="$DEP/pypto/python"
OUT=docs/gates/logs/wse8-core-calibrated
TEST=designs/wse_parallel/tests/fast_core_accuracy.py
"$PY" "$TEST" --ssm "$SSM" --binary "$BIN" --output "$OUT/old-holdout" --holdout
"$PY" "$TEST" --ssm "$SSM" --binary "$BIN" --output "$OUT/new-holdout" --independent
"$PY" designs/wse_parallel/tests/validate_core_costs.py \
  --holdout "$OUT/old-holdout/raw_comparison.json" \
  --independent "$OUT/new-holdout/raw_comparison.json" \
  --tiled-reference "$OUT/tiled-reference" --output "$OUT/core_gate.json"
```

重跑跨 tile 原生参考时，先创建 `"$OUT/tiled-reference"`，再把 `docs/gates/logs/wse8-layer-20261129/tiled-matmul-v1/bundle` 传给同一个 SSM 二进制，后续参数依次为 `"$OUT/tiled-reference/execution" 660 0 1 cycle`。设 `GFSIM_CORE_TRACE_PREFIX="$OUT/tiled-reference/ssm"`、`GFSIM_CORE_TRACE_IDS=0`、`GFSIM_CORE_TRACE_WINDOW=0:1300000`。完整原生 trace 较大，作为运行产物保留。若只复跑 32 个隔离用例，可以省略 `--tiled-reference`。

八卡复跑使用封存的 `outputs/wse8-event-cost/full/bundle`。复跑脚本 `docs/gates/logs/wse8-core-calibrated/compare_decode.py` 只切换核成本配置，载入后复用同一计划。新计划可用已有入口重跑，例如

```bash
"$PY" designs/wse_parallel/tools/run_decode.py all \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8.yaml \
  --backend event-cost --fidelity fast --value-mode synthetic \
  --batch-size 8 --context-len 127 --decode-steps 3 --seed 1017 \
  --trace-level summary --output outputs/wse8-core-calibrated
```
