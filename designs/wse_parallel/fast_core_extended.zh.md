# 核精度扩展验证

2026-11-30。本轮增加 14 个主对照及 3 个 SRAM 延迟对照。SuperScalarModel（SSM）输出均通过数值检查，指令和指令块正常退休，访存事务全部排空。主要覆盖 FP4/FP8 打包专家投影、分块稀疏 attention 及 1、2、4 核张量并行（TP）。保持事件成本模型系数不变。

## 测量边界

条件为 seed 1017、1.65 GHz 核频率、每核一个处理单元（PE）、10 ns 外部静态随机存储器（SRAM）首包延迟。原生端使用真实 PyPTO 程序、BlockISA 可执行镜像和 SSM 的 cycle 调度器。专家投影和 attention 用一路活跃核，另七路只运行启动与退出代码。TP 用例每路均执行一个独立输出分片。原生 trace 以核周期记录，40 个系统 tick 等于一个核周期。

- 核内比较使用 CUBE 矩阵执行单元和 VEC 向量执行单元的块驻留区间。对同一物理时轴上的重叠区间取并集。区间包括执行单元内部流水和等待，按程序计数器关联到 PyPTO 中间表示。单独保留单位块、首块开始到末块完成、以及从原生门控释放到结果提交的三个口径。
- 完整原生程序还执行了取指、搬运、同步和地址变换。复合窗口对照比较当前执行计划分配的核成本与实际 lowering 所需的核内区间，差额也反映两种实现的成本口径。把原生分片开算时刻作为输入的重放只用来隔离就绪偏差。
- 对照误差为 `(模型时延 − 原生时延) / 原生时延`。10% 判据按用例和计时边界独立记录。

## 打包专家投影

固定 M=1、输出 N=64，把输入 K 从 64 增至 128。激活使用 FP8、每 32 元素一个 scale。FP4 权重在每行 K 方向按 32 元素分组，FP8 权重使用 32×32 分组。四次均执行外部真实打包存储读取、激活量化、权重解包和反量化，结果以 BF16 舍入，与独立参考逐位一致。

| 权重及 K | 模型激活量化 + 矩阵乘 | 原生核块区间并集 | 当前成本与实际 lowering 的差额 |
|---|---:|---:|---:|
| FP4，64 | 29 周期 | 4,200 周期 | −99.31% |
| FP4，128 | 37 周期 | 4,382 周期 | −99.16% |
| FP8，64 | 31 周期 | 1,809 周期 | −98.29% |
| FP8，128 | 41 周期 | 3,093 周期 | −98.67% |

四个投影在 SSM 内都降为 FP32 矩阵指令。K=64 的两条矩阵指令都是 339 周期，K=128 都是 627 周期。使用实际 FP32 形状调用已校准的矩阵块成本，四项均与 SSM 一致。仅把矩阵指令改为 FP32 仍会遗漏激活量化和权重展开。以 FP4、K=64 为例，核内能追溯到激活量化 1,100 周期、权重量化尺度解码及重排 2,721 周期、矩阵指令 339 周期和输出转换 40 周期。

两种 K=64 投影还各复跑了 20 ns SRAM。FP4 从原生门控释放到最终结果提交的区间由约 120,056 增至 188,907 核周期，FP8 由约 85,941 增至 140,218 核周期。同一 ELF 和相同事务数的对照说明，原生实现的完整时延还随外部存储服务变化。

## 稀疏 attention

固定 2 个头、head dimension 32，只有已选中的 KV 长度变化，为 64、65 和 129。三组分别经过一个 64 元素块、一个满块加一个尾块，以及两个满块加一个尾块。输入 Q/KV 的存储类型为 BF16，SSM 按实际生成的 FP32 矩阵指令执行，输出按 BF16 与独立在线 softmax 参考逐位核对。

| KV 长度 | 模型 scores + softmax + values | 原生核块区间并集 | 差额 |
|---|---:|---:|---:|
| 64 | 288 周期 | 1,035 周期 | −72.17% |
| 65 | 438 周期 | 1,430 周期 | −69.37% |
| 129 | 745 周期 | 2,326 周期 | −67.97% |

按实际 lowering 的 FP32 形状逐块对照，12 个矩阵块的最大误差为 2.90%。从 KV 长度 64 到 65，原生增加了一组带尾块的 scores、softmax 更新和 values。仅 scores 之后到 values 之前的向量区间，就从 385 增至 599 周期。将 KV=65 的 SRAM 首包延迟从 10 ns 增至 20 ns，原生释放至结果提交区间由约 28,150 增至 44,278 核周期，事务数保持一致。

## 多核输出分片

固定 BF16 输入、FP32 结果、M=16、K=32。每个原生核持有相同的左矩阵和各自的列分片。拼接输出后，与单独生成的完整 FP64 矩阵乘参考逐位核对。基线每个分片使用各自的 SRAM 端口。N=64 的分片等宽，N=70 按 16 列对齐分片并保留尾列。额外对照只将 N=64 四个独立权重分片搬到 router 0 的同一 SRAM 端口，分片形状和其余 placement 保持一致。

| N | 核数 | 权重端口 | 批量模型 | 原生最慢单块 | 原生首块到末块 | 首末跨度偏差 |
|---:|---:|---|---:|---:|---:|---:|
| 64 | 1 | 本地 | 123 | 123 | 123 | 0% |
| 64 | 2 | 独立 | 91 | 91 | 91 | 0% |
| 64 | 4 | 独立 | 75 | 75 | 75 | 0% |
| 70 | 1 | 本地 | 187 | 187 | 187 | 0% |
| 70 | 2 | 独立 | 123 | 123 | 461 | −73.32% |
| 70 | 4 | 独立 | 91 | 91 | 346 | −73.70% |
| 64 | 4 | 共享 | 75 | 75 | 150 | −50.00% |

表中时间单位为核周期。七组的最慢单块都与批量模型吻合。N=70、两核的分片为 48 和 22 列，两核最后一笔权重响应相差 294 周期。加上不同的核内调入和发射准备后，开始计算的时刻相差 338 周期。N=64 四核共享权重端口时，单分片仍为 75 周期，所有分片的 CUBE 窗口扩大到 150 周期。最大权重请求排队从 4,719 增至 20,988 系统 tick。绝对数据响应、计算开始及结果提交都可单独追溯。给快速调度器显式传入原生开算时刻，七个用例均复现首块开始到末块完成的跨度。将共享端口用例的原生网络 workers 设为 0、1、2、4，原始事务记录、输出二进制、指令退休数及模型时间均一致。

因此，这批测试把原先的 10% 证据扩展到了实际复合算子中的 FP32 矩阵块，以及多核 TP 中的单块时延。当前计划的打包权重展开、在线 softmax 及分片独立就绪仍有明确的时延缺口。其对八卡完整 decode 的影响要在保留同一 lowering、放置和外部资源竞争的配对运行中评估。八卡 100× 宿主速度目标也需要这样的相同工作量参考。

## 复现

在仓库根目录从固定依赖构建 SSM 二进制，PyPTO 配置与 [上一轮核成本验证](fast_core_calibration.zh.md) 相同。运行条件与输入、输出文件哈希另存 `docs/gates/logs/wse8-core-extended/provenance.json`。以下命令生成新用例，第二轮记录 CUBE/VEC 原生 trace。

```bash
D=../.wse-toolchains/wse8-decode
PY="$D/venv/bin/python"
SSM="$D/ssm"
BIN="$SSM/bin/wse_ssm_probe_cost_event_v1"
export PYTHONPATH="$D/pypto/python"
T=designs/wse_parallel/tests
O=docs/gates/logs/wse8-core-extended
for k in 64 128; do
  for dtype in FP4 FP8E4M3FN; do
    "$PY" "$T/quant_linear_pipeline.py" --ssm "$SSM" --binary "$BIN" \
      --input-features "$k" --output-features 64 --kind "$dtype" \
      --output "$O/linear-$dtype-k$k-n64"
  done
done
for s in 64 65 129; do
  "$PY" "$T/sparse_attention_pipeline.py" --ssm "$SSM" --binary "$BIN" \
    --rows "$s" --output "$O/attention-s$s"
done
for case in "$O"/linear-*/ "$O"/attention-*/; do
  limit=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cores"][0]["cycles"] + 1)' \
    "$case/execution.summary.json")
  mkdir -p "$case/trace"
  GFSIM_CORE_TRACE_PREFIX="$case/trace/ssm" GFSIM_CORE_TRACE_IDS=0 \
    GFSIM_CORE_TRACE_WINDOW="0:$limit" \
    "$BIN" "$case/bundle" "$case/trace/execution" 660 1 8 cycle
done
for case in "$O"/linear-*-k64-n64 "$O"/attention-s65; do
  mkdir -p "$case/sram20"
  "$BIN" "$case/bundle" "$case/sram20/execution" 1320 1 8 cycle
done
"$PY" "$T/extend_core_accuracy.py" --ssm "$SSM" --binary "$BIN" --output "$O"
```

分析可用 `--section composite` 与 `--section tp` 分开运行。共享端口的确定性复跑命令为 `"$BIN" "$O/tp-n64-c4-shared/bundle" OUTPUT_PREFIX 660 WORKERS 4 cycle`，依次将 `WORKERS` 设为 0、1、2、4，并比较各次的事务日志和输出文件。

原始对照分为 `composite_accuracy.json` 和 `tp_accuracy.json`。每个复合用例的 `trace/core_blocks.json` 保存关联到 PyPTO 操作的原生 CUBE/VEC 区间，`execution.events.jsonl` 保存了外部事务和门控事件。
