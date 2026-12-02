# 核内宿主测速：全配置程序组合

本轮测量覆盖 B=1 单步和 B=8 三步 decode 的核内配置并集：294 个阶段配置、141 个复合配置。将具有相同原生程序和输入的重复项合并后，共执行 99 个完整原生程序。阶段及复合配置的精度结果见 [连续核路径验证](continuous_core_accuracy.zh.md)；99 个程序已全部运行并通过原始产物审计。完整组合的核回调耗时为 4,945.431346 s，快速事件模型为 0.024172993 s，相除得到 **204,584.98 倍**，通过本组合的 100 倍目标。

这里的“程序组合”指每个不同的完整程序执行一次。它覆盖本次封存 B1/B8 清单中的全部局部配置，但没有按 40 层 decode 中的实际重复次数执行每次物理核调用。两种范围的区别保留在机器可读报告的 `scope` 和 `full_decode_multiplicity_speedup` 中。

## 怎样保证比较的是同一份工作

`tests/core_host_portfolio.py prepare` 从已封存的精度清单提取形状、存储类型、分块和 SRAM 事务，再构造独立事件计划。准备阶段逐项核对重建计划的预测 ticks 与原精度样本完全一致；缺少成员配置或完整复合程序时直接报错。1 tick 为 1/66 ns，核周期为 40 ticks。

FP4/FP8 投影保留解包、反量化、矩阵计算和收尾；在线 attention 保留完整递推；router 分别执行完整 panel 和 owner 程序。mHC 包含 24 个系数计算核、owner RMS 和连续 Sinkhorn，Sinkhorn 指令预取计入 RMS 对照边界。Engram 的 5/6 个 panel 在一个原生核实例上连续执行，保留不同 panel 的缓存状态和输出。

每次原生运行复用对应的 ELF、非零输入、种子和配置。完成后核对完整 summary 以及核配置哈希，包括数值结果、退休指令与块、事务数量、模型时间和排空状态。测速使用已建立的输入对照 seed=1059、SRAM 首响应 660 ticks（10 ns）；Engram 哈希的同一参数字段名为 `local_sram_first_ticks`。各程序自己的最大周期上限和启动配置保持原样。

整组结束后，`audit` 命令在计时区间外重新校验原生输入清单的所有文件、每个保存的数值输出、每核 Work/Xfer 次数以及宿主计时原始记录，并重新计算覆盖率和整体倍率。任一程序缺失或结果不一致时，审计直接失败，不生成通过记录。

## 计时区间

原生侧通过 `WSE_PROBE_HOST_BY_OP=1` 记录每个核在每个活动操作中的 Work/Xfer 回调耗时，使用宿主单调时钟。SoC Xfer、整个仿真循环、完整子进程用时分别保存。操作 0 表示启动、操作间等待和退出，不计入核程序比较；mHC 的操作 25 是测试适配器的 gather，实现中也单列排除。

快速侧计时包含同一程序的全部计算事件和本地 SRAM 服务事件，包括事件队列推进、依赖释放与资源管理。准备、文件解析、渲染以及功能决策 oracle 不在计时区间内。快速侧运行的是时序模型，不在计时循环里重新执行每条算术指令。功能输出由先前的原生对照和独立功能闭环验证。

原生侧仍逐周期执行真实 SSM，开启的是宿主测量，并未跳过核周期。原生核心库及适配器使用 Clang 22.1.8、`-O2`；所链接的完整 SSM/WSE 库哈希保存在 `provenance.json`。快速侧使用 Python 3.14.7；原生探针与 Python 均为 arm64。根 provenance 中早期平台字符串与实际 summary 不一致，`host-platform-audit.json` 保留差异及二进制检查，报告采用实际测量平台。两侧均关闭系统 trace 输出，所有原生程序串行运行，避免多个 SSM 进程互相争抢 CPU。

首轮为原生程序各执行一次；快速侧每个程序先预热一次，再执行 100 次，以整批宿主时间除以次数。该轮提供完整配置组合的一次实测，不提供多轮稳定性置信区间。默认入口支持原生三次测量；更改次数时使用新输出目录，保留旧样本。

整体倍率采用原生核回调耗时之和除以对应快速事件模型耗时之和，不对单项倍率取平均。本轮全部 99 项均已纳入求和；294 个阶段配置、141 个复合配置都有对应完整原生程序。`corpus/timing.csv` 保留每项耗时及倍率，`audit.json` 核对了输入文件、保存的数值输出、核配置、退休统计及每拍 Work/Xfer 计数。

本轮测量使用的 50 个运行时源码文件已按 `run_provenance.json` 的哈希冻结在
`frozen-runtime-v17/fast_runtime/`，后续代码驻留实现使用当前源码，两者分别保留。
`verify-model` 已在当前源码上重放全部 99 个局部计划，预测 ticks 与封存值一致；
这一检查验证的是局部时序结果，宿主测速仍归属实际测量时的源码版本。

## 计时改动的独立验证

`tests/core_host_profile_contract.py` 使用相同 BF16 N32 shared SwiGLU、seed=1059、10 ns SRAM 响应，分别运行旧程序、新程序关闭计时、新程序开启计时。三种情况的结果、退休统计、模型时间以及原始有序事件逐字节一致。开启计时时，各核的 Work/Xfer 计数与实际周期数一致。

这项短测试曾与一个正式样本时间区间重合；受影响样本的 ID 和时间记录在 `concurrent-contract-exclusions.json`，该样本已在完整组合结束后单独重测，旧数据保留在 `excluded-interference/`，最终总量采用重测值。初始测量脚本遗漏每项的 portfolio 哈希字段；在核对冻结源码、可执行文件和根清单后补入，迁移前后文件哈希保存在 `portfolio-binding-migration.json`，实测时间未改写。

## 重跑

以下命令使用本工作区已封存的输入和完整原生程序，准备与测量分别启动。`--samples 1` 与本轮条件一致；使用默认三次测量时另选输出目录。编译和链接的准确命令保存在本轮输出根目录的 `commands.json`，原生二进制及其依赖哈希见 `provenance.json`。

```bash
D="$(cd ../.wse-toolchains/wse8-decode && pwd)"
W=designs/wse_parallel
R=docs/gates/logs/wse8-core-composites-native
H=docs/gates/logs/wse8-core-host-portfolio
O=outputs/wse8-core-host
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"
"$D/venv/bin/python" "$W/tests/core_host_portfolio.py" prepare \
  --bundle "$R/continuous-final/b1-final/bundle" \
  --inventory "$R/continuous-paired/inventory-b1/operator_inventory.json" \
  --inventory "$R/continuous-paired/inventory-b8/operator_inventory.json" \
  --output "$O"
PYTHONPATH="$H/frozen-runtime-v17:$PYTHONPATH" \
"$D/venv/bin/python" "$W/tests/core_host_portfolio.py" run \
  --binary "$H/wse_ssm_probe" --output "$O" \
  --samples 1 --fast-repeats 100
"$D/venv/bin/python" "$W/tests/core_host_portfolio.py" audit --output "$O"
```

本轮产物在 `docs/gates/logs/wse8-core-host-portfolio/`。`corpus/portfolio.json` 保存完整配对计划；各程序子目录保存命令、原生日志、统计、逐操作宿主计时和快速侧样本。只有全部程序通过后才生成 `corpus/summary.json`。精度报告及原生参考档案保持原样。

## 结果的适用范围

这一倍率衡量相同完整核程序的时序求解成本。快速模型用已对照的服务区间和依赖事件代替逐指令执行；数值运算由原生参考和功能闭环另行验证，所以该倍率不是相同算术计算的算法加速比。它也不包含整机 NoC/HBM 争用、准备和绘图。40 层 decode 的实际调用重复次数未按 SSM 全量重跑，`full_decode_multiplicity_speedup` 保留为 null。

原生每项只有一次测量，日常开发期间的普通宿主活动没有全部隔离；明确发生重叠的原生测试样本已排除重测。本次测得的配置组合倍率远高于 100 倍目标，数值的末位不具有多轮统计精度。正式发布稳定倍率前，应按同一命令在空闲主机重复采样。
