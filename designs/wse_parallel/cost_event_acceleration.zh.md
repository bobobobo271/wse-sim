# 单层联合仿真的整核等待事件化

2026-11-30，在同一个八卡缩小尺寸单层输入上，新增 `cost-event` 模式将宿主仿真循环从 **313.927 秒降至 70.232 / 71.615 秒，实测加速 4.47 / 4.38 倍**。逐拍对照和两个候选样本使用同一个新二进制。全层模型时间及 9,181 个操作的完成时刻相同，11,073 个输出及观测文件逐字节相同。

本轮完成的是**依赖等待期间的整核休眠**。活跃算子的数值运算和执行时序仍来自 SuperScalarModel（SSM）；WSE 保留持久网络、有限缓冲、争用和实际服务完成事件。CUBE 矩阵执行单元尚未改成 tile 级耗时模型。这一结果覆盖下述单层诊断 case，完整尺寸 40 层多步验收仍未完成。

## 为什么这次有明显收益

上一轮主要减少 SoC（片上系统）的空推进。两段实际进程采样中，174/175 和 448/452 个样本位于核 Work/Xfer 调用路径。该单层的 16 个核累计执行了 15,054,874 个周期，即约 3,011 万次 Work/Xfer 调用。核在等待另一个核完成前置算子时，仍在反复推进内部流水线。这是本轮先处理的开销。

现在，软件启动协议中的等待 doorbell（核向系统提交的启动通知）若确实进入依赖等待，并且是该核唯一未完成的外部事务，协调器便停止调用这个核的 Work/Xfer。它保存核实例和架构状态，其他核和网络照常推进。生产者完成后，等待事务继续经过真实 WSE 服务；响应到达后，该核在下一个核边沿恢复。

这一等待的 cost model（耗时模型）由事件共同确定：

`恢复边沿 = 响应可见之后的下一个 core edge`

响应时刻包含前置算子的完成时间、资源排队和实际网络服务，不预录固定 kernel 时长。在本 case 中，47 段休眠累计跨过 **12,153,712 个核周期**，实际推进量下降 **80.73%**。物理模型时间仍完整经过这些区间。

| 同一二进制、同一输入 | cycle 对照 | cost-event 首次 | cost-event 统一入口复跑 |
|---|---:|---:|---:|
| 宿主仿真循环时间 | 313.927 s | 70.232 s | 71.615 s |
| 相对 cycle 加速 | 1× | 4.470× | 4.384× |
| 核累计实际推进周期 | 15,054,874 | 2,901,162 | 2,901,162 |
| SoC Xfer 次数 | 1,731,864 | 267,877 | 267,877 |
| 全层物理时间 | 57,151,520 ticks | 相同 | 相同 |

1 tick = 1/66 ns；core 周期为 40 ticks，NoC（片上网络）周期为 33 ticks。57,151,520 ticks 对应 0.865932 ms。以上宿主时间只包含 native 仿真循环；统一入口复跑的整个 native 进程用时为 73.176 秒，另含初始化、装载和末尾输出。导出及构建不在此计时中。

## 测试条件和正确性边界

冻结输入为 `source-e384-mhc-fixed-v1/bundle`：B=1、初始 context_len=127、position=127、层号2、hidden/intermediate=32、384 routed experts、top-6、seed=1017。采用八卡专家分片（EP8），每卡两个核做张量分片（TP2），实际实例化16个核。网络仍包含32个die、1,280个router。程序覆盖这一层的 attention、mHC、MoE、共享专家及 KV 更新；第2层本身不是 Engram 层。dtype 为声明过的 mixed diagnostic，SWA 使用 packed FP8/E8M0，routed expert 使用 packed FP4。该测试不代表目标模型的完整尺寸。

计时顺序为首次候选、逐拍对照、统一入口候选复跑；不做预热。三个样本固定 ELF、数据、SSM 配置、首包延迟660 ticks、workers=0、全部系统事件及张量输出。运行期间没有并行构建或其他性能测试，原有长任务保持暂停。宿主频率没有锁定；目前是一个对照样本、两个候选样本，4.38–4.47倍是这次实测范围。

验证器逐条检查生产者先完成再释放消费者、时间单调、事务身份、有限队列、资源服务、数据可见和排空；额外把每段休眠与真实等待/响应配对。两种模式均退休459,321条指令、89,713个块，93,912笔请求全部返回；输出及所有观测文件相同。按核、地址、大小及读写方向统计的请求数量也完全相同。逐操作的完成时间误差均为0。测试的层总时长相对误差门限事先设为1%，它是本 case 的验收条件，不是其他输入上的精度保证。

底层请求 trace 存在差异。休眠会冻结取指预取和内部仲裁相位，恢复后独立请求的先后及事务序号可能改变。187,824条请求/响应记录中，187,304条在事务身份及元数据上能直接对齐；其中108条时间改变，最大2,080 ticks（约31.52 ns）。其余520条记录因请求序列变化不能按原事务序号直接对齐，样例保存在 `transaction-difference-examples.json`。因此该模式标记为近似事件模型；保证的是已验证的数据、控制和资源依赖顺序，不要求无依赖事件沿用逐拍模式的全部排列。

核的原生 cycle 计数只计实际执行过的边沿，休眠时间单列于 `*.sleep.jsonl` 和 `*.scheduler.json`。物理时间取 `*.summary.json` 的 `model_ticks`。核内逐周期 PMU（性能计数）和原生核泳道尚未补偿休眠时间，因此 `cost-event` 拒绝同时启用 `GFSIM_CORE_TRACE_PREFIX`；系统事件始终使用统一物理时间。

另外固定 cost-event、输入和延迟，将 WSE workers 从0改为4：原始系统事件文件、输出及模型时间完全一致。workers控制WSE宿主执行器，不表示16个SSM核并行运行。workers=4这次仿真循环为116.886秒；该运行用于确定性检查，期间有文档及验证工作，不作为受控的线程加速测试。当前重跑速度实验仍建议workers=0。

## 外部延迟敏感性

固定相同二进制、输入、workers=0 和 cost-event，只把 SRAM 首包延迟从660改为1,320 ticks：模型时间从57,151,520增至90,409,960 ticks，即 **0.865932 → 1.369848 ms，增加58.19%**。累计跳过的等待周期增至19,640,493；输出相同，事务与依赖验证通过。该实验验证等待仍随外部服务变化。1,320 ticks 条件下未运行新的 cycle 对照，不据此给出该条件的近似误差。

## TileSim 参考和后续组件

用户指定的 GitHub 页面及连接器读取返回404；实际阅读了本地 `/Users/bo/Desktop/work/tilesim`，其 origin 为 `git@github.com:tilesim/tilesim.git`，提交为 `0eb85b22d98e0ad32b51bea3869aed95e0407f10`。参考文件及哈希保存在本轮 `provenance.json`。

`copy_overlap.py` 用依赖就绪和资源可用时间安排服务；`cube.py` 把 shape/dtype 转成分块工作量，并另计启动和尾部。这里借用这种组织方式，没有把 Ascend 的周期常量移植到 WSE。后续 CUBE 耗时模型应包含分块向上取整、启动/排空、K方向累加依赖、发射间隔以及写回反压；简单的 M/16×K/16×N/16 只能作为特定配置下的理想工作量项。

当前已实现优先级最高的依赖等待休眠。下一步应在剩余活跃核时间中区分 CUBE/TLSU 等待与数值计算成本，再处理执行单元的到期事件。NoC 空周期已能跳过；有流量时仍保留逐 flit 服务，以维持 credit、Calendar 和竞争。若合并连续 flit，需要在新到达、credit返回、仲裁或时隙切换前结束区间。以上 CUBE tile 聚合和 NoC 连续服务合并均属于后续实现范围。

## 复现和证据

在工作区执行以下已验证的统一入口命令，输出目录需为新目录：

```bash
cd /Users/bo/Documents/ChatGPT/Pycircuit/pyCircuit-wse-parallel
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tools/run_decode.py simulate \
  --scope layer2-ep8-mixed \
  --bundle docs/gates/logs/wse8-layer-20261129/source-e384-mhc-fixed-v1/bundle \
  --simulator-binary ../.wse-toolchains/wse8-decode/ssm/bin/wse_ssm_probe_cost_event_v1 \
  --scheduler cost-event --workers 0 \
  --batch-size 1 --context-len 127 --decode-steps 1 --seed 1017 \
  --output outputs/cost-event-layer
```

新加入的 `tests/cost_event.py` 支持同二进制 cycle/cost-event 顺序对照：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tests/cost_event.py \
  --binary ../.wse-toolchains/wse8-decode/ssm/bin/wse_ssm_probe_cost_event_v1 \
  --bundle docs/gates/logs/wse8-layer-20261129/source-e384-mhc-fixed-v1/bundle \
  --cores 16 --workers 0 --latency 660 \
  --output outputs/cost-event-pair
```

本轮实际采用 native 首次运行、native cycle 对照、统一入口复跑，再调用该脚本的 `compare()` 验证函数；上面的顺序对照命令是同一测试的自动化入口。本轮未另外重复执行整条配对命令。

证据目录为 `docs/gates/logs/wse8-cost-event-20261130/`。`comparison.json`、`repeat-comparison.json` 保存精度和宿主时间；`control.*`、`layer.*` 保存首次运行；`repeat-cli/` 保存统一入口结果及命令记录；`latency1320/` 保存延迟对照；`workers4/` 保存线程确定性对照；`*.verification.json` 保存因果、服务和字节检查。二进制及其 `.build.json` 保存于固定SSM树的 `bin/`，后者记录编译命令、完整链接归档及源文件哈希。受影响Python文件通过Black/Ruff检查，`mkdocs build --strict`通过。

本轮修改：`cosim/probe.cpp`、`cosim/cost_event.md`、`tests/cost_event.py`、`tools/run_decode.py`、本报告及相关入口文档。SSM库及固定GFSIM源码本轮没有修改。pyCircuit分支为 `codex/wse8-decode`，本轮未推送、发布或合并。
