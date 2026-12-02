# 事件推进加速：前三项实施和实测

后续进展见 [整核等待事件化](cost_event_acceleration.zh.md)：已新增可选 `cost-event` 模式，下文保留前三项优化实施时的条件和结果。

本轮按“改一个组件 → 校验等价 → 测宿主时间 → 再改下一个”完成了三项：WSE 服务到期唤醒、SSM 私有 VEC 延迟队列、SSM 共享执行延迟队列。VEC 是向量执行单元；SSM 指 SuperScalarModel。

**两种延迟队列的组件开销下降了，但联合 attention case 尚未测得稳定的整体加速。** WSE 事件模式保留为可选项。整核休眠、CUBE 多阶段事件化仍未实现；原有大 decode 和导出任务保持暂停。本文属于宿主仿真性能实验，不增加完整 40 层 decode 验收结论。

## 改动及边界

1. **WSE 到期唤醒。** `System::next_event_time()` 暴露下一网络事件，适配器取网络事件、SRAM/HBM 服务完成和依赖唤醒的最早时刻。没有事件的 NoC 边沿不再调用 SoC（片上系统）推进。核的 Work/Xfer 和实际功能计算保持原样；请求到达可引入更早的唤醒。保留源队列、反压、数据可见和事务排空。
2. **VecPipe 截止时间。** 原来每拍扫描所有在途微操作并递减计数，现在每个微操作保存到期序号，队列缓存最早到期序号。推进和“是否有完成项”判断成为常数时间。已有完成顺序、flush、有限槽位、目的缓冲满后的重入语义保持不变。
3. **SharedPipe 截止时间。** 同样删除逐条递减，保留共享管线的内部延迟及外部三拍交接约定。目标 bank 满时，完成项原地等待并继续占槽；后面的完成项不会绕过它。

两个队列均提供 `NextAdvance()` 和 `Advance(n)`。例如下一项在 100 个推进边沿后完成，且中间没有新输入、flush、出口状态改变，组件可以一次推进到该完成点。**组件测试使用了这种跳跃；实际 VecTop/SharedExecUnit 目前仍调用 Advance(1)。** 因而当前联合运行得到的是“避免逐条倒计时”的实现，不是整核跨过 100 拍。其他执行单元仍可在这些拍中发起请求、写回和退休。

模型时间没有缩短。核周期仍为 40 ticks，NoC 周期为 33 ticks，tick 为 1/66 ns；宿主计时使用单调时钟，独立于这些设备模型时间。

## 控制变量与结果

每种版本预热一次，再交替运行五组。组件使用相同源码、编译器、优化选项、实际 SSM 类型及完整链接依赖，只替换被测头文件和推进方式。联合测试固定 ELF、输入、seed、核配置、外部服务延迟、线程数与输出采集方式。构建和计时不重叠，原有长任务保持 SIGSTOP。宿主 CPU 频率未锁定，因此保留逐对结果，不把少量样本的比值视为稳定收益。

### 组件测试

时间只包含组件测试循环。每项 100 万批，不执行矩阵数值运算；核数值功能由下述真实 ELF 联合测试另外检查。

| 组件 | 条件 | 原逐拍实现 | 新实现 Advance(1) | 新实现跳到下一事件 | 跳跃模式加速比 |
|---|---|---:|---:|---:|---:|
| VecPipe | 最多16项，混合延迟，部分批次flush，保留满槽和中途新到达检查 | 0.682550 s | 0.352552 s | 0.295521 s | 2.310× |
| SharedPipe | 最多8项，4个PE身份，混合内部延迟/含交接延迟，Peek/Drop/Pop及满槽保留 | 0.304081 s | 0.209797 s | 0.174513 s | 1.742× |

VecPipe 累计模型推进量为 89,666,664，完成 14,999,998 项；SharedPipe 分别为 69,000,000 和 8,000,000。三个版本的完成时刻、顺序和对象身份校验和相同。向下一事件跳跃只减少函数调用，没有减少模型所经历的时间或完成项数量。

### 真实 SSM/WSE 联合测试

下表时间只计 native 仿真循环，排除进程启动、装载、编译、导出及最终写文件。进程总时间另存于 comparison.json。

| 增量改动 | 小 case | 基线 → 候选中位时间 | 两组中位数之比 | 逐对加速比中位数 | 判断 |
|---|---|---:|---:|---:|---|
| WSE 到期唤醒 | 双核非零 GEMM，SRAM首延迟6600 ticks，workers=0 | 0.963101 → 0.980402 s | 0.982× | 0.966× | 没有收益 |
| 私有 VecPipe | 下述单核 attention，event调度，workers=0 | 2.312220 → 2.190570 s | 1.056× | 0.990× | 波动较大，整体收益不稳定 |
| 共享 SharedPipe | 同一 attention；基线已含VecPipe改动 | 2.119260 → 2.119990 s | 1.000× | 0.997× | 基本无变化 |

WSE 长等待测试中，SoC Xfer 调用由 **34,991 次减至 1,160 次**。减少调用没有转化为加速，说明这一 case 中被省掉的空推进成本不足以抵消事件查询等开销。默认调度仍为 `cycle`。

attention 固定为 B=1、hidden=32、2 heads、head_dim=32、RoPE dim=8、初始 context=127、seed=1017、FP32 diagnostic，单核/单PE，外部首延迟660 ticks。它包含归一化、Q/KV投影、RoPE、SWA cache更新、attention及输出投影；不是完整模型层验收。绝对/相对数值容限均为事先确定的2e-5，新旧版本额外要求输出二进制完全相同。两次增量测试均保留 **93,378 core cycles、3,458 retired instructions**，事件及退休摘要完全相同。

VecPipe 五对加速比分别为 0.961、0.990、1.081、0.964、1.179；其中三对候选较慢。SharedPipe 为 0.977、1.022、1.009、0.996、0.997。这些数据支持组件层面的优化收益，但不支持宣称整个 SSM 已加速 2 倍。当前默认启用的静态 VEC 流水线也不全部经过 VecPipe，这限制了组件改造的覆盖范围。

## 等价与复现记录

- 各增量比较均检查完整 `.events.jsonl`、数值输出、观测张量和退休摘要的逐文件 SHA-256。
- 持久网络测试通过：同源多flow、非零release、完成/退休依赖、有限队列、排空后复用；串行reference与workers=0/1/2/4的47个规范事件一致。
- 最新二进制重新执行真实 PyPTO 导出的双核非零 GEMM：118条指令、12个块退休，175个请求全部返回，输出精确一致，事务排空。统一入口的 `--scheduler event` 已执行成功。workers=0/1/2/4 的事件、输出和退休摘要一致。这个测试用于接口回归，不据此声称完成 decode。
- 新补丁已在固定 SSM 基线文件上验证可正向应用，结果与实际编译源文件完全相同，并可反向检查。GFSIM固定提交和干净状态检查保留。
- 提高首延迟的初次测试达到旧20000周期上限，记录保留在 `stage1-latency6600`；正式长等待测试只把有限上限提高到200000周期，ELF和输入保持相同。一次错误指定8核而bundle只有1核的测试也保留为失败记录。macOS重链接的网络测试重新签名后执行通过。

证据目录：仓库下 `docs/gates/logs/wse8-event-20261130/`。`acceleration-summary.json` 汇总条件、结果、源码哈希和未覆盖项。`stage2-vec-final/`、`stage3-shared-component/` 保存组件原始样本；`stage1-longwait/`、`stage2-coupled-attention/`、`stage3-coupled-attention/` 保存联合事件、输出、日志和比较记录。`cli-probe/` 保存统一入口导出/运行产物和manifest，`workers-final/` 保存多worker对照。

在仓库根目录重跑共享管线的联合A/B测试（输出目录需为新目录）：

```bash
SSM=/Users/bo/Documents/ChatGPT/Pycircuit/.wse-toolchains/wse8-decode/ssm
python3 designs/wse_parallel/tests/event_speed.py \
  --baseline-binary "$SSM/bin/wse_ssm_probe_event_vec_v3" \
  --binary "$SSM/bin/wse_ssm_probe_event_shared_v4" \
  --bundle docs/gates/logs/wse8-layer-20261129/attention-v3/bundle \
  --cores 1 --workers 0 --latency 660 --scheduler event --repeats 5 \
  --output outputs/event-speed-recheck
```

组件的独立重建命令、基线头文件取得方式和接口契约见 [cosim/event_scheduler.md](cosim/event_scheduler.md)。新增SSM变更保存在 `cosim/patches/ssm-event-waits.patch`，统一build入口会应用并记录哈希。原有运行中的可执行文件未覆盖；v2、vec_v3、shared_v4使用不同文件名。

## 仍需完成的调度层工作

整核跳周期需要每个内部模块给出可靠的下次事件和可休眠条件。仅仅“TLSU正在等外部响应”不足以证明其余发射、写回或退休逻辑静止。尚需把这些条件接入协调器，并保持统计积分、bank轮询相位、flush/reset和跨域到达采样。

通用SimQueue暴露可修改的剩余延迟数组，stall还会冻结其本地推进时间；这部分接口需要同步改造。CUBE已有读取、累加可见和完成等不同阶段，后续应分别安排事件，再验证连续发射、K依赖及FixPipe反压。当前没有把整个tile合并成固定时长事件。下一批应优先解决这些调度边界，而不是把组件微基准加速比外推到整机。

本轮文件涉及：`model.hpp`、`model.cpp`、`cosim/probe.cpp`、`tests/persistent.cpp`、两个wait组件测试、两个计时脚本、`tools/run_decode.py`、事件补丁和本报告/接口文档/README。SSM树实际修改为 `TimingSim/pe/vec/VecPipe.h`、`TimingSim/pe/vec/shared/SharedPipe.h`、`modelSpec/event_wait_modeling_spec.md`。pyCircuit分支为 `codex/wse8-decode`；SSM处于固定提交 `e3e9511…` 的 detached HEAD，已有补丁保留。未推送、发布或合并。
