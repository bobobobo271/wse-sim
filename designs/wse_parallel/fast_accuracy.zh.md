# WSE 快速 decode 补充精度验证

2026-11-30。相邻卡专家分发、跨多卡专家回传和多源专家汇聚的时延都被快速模型低估，三个窗口的偏差为 −45.41% 至 −63.84%。同一模型内缩小传输粒度时，完整 B=8、三步的总时延只变动 0.69%，单请求的单步区间却最多变动 9.17%。因此，网络模型与原生参考的偏差和模型自身的粒度敏感性需要分别看。

测试约定为 `(候选时延 − 参考时延) / 参考时延`。网络表从每个用例的首次释放开始计时，到全部流退休为止。1 个 NoC 周期为 0.5 ns，1 个统一时间 tick 为 1/66 ns。5% 是优化目标，10% 是默认容许范围。零时延参考只给绝对差。

## 原生 WSE 网络对照

快速模型与原生逐 flit 模型使用相同的流源、目标、消息字节数、释放时刻、路由树和 Calendar 配置。拓扑固定为 8 卡、每卡 4 die、每 die 40 router。Calendar 是链路时隙许可表，有效时每 16 槽分配 12 槽给集合通信、4 槽给 PGAS 数据通信。两端分别在这套配置下运行，快速端的 depth 计活动流，原生端的 depth 计在途和驻留 flit。快速模型独有的 Batcher 端口近似保留在混合流窗口。所有 21 个用例的路由、注入/接收 payload 和逐边累计 wire bytes 均一致，两端都完成并排空。

| 用例 | 快速时延（ns） | 原生时延（ns） | 相对偏差 |
|---|---:|---:|---:|
| 520 B 单跳，开放 Calendar | 5 | 5 | 0% |
| 520 B 三跳，开放 Calendar | 6 | 6 | 0% |
| 520 B 组播至三个片内节点，开放 Calendar | 8 | 8 | 0% |
| 520 B 跨 die，开放 Calendar | 18.5 | 18.5 | 0% |
| 双源共享接收端口，第二流晚 5 拍，开放 Calendar | 10 | 10 | 0% |
| 520 B 三跳，Calendar 相位 13 释放 | 18 | 24 | −25.00% |
| 520 B 两流共享链路，混合 Calendar 类别 | 25 | 31 | −19.35% |
| 5,200 B 相邻卡，开放 Calendar，信用深度 16 | 160.5 | 715.5 | −77.57% |
| 同上，信用深度改为 2 | 160.5 | 5,036 | −96.81% |
| 10,244 B 相邻卡专家分发，启用 Calendar，深度 16 | 509 | 1,407.5 | −63.84% |
| 10,240 B 专家回传，跨七条卡间链路，启用 Calendar，深度 16 | 1,109 | 2,031.5 | −45.41% |
| 七源分发到同一卡，每源 10,244 B，间隔 3 拍释放 | 3,470.02 | 9,096 | −61.85% |
| Engram 回包，264 B，跨一条卡间链路，启用 Calendar | 125.5 | 159.5 | −21.32% |
| Engram 回包，1,056 B，同上 | 157 | 263.5 | −40.42% |

双源共享接收端口的总时延相同，其中一个目标的完成时刻仍偏晚 0.5 ns。纯本地 520 B 流的原生参考直接完成，快端给注入/接收保留了 5 ns。本轮同时记录了每个目标及源端的完成事件，避免只核对总时长。

跨卡误差与信用额度（credit，即接收方可预留的传输槽位）直接相关。原生参考的一个跨卡链路信用从 flit 注入起至少持有 200 个 NoC 周期，随后才可能归还。以相邻卡专家分发为例，10,244 B 需要 197 个 flit。深度为 16 时，单看这条链路，从释放到全部数据跨过链路就至少需要 `ceil(197/16) × 200 = 2600` 周期，即 1,300 ns。原生结果为 1,407.5 ns，快端的 509 ns 低于这个下界。快端把信用深度用于限制活动流数，窗口内只有一个流时，无论深度设为 2 还是 16，都不会限制这一流的在途 flit 数。

Calendar 的偏差也有独立证据。264 B Engram 回包未触发信用等待，快端仍偏短 34 ns。原生模型逐跳在实际到达时刻检查时隙，快端用同一个时隙服务窗口预约整条路径，不能重现某些相位下的逐跳等待。

这些结果相对于仓库中的原生 WSE 仿真和假设拓扑成立。原生模型的信用深度与传播参数也属于建模假设。完整 decode 的端到端误差需要包含路由、依赖与重叠的配对参考，局部通信偏差不能直接加到 176.35 ms 上。

## SuperScalarModel 诊断

旧单层路径通过序列化启动协议把真实指令和访存放进 SuperScalarModel（SSM）执行。沿用 `source-e384-tp2-quant-v2` 的校准输入，重新提取每类操作的无在途请求核周期和请求次数。所有对照用例均从未参与拟合的程序版本或访存条件取参考，比较时使用同一张表。工作负载为缩小尺寸第 2 层，B=1、历史长度 127、种子 1017、8 卡各 2 个核实例。

| 参考程序及 SRAM 首包延迟 | 校准预测（µs） | 逐拍参考（µs） | 相对偏差 |
|---|---:|---:|---:|
| 修正 mHC，660 ticks | 921.77 | 865.93 | +6.45% |
| 修正 mHC，1,320 ticks，本轮新跑逐拍参考 | 1,453.04 | 1,369.89 | +6.07% |
| tile copy 版本，660 ticks | 921.26 | 866.69 | +6.30% |
| lookup 版本，660 ticks | 921.26 | 901.08 | +2.24% |

四个点都在旧协议的 10% 门槛内。最后两项的预测相同，显示出校准表的分辨能力有限。两个版本的细粒度指令差异没有进入形状和操作类型键，无法仅凭这个表预测它们之间约 34 µs 的改善。该表没有接入默认完整尺寸成本模型。

新跑的 1,320 ticks 逐拍参考与已有的整核休眠模式 `cost-event` 还做了单独比较。两个模式使用同一二进制和冻结输入，workers=0，保留全量事件和观测结果。11,073 份张量文件逐字节相同，93,912 笔请求全部返回，每核每地址的读写请求多重集相同。整层完成相差 −40 ns（−0.00292%），9,181 个操作中有 6,589 个完成时刻发生变化，最大单操作绝对偏差 6.29 µs。这个模式保留了真实核执行，只跳过依赖等待。宿主比值没有作为本轮受控性能结果。

## 完整尺寸粒度对照及数值复核

固定已有完整形状 synthetic bundle，8 卡、B=8、历史长度 127、3 步、seed=1017。三档均单宿主线程、关闭详细 trace，只改变数据流服务分段的粒度。24 个 token ID、流量和事务排空结果一致。时延比较覆盖最终完成点，以及每条请求相邻两个 token 的可见时间差，第一步从仿真时刻零开始。

| 档位 | 全部请求完成（ms） | 相对细粒度档 | 单请求步间最大绝对相对差 |
|---|---:|---:|---:|
| fast | 176.353 | +0.686% | 9.166% |
| balanced | 175.776 | +0.357% | 9.383% |
| reference，64 KiB 服务段 | 175.151 | 基准 | 基准 |

fast 的 24 个请求步间隔中有 3 个偏差超过 5%，无一个超过 10%。最后完成时刻较稳定，单条请求的 token 可见时间与细粒度档最多相差 6.08 ms。三个档位共享同一流级信用近似和解析核成本，所以这个结果衡量粒度敏感性。完整尺寸对原生逐拍或真实硬件的时延精度仍无验收结论。

数值侧把缩小尺寸 B=8、S=127、40 层、3 步功能用例的种子从 1017 改为 2027。两套实现比较 960 个层实例、24 组 logits/token，以及路由、量化、滑动窗口和长期 KV 状态，所报告的各项最大绝对误差仍为 0。两套实现独立推进控制与状态，共用初始化和基础数值原语。同一批新决策经过独立导出、模拟和时序校验，共检查 358,164 个区间，其中有 5,760 个专家贡献、960 个滑窗版本、72 次长期 KV 写入、912 次版本化读取和 16 条跨步反馈。数值程序结束时有 PyPTO nanobind 退出清理提示，功能检查及进程退出码均通过。

## 复现

在 `/Users/bo/Documents/ChatGPT/Pycircuit/pyCircuit-wse-parallel` 执行。原生 runner 用当前 `model.cpp`、clang 22.1.8 和固定 GFSIM 提交 `cc833bf4003aac17f0177067e70ecaffaf0d54c3` 的本地构建库。以下输出目录为本轮记录位置。重跑时可替换目录，SSM 部分要求在该目录保留 `ssm1320/bundle` 和新运行的参考。

```bash
TC=../.wse-toolchains
PY="$TC/wse8-decode/venv/bin/python"
SDK="$TC/apple-sdk/Payload/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk"
OUT=docs/gates/logs/wse8-accuracy
TEST=designs/wse_parallel/tests/fast_accuracy.py
mkdir -p "$OUT"

"$TC/LLVM-22.1.8-macOS-ARM64/bin/clang++" -isysroot "$SDK" -std=c++11 -O3 -DNDEBUG \
  -I designs/wse_parallel/include -I .gfsim-parallel-src/include \
  designs/wse_parallel/tests/fast_accuracy_native.cpp designs/wse_parallel/src/model.cpp \
  build-wse8/gfsim/libgfsim.a -o "$OUT/native"
codesign --force --sign - "$OUT/native"
"$PY" "$TEST" network --native "$OUT/native" --output "$OUT"
"$PY" "$TEST" fidelity --bundle outputs/wse8-event-cost/full/bundle --output "$OUT"

mkdir -p "$OUT/ssm1320"
ln -s "$(pwd)/docs/gates/logs/wse8-cost-event-20261130/bundle" "$OUT/ssm1320/bundle"
"$TC/wse8-decode/ssm/bin/wse_ssm_probe_cost_event_v1" \
  "$OUT/ssm1320/bundle" "$OUT/ssm1320/execution" 1320 0 16 cycle \
  > "$OUT/ssm1320/execution.log" 2>&1
"$PY" "$TEST" ssm --output "$OUT"
"$PY" "$TEST" sleeping --output "$OUT"

PYTHONPATH=designs/wse_parallel:"$TC/wse8-decode/pypto/python" \
  "$PY" -m fast_runtime.functional --batch-size 8 --context-len 127 \
  --decode-steps 3 --seed 2027 --output "$OUT/numeric2027"
RUN=designs/wse_parallel/tools/run_decode.py
"$PY" "$RUN" export --backend event-cost \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8_fast.yaml \
  --value-mode replay --decision-bundle "$OUT/numeric2027" --batch-size 8 \
  --context-len 127 --decode-steps 3 --seed 2027 --output "$OUT/replay2027"
"$PY" "$RUN" simulate --backend event-cost --trace-level detail --output "$OUT/replay2027"
"$PY" designs/wse_parallel/tests/fast_functional_replay.py --output "$OUT/replay2027"
```

`network_accuracy.json` 保存每个网络窗口及目标的误差，`*.stdin` 和 `*.stdout` 保留原生输入和输出。`ssm_accuracy.json`、`scheduler1320_comparison.json` 和 `full_granularity.json` 分别记录旧协议的校准留出、整核休眠对照，以及完整尺寸的粒度对照。`provenance.json` 记录工具链和文件哈希。
