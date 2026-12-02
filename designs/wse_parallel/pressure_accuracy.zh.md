# 多核投影与网络争用精度复测

以下对照使用原生 WSE_parallel 和 SuperScalarModel（SSM），按测点分别检查绝对相对误差是否低于 10%。先保留旧配置对逐流与成组到达的验证，再给出接收口修正的结果。数据依赖单独检查。

## HBM 返回与 Engram 回收争用

测试从 B=8、初始上下文 127、seed 1017 的全尺寸合成 decode 中取第 14 层、卡 6 的窗口。原窗口含 8 条 HBM（高带宽内存）返回、16 条早发分片和 119 条后发分片。对照采用相同端点和路由，每条有向链路有 16 个接收信用，网络频率 2 GHz。Calendar 每 16 个网络周期开放 4 个 PGAS（分区全局地址空间）时隙。基线变体缩短 HBM 返回，并按相近比例提前两个回收波次，保持两波原有的释放相位。独立对照再只改变后发波次相位、去掉其他 die 的 HBM 返回、去掉同 die 短分片，或去掉全部 HBM 返回。

| 后发波次的控制变量 | 原生最晚到达 | 预测最晚到达 | 尾部误差 | 单流误差低于 10% |
| --- | ---: | ---: | ---: | ---: |
| 每条 HBM 返回 32 KiB | 3.3665 µs | 3.4055 µs | +1.16% | 21 / 119 |
| 32 KiB，释放晚 1 个网络周期 | 3.3660 µs | 3.4050 µs | +1.16% | 21 / 119 |
| 32 KiB，释放晚 8 个网络周期 | 3.3625 µs | 3.4015 µs | +1.16% | 21 / 119 |
| 每条 HBM 返回 64 KiB | 4.5905 µs | 3.4055 µs | −25.81% | 2 / 119 |
| 每条 HBM 返回 256 KiB | 11.9415 µs | 3.4055 µs | −71.48% | 2 / 119 |
| 32 KiB，只保留接收 die 的两条 HBM 返回 | 3.3665 µs | 3.4055 µs | +1.16% | 19 / 119 |
| 32 KiB，移除同 die 的 33 条后发分片 | 2.8140 µs | 2.8135 µs | −0.02% | 13 / 86 |
| 只有回收分片 | 1.9025 µs | 1.9650 µs | +3.29% | 3 / 119 |

时延从后发波次的释放点起算。八个新用例均通过路由、发送与接收字节、线传量、目的到达先于或等于源退休、以及事务排空检查。32 KiB 基线的整体尾部只差 39 ns，但其中 33 条同 die 分片的最慢到达从原生的 3.3665 µs 被低估到了 0.7980 µs。原生时刻不同的 7,021 对流中有 4,530 对在预测中颠倒。原生 32 KiB 下去掉同 die 分片后，HBM 返回进入 10% 的数量从 2/8 升到 7/8；只留下接收 die 的两个控制器，回收尾部仍然是 3.3665 µs。

改变 1 或 8 个周期的释放相位，原生尾部的绝对到达时刻不变。扩大 HBM 负载后，原生等待变长，快速模型仍给出约 3.406 µs。结合原窗口的逐跳记录，后续精度改动应针对同 die 竞争下的链路缓冲和信用反压，并用这批原生结果检查逐流与整组时延。

### 以接收口排空估计汇合时刻

对需要等待全部分片的 Engram WKV 读取，按接收口重建负载。每笔分片根据其实际发射、首个传输单元的路由传播和 Calendar 相位得到最早可到时间。同一接收口、同一 Calendar 流量类且不晚于最后一个分片发射的本 die HBM 返回加入这段负载。接收口按每个可用网络周期一个传输单元推进，在请求组之间可以跳过空闲区间。汇合读取等待所有分片写入，同时受接收口排空时刻约束。单流到达、源退休和线传字节沿用原时序模型。

| 样本 | 旧模型组尾误差 | 加入接收口约束后的组尾误差 |
| --- | ---: | ---: |
| 每条 HBM 返回 64 KiB | −25.80% | +0.14% |
| 每条 HBM 返回 256 KiB | −71.48% | 小于 0.01% |
| 原第 14 层、卡 6，八条 1,566,720 B 返回 | −94.39% | 小于 0.01% |
| 新跑 48 KiB，最后一波错相 19 个网络周期 | −26.30% | +0.01% |
| 新跑控制器返回大小不对称，96 / 48 KiB | −47.77% | +0.01% |
| 新跑 32 KiB，HBM 在两波分片之间发射 | −17.46% | +0.16% |

17 个用例按最后一笔分片发射计组尾时延。较早的参考用例直接复用保存的原生记录，三个新变体现场重跑。最大组尾绝对误差为 3.32%，出现在没有 HBM 竞争的汇合窗口。逐流到达误差与完成顺序仍沿用上表之前的验证范围。模型对晚于本组最后一次发射的 HBM 流保持原有处理，其他跨卡或同卡链路争用仍由已有资源模型决定。

生产配置默认启用 `engram_gather_ejection`，旧封存包按自身配置重放。在 B=8、初始上下文 127、seed 1017 的完整尺寸合成单步与三步中，修正分别使 4 个和 5 个读取节点等待接收口。单步预测为 1.538 s，三步为 4.279 s。时刻改变会通过后续调度影响重叠关系，整步变化需由完整运行获得。运行目录 `docs/gates/logs/wse8-hbm-contention/` 包含压力对照、容量验证和三步泳道。

从这次更新的 B8 单步 trace 再抽两组窗口，用同一原生 WSE 二进制复跑。固定已获准发射的分片及发往同一个接收口的直接重叠 HBM 返回，将发射向上对齐到网络周期。最大接收口等待发生在第 1 层卡 3，包含 135 条分片和 2 条各 1,566,720 B 的返回。原生组尾时延为 54.6795 µs，旧模型为 0.4660 µs，新模型为 54.6800 µs，差一个网络周期。第 1 层卡 0 的无 HBM 控制组原生时延为 160 ns，预测为 175.1 ns，误差 +9.44%。这两组验证的是接收口的直接竞争窗口，逐流时刻以及未纳入的间接链路竞争仍需独立对照。

单步和三步的工作负载操作、HBM 和网络流量、决策与输出 token 均通过配对检查。三步的 16 条 token 反馈满足依赖，逐核暂存峰值为 7,181,056 B，低于 8,000,000 B 预算。旧单步和新三步封存包分别在新进程再运行，执行摘要和时间戳 trace 与各自原运行逐字节相同。

## 四核与八核 Engram 投影

用真实 PyPTO 程序生成 BlockISA 可执行镜像，由 SSM 核执行，外部访问交给原生 WSE。两组都用单卡、一个 token、输入 K=128、seed 1017，核时钟 1.65 GHz，网络时钟 2 GHz，SRAM（静态随机存储器）首响应 10 ns。输出分片宽度分别为 `[32, 64, 96, 128]` 和该序列重复两次。FP8 权重及缩放因子在各计算核的 SRAM，激活按 32 元素分组量化，输出按 BF16 舍入。核心的批量回放沿用单核校准，从原生记录提取请求几何、突发和依赖，舍弃原生时刻。

| 对照 | 原生整段 | 整段误差 | 各核准备与投影最大误差 | 拼接尾段误差 |
| --- | ---: | ---: | ---: | ---: |
| 四核，320 列 | 144.382 µs | +0.96% | 2.72% | +13.82% |
| 八核，640 列 | 145.093 µs | +1.13% | 2.51% | +37.69% |

拼接尾段从最后一个输出分片完成计到归属核提交拼接结果。四核原生尾段为 205 ns，模型为 233 ns。八核原生尾段为 647.5 ns，模型为 891.5 ns。原生输出均与独立数值参考逐位相同。四核退休 19,576 个指令块，收发 28,791 笔事务。八核退休 39,152 个指令块，收发 57,576 笔事务。两组均排空。

八核使用同一镜像，将 SRAM 首响应从 10 ns 改到 20 ns 后，原生整段从 145.093 µs 增至 251.404 µs。回放保留 10 ns 样本的事务几何，对 20 ns 整段的误差为 +1.60%，对时延增量的误差为 +2.25%。两次原生输出及退休指令数一致，20 ns 时多出五笔事务。

## 八卡专家并行网络

从同一 B8 合成 decode 抽取第 0、1、14、39 层原有的专家 dispatch 和 combine 回传。每条请求有六份路由贡献，八卡共 384 笔传输，其中 320 笔跨卡。保持每笔传输的源、目的、载荷、生产者就绪和 Calendar 相位，两边都把释放向上对齐到最近的网络周期，最多移动 32 个系统 tick。仅回放这些专家网络流，HBM、卡内张量并行通信和核计算的影响通过冻结的生产者就绪时间体现。

原生观察器在每笔真实释放时向同一个持久系统实例提交，并保留原生每源 16 条的队列限制。17 笔同源同时释放的单独控制用例验证了队满后的重试和排空。384 笔用例中，两边发出和送达的有效载荷均为 3,932,928 B，有向链路线传量为 100,914,432 B，路由和到达、退休先后检查均通过。

| 测点 | 生产时序模型 | 增加同源先入先出的离线对照 |
| --- | ---: | ---: |
| 跨卡 dispatch 单流误差低于 10% | 17 / 160 | 134 / 160 |
| dispatch 的六路都到齐，时延误差低于 10% | 2 / 32 | 27 / 32 |
| dispatch 流对反序，原生时刻不同共 3,127 对 | 525 | 162 |
| 跨卡 combine 单流误差低于 10% | 147 / 160 | 147 / 160 |
| combine 的六路都到齐，时延误差低于 10% | 28 / 29 | 28 / 29 |

六路到齐时延从该请求最后一笔传输释放起算。另有三组 combine 在原生最后释放时已经全部到达，分母为零，单独保留其绝对时间。原生 32 笔同卡 dispatch 中有 29 笔在释放后才到达，最长等待 20.585 µs。同源先入先出对照复现了这 29 笔等待，并减少了反序，但仍有 26 笔跨卡 dispatch 的误差超过或等于 10%。该离线对照只约束同一源的顺序，最差请求的六路到齐时延误差由 52.92% 增至 67.75%。因此，源队列是已定位的误差来源，压力较高时还需验证共享链路分配和信用等待。

## 复现

在工作树根目录执行。用锁定依赖构建并保留 `build-wse8` 中的 WSE_parallel 和 GFSIM（原生仿真运行时）静态库。所有原始数据、失败日志、二进制与配置哈希在 `docs/gates/logs/wse8-pressure-holdouts/`。

```bash
D=../.wse-toolchains/wse8-decode
W=designs/wse_parallel
L=docs/gates/logs
O="$L/wse8-pressure-holdouts"
PY="$D/venv/bin/python"
export PYTHONPATH="$D/pypto/python:$W/frontend:$W/kernels:$W"

"$PY" "$W/tests/hbm_pressure_accuracy.py" \
  --native "$L/wse8-wide-credit/wse-window-clean" \
  --frozen "$L/wse8-hbm-merge/rebased-native/step0-layer14-card6.stdin" \
  --output "$O/network-expanded"

"$PY" "$W/tests/engram_ejection_accuracy.py" \
  --native "$L/wse8-wide-credit/wse-window-clean" \
  --archive "$O"/network-expanded/*.stdin "$L"/wse8-hbm-merge/rebased-native/*.stdin \
  --seed-window "$O/network-expanded/hbm32k.stdin" \
  --output outputs/engram-receiver-verification

BIN="$L/wse8-packed-experts/wse_ssm_probe_quiet"
F="$L/wse8-engram-tp-accuracy/frozen-singles-gates.json"
"$PY" "$W/tests/quant_linear_pipeline.py" \
  --ssm "$D/ssm" --binary "$BIN" --kind FP8E4M3FN --tiled --resident-weight \
  --input-features 128 --shards 32 64 96 128 32 64 96 128 --output "$O/tp-eight"

"$PY" "$W/tests/engram_tp_accuracy.py" \
  --case "$O/tp-eight" --profile "$F" --early-gates --source-fifo shared-sram

WSE_PROBE_DISABLE_SYSTEM_TRACE=1 "$BIN" "$O/tp-eight/bundle" \
  "$O/tp-eight/quiet-1320" 1320 1 8 event
"$PY" "$W/tests/engram_tp_accuracy.py" \
  --case "$O/tp-eight" --profile "$F" --early-gates --source-fifo shared-sram \
  --latency-holdout 1320
```

将分片序列改为一组 `32 64 96 128`，输出另设为 `tp-four`，可复跑四核场景。二进制生成器要求新目录路径。

用本轮观察器构建专家网络对照。现有运行目录中已保存原生输入和输出，可加 `--reuse-native` 重算精度，程序会检查输入与当前封存计划一致。

```bash
T=../.wse-toolchains
CXX="$T/LLVM-22.1.8-macOS-ARM64/bin/clang++"
SDK="$T/apple-sdk/Payload/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk"
mkdir -p "$O/ep"
"$CXX" -std=c++11 -O3 -isysroot "$SDK" -I "$W/include" \
  "$W/tests/fast_accuracy_native.cpp" build-wse8/libwse_parallel.a \
  build-wse8/gfsim/libgfsim.a -o "$O/ep/wse-window-runtime"
cp "$O/ep/wse-window-runtime" "$O/ep/wse-window-runtime-fresh"

"$PY" "$W/tests/ep_network_accuracy.py" --native "$O/ep/wse-window-runtime-fresh" \
  --case "$L/wse8-hbm-merge/final-detail" --bundle "$L/wse8-hbm-merge/b8s1/bundle" \
  --output "$O/ep"
"$PY" "$W/tests/ep_network_accuracy.py" --native "$O/ep/wse-window-runtime-fresh" \
  --case "$L/wse8-hbm-merge/final-detail" --bundle "$L/wse8-hbm-merge/b8s1/bundle" \
  --output "$O/ep" --reuse-native --source-fifo
```

四层原生对照验证了专家网络本身。四层和八核样本均显示局部尾段仍存在超过 10% 的误差。完整 40 层的八卡端到端精度和同负载 100 倍宿主加速还需要对应的原生基准。
