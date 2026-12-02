# WSE_parallel 原生 GFSIM 原型

[八卡 WSE decode 仿真和复现](component_acceptance.zh.md) 记录了抽样对照、整机 WSE 预测和参数依据。全算子验收进度、逐配置清单和原生结果见 [核算子验证清单](all_core_operator_accuracy.zh.md)。

最新的 [连续核路径精度修正](continuous_core_accuracy.zh.md) 记录 mHC 和 Engram
在同一核实例上连续执行的验证、缓存状态修正、独立输入结果和完整尺寸回归。
默认 HTML 与 Perfetto 现按卡、die、物理核、计算/搬运组件组织；HTML 支持层级展开和筛选。

[核内宿主测速](core_host_speedup.zh.md) 使用覆盖全部已验证配置的完整程序组合，
分别记录原生核回调、SoC 服务与快速事件推进的宿主耗时，并保留执行次数和比较范围。

[有限代码驻留验证](code_residency.zh.md) 记录代码与数据的原子申请、实际装载流量和完整
Engram 程序的生命周期测试。新增配置已在完整 B1 单步和 B8 三步 decode 中接入 Engram WKV、dense 投影、
激活量化打包、Q/输出归一化及连续 mHC 系数/RMS/Sinkhorn；
其他核程序的代码驻留映射仍在接入中。摘要 trace 现在按完成事件累计全图统计，仅保存展示窗口；同一 B8 bundle 的模拟阶段实测为 472.92→263.55 s，summary 和 trace 逐字节一致。

滑动窗口 KV 的完整原生打包、环形更新、解包及八卡回归入口为
`bash designs/wse_parallel/tests/validate_window.sh all outputs/wse8-window-validation`。
依赖档案、测试条件、当前覆盖率和仍待验证的配置见上述核算子清单的“滑动窗口 KV 的完整核路径”一节。

长期压缩 KV 的五种实际行数已加入原生对照，当前累计回归入口为
`bash designs/wse_parallel/tests/validate_kv_unpack.sh all outputs/wse8-kv-unpack-validation`。
该入口复用已锁定的滑动窗口及其他算子档案，并重新生成 decode、精度清单和泳道。

索引查询的完整 32-head 旋转打包、压缩 KV 与索引 key 的联合打包也已加入原生对照；对应累计入口为
`bash designs/wse_parallel/tests/validate_index_pack.sh all outputs/wse8-index-pack-validation`。

六类 attention/index dense 投影现在使用按实际物理核分片的完整 PyPTO 程序：
FP8 的 K32 缩放累加、BF16 输出和八组 `wo_a` 均有独立核镜像。
最新累计入口为
`bash designs/wse_parallel/tests/validate_dense_projection.sh all outputs/wse8-dense-projection-validation`。
该入口依次生成原生参考、运行 B=1 单步/B=8 三步、核对精度和容量、功能回归、独立重放及宿主计时。
支持单独执行 `native / decode / score / functional / replay / contracts / host`；
已有原生参考会在 `score` 中重新检查哈希、输入、输出和配置。
它保留 127→128→129 位置对照、字节守恒检查、独立重放和单核宿主测速。最新覆盖情况见核算子清单首节。

完整连续 mHC 和 Engram 路径另由 `tests/validate_core_composites.py` 补测。
该入口支持 `native / score / all`，`--jobs` 仅控制独立参考进程的宿主并发数；
每个参考仍使用固定核配置和原生逐周期 SSM 核执行。示例沿用已有工具链与 decode 档案：

```bash
D="$(cd ../.wse-toolchains/wse8-decode && pwd)"
W=designs/wse_parallel
export PYTHONPATH="$D/pypto/python:$W:$W/frontend:$W/kernels:$W/tests:$W/tools"
"$D/venv/bin/python" "$W/tests/validate_core_composites.py" all \
  --ssm "$D/ssm" \
  --binary docs/gates/logs/wse8-mhc-engram-core/wse_ssm_probe \
  --decode-root docs/gates/logs/wse8-core-composites-native/continuous-final \
  --output outputs/wse8-core-composites --jobs 2
```

Engram 每段输出保留到整组退休后再次校验；mHC 由实际设备系数驱动后续 RMS 和 Sinkhorn。
`score` 重新读取完整原生事件、输出和哈希，合并已有阶段证据，并保留每个子阶段的误差。
B=1 的连续路径修正已完成：200 个核阶段配置和 117 条复合路径全部通过 10% 门槛。
B=8 三步的独立重放通过，294 个核阶段配置和 141 条复合路径全部通过；两种负载最差误差均为 7.675%。
99 个不同完整原生程序各执行一次的同负载宿主测速与审计已完成：核回调合计 4945.43 s，快速事件模型合计 0.02417 s，约 20.46 万倍。计时不含快速侧数值 oracle；完整 decode 调用重复次数的测速仍单列为未执行，详见核内宿主测速报告。
大负载评分应串行运行；`--case b1` 或 `--case b8` 可单独汇总，避免多个进程重复展开大计划。

八卡 decode 的默认入口现采用离散事件成本模型。完整形状、缩小尺寸功能重放、对照误差、实测宿主时间和命令见 [快速 decode 运行说明](fast_decode.zh.md)。 [补充精度验证](fast_accuracy.zh.md) 记录了跨卡信用和 Calendar 的时延偏差，以及完整尺寸的粒度对照。

[Engram 双核投影精度验证](engram_tp_accuracy.zh.md) 记录了两核并发、共享 SRAM 访问、拼接尾段及 SRAM 时延变化的原生对照。
[Engram 136 核放置和网络对照](engram_card_accuracy.zh.md) 给出了目标广播与回收的总时延和逐流误差。
[Engram 生产回收对照](engram_production_network.zh.md) 用全尺寸八卡运行的真实释放时刻复测了原生网络，并量化了归属核拼接完成点受逐流时延误差的影响。
[HBM 返回批量仲裁](hbm_return_arbitration.zh.md) 记录了双控制器合流、跨 die 回收争用和整机复跑的结果。
[信用区间跳过与 136 核对照](credit_period_reference.zh.md) 给出了原生网络的等价性检查和共享 SRAM 源端队列的精度验证。
[多核投影与网络争用精度复测](pressure_accuracy.zh.md) 检查了四核、八核投影的拼接尾段，以及较宽通信波次的逐流时延和完成顺序。
[专家网络的源端排队](ep_source_fifo.zh.md) 记录了生产队列、四层原生对照和八卡三步复跑。
[跨卡网关的信用与授予顺序](su_credit_arbitration.zh.md) 核对了原生网关的信用账本及逐跳批量候选在独立流量上的误差。
[40 层重放的 Engram 对照](layer_replay_attribution.zh.md) 区分了查表操作和其余操作的误差，并测量了服务描述复用的准备耗时。
[生产调度器宿主时间](production_host_optimization.zh.md) 记录了全尺寸八卡的调度开销、加速比和事件等价性。
[完整宽度文本路由精度](full_router_accuracy.zh.md) 对照了原生投影、专家排名、归一化、跨卡权重交接和 SRAM 延迟变化。
[路由的常驻权重和八核并行](resident_router_tp.zh.md) 给出了 BF16 权重面板、FP32 运算、生产组播和 logits 回传的原生对照。
[路由短包回传的逐跳区间模型](router_return_wave.zh.md) 记录了整波接收时延、信用与在线回退的原生验证。
[路由 BF16 转换的精度对照](router_cast_service.zh.md) 记录了单核和八核转换、SRAM 延迟敏感性，以及完整权重面板的原生重复写诊断。
[路由投影的分块与原生对照](router_panel_accuracy.zh.md) 记录了直接跨步读取的块指令实现、完整八核路由及八卡快速回归。
[组播路由的原生耦合对照](router_push_accuracy.zh.md) 对齐了生产路由的数据移动协议，比较了完整路由和归属核评分的时延。
[512 维 attention 的 SRAM 服务对照](attention_sram_accuracy.zh.md) 核对了短上下文分块、核内占用、实际存储事务和八卡三步预测。
[Attention 多头 KV 组播对照](attention_fanout_accuracy.zh.md) 检查了八个真实核的输出和时延、完整放置的网络逐端点精度及争用误差。
[集合通信的源端排队与原生组播对照](collective_source_fifo.zh.md) 比较了同源与不同源竞争，复测了八卡 16 请求及三步 decode。

2026-11-30 后续：新增 `--scheduler cost-event`，在等待跨核依赖时暂停整个核的逐拍推进。同一二进制的八卡缩小尺寸单层实测由313.93秒降至70.23–71.62秒；完整条件、精度边界和复现命令见 [整核等待事件化](cost_event_acceleration.zh.md)。

2026-11-30：按组件验证事件推进优化，WSE 到期唤醒、VEC 私有和共享延迟队列的实现及实测见 [事件推进加速记录](event_acceleration.zh.md)。大 decode 任务保持暂停。

2026-11-29：真实 PyPTO → BlockISA ELF → SuperScalarModel / WSE 链路已运行缩小尺寸第0层和第2层八卡专家并行，以及独立 packed KV/index、Engram 和三步 token 反馈。当前八卡系统使用32die、1,280router、有限credit、Calendar及共享HBM预算。完整40层多步验收继续实施；实际条件、结果与命令见 [decode_bringup.md](decode_bringup.md)。下面保留原有通信CLI回归说明。

这一版用原生 C++11 调用独立 GFSIM 的 `parallel-subtree` 执行器，先验证模型时间、争用顺序和串并行一致性，再将同一实现用于 5×8 的 40 节点网格。当前交付是有明确输入范围的通信原型。

`WSE_parallel` 分支首先记录了当前 coarse 工作区的源码快照，再新增本目录。旧工作区保持原样。`coarse-baseline.json` 记录继承的改动和文件哈希；这些继承改动与本目录的新实现分开提交。依赖固定在 `dependency.lock.json` 中的 GFSIM 提交，构建时检查版本和已跟踪文件是否干净。

## 原有通信CLI输入范围

- 网格最多 40 节点；完整拓扑为 5 行、8 列。
- 兼容入口的初始传输按源编号递增提交。新增 C++ `System` 接口支持同源多 flow、非零 release、运行时提交和完成／退休依赖；每源等待容量默认 16，整个实例的 flow 历史容量默认 4096。
- 路由是显式有向树，目标可以同时转发；允许本地目标及非目标叶节点。
- 每个 flit（链路传输单元）承载最多 52 B 有效数据，占用 64 B 线传量。每方向链路、每节点共享接收端口均每模型周期服务一个 flit。
- 跳延迟为可配置正整数；Calendar（链路时隙许可）全开放，端点读写、发送、接收和源释放预算为零。
- 只存通信元信息。输出包括完成事件、流量和模型结束时间；不计算张量值。

`Flow.release`、`wait_complete`、`wait_retire` 已实现，依赖引用此前提交的 flow ID；集合中的全部依赖满足后才释放。`submit` 在源队列满时返回 false；畸形输入或历史容量超额抛出异常。每源前一个 flow 退休后启动下一个，`advance_until` 返回已提交的 Work/Xfer 边界，`drain` 后可继续提交。分层 `hierarchical_config()` 另提供32die拓扑、有限link credit和Calendar；兼容CLI仍采用上述基线配置。动态任务的WaitGroup等价依赖由系统接口及耦合适配器提供；完整collective协议覆盖仍需扩展。

## 执行方式

模型保留按 `(模型时间, 插入序号)` 排序的全局事件堆。父模块每次从堆首选择一个连续前缀：时间相同、源互不相同、节点互不相同。遇到第一个冲突就结束选择；完成及源释放事件单独处理。

每个节点是一个 GFSIM 子模块，通过自己的请求队列接收事件和源状态快照。节点在 Work 阶段计算，在 Xfer 阶段提交自己的链路和接收状态，再通过结果队列返回后继事件。父模块按原事件顺序归并结果，按各事件内部的生成顺序分配新序号。线程先后完成的次序不参与仲裁。

请求和结果队列各只有一个生产者、一个消费者，容量为 1。内部队列交接需要多个 GFSIM 执行步，但事件的模型时间保持原值。零延迟后继仍在原模型时刻处理；只有事件时间戳推动通信时间。

`workers=0` 不配置并行切分；正数通过 `SetParallelChildren` 和 `SetWorkerCount` 使用真实工作线程。`reference` 模式每次只取一个事件，用来检验批处理是否改变结果。它与批处理共享事件语义，独立正确性证据来自手算、流量守恒及现有 coarse 可执行文件对照。

这种保守划分首先发掘不同源、不同节点之间的并行。同源组播分支目前顺序处理。每批事件的请求／回复及阶段同步开销较高，线程数增加是否有收益必须实测。

## 构建和运行

以下命令从仓库根目录执行；需要 CMake、支持 C++11 的编译器和 Python 3.10 以上。可用 `CMAKE_CXX_COMPILER`、`CMAKE_OSX_SYSROOT` 指定本机工具链。

```sh
git clone --branch parallel-subtree --single-branch \
  https://github.com/hmljy2020/GFSIM.git .gfsim-parallel-src
git -C .gfsim-parallel-src checkout cc833bf4003aac17f0177067e70ecaffaf0d54c3
cmake -S designs/wse_parallel -B build-wse-parallel -DCMAKE_BUILD_TYPE=Release
cmake --build build-wse-parallel --target wse_parallel_runner -j 4
ctest --test-dir build-wse-parallel -R '^wse_parallel_' --output-on-failure
```

输入文本第一行是 `行数 列数 跳延迟 传输数`。每个传输依次给出 `ID 源节点 字节数 目标数 树边数`、目标列表和每条边的两个节点。例如 200 B 从 0 经 1 到 2：

```text
1 3 1 1
7 0 200 1 2
2
0 1
1 2
```

```sh
./build-wse-parallel/wse_parallel_runner input.txt 4 batch
./build-wse-parallel/wse_parallel_runner input.txt 0 reference
```

输出为 JSON。`model_time` 是包括网络排空在内的模型结束时间，`execution_steps` 是 GFSIM 执行步数；`run_seconds` 只计 Step 循环，`build_seconds` 单独记录系统构建和初始重置。目标写完成可能早于网络排空。末尾加 `no-trace` 可关闭事件保存。

## 验证和测量

`tests/verify.py` 的最小阶段覆盖单跳、多跳、跳延迟对照、独立流、跨入口接收争用、共享链路、组播和本地完成后的尾支排空。40 节点阶段覆盖全节点双向成对交换、全网树广播、共享链路和节点 33 路径。

每个场景比较单事件串行、批处理串行和 1/2/4/8 工作线程的完整事件及统计，并检查独立手算完成时间、每条树边的 flit 数和每周期资源占用。传输 ID 与输入次序刻意不同，检查仲裁确实跟随源扫描和事件插入顺序。

加 `--coarse-runner /absolute/path/coarse_runner` 可将小网格嵌入 coarse 的 5×8 网格，生成相同语义的输入，运行旧模型并逐项比较完整事件。此对照使用已有且记录哈希的 coarse 可执行文件；本轮只重新构建原生模型，没有重建 pyCircuit 编译链。

```sh
python3 designs/wse_parallel/tests/verify.py \
  --runner "$PWD/build-wse-parallel/wse_parallel_runner" \
  --stage prototype --output build-wse-parallel/check-prototype
python3 designs/wse_parallel/tests/verify.py \
  --runner "$PWD/build-wse-parallel/wse_parallel_runner" \
  --stage mesh40 --output build-wse-parallel/check-mesh40
python3 designs/wse_parallel/tests/benchmark.py \
  --runner "$PWD/build-wse-parallel/wse_parallel_runner" \
  --output build-wse-parallel/benchmark
```

测速关闭 trace，使用同一可执行文件和输入，轮换线程配置顺序。每配置丢弃前 2 次运行，再保留 7 次样本，报告中位数及范围。每个样本创建新的进程和系统，计时的 Step 循环内复用线程；系统构建与进程总时间另外保存。这是原型扩展性实验，不是跨 Reset 复用系统的稳态测试。正式采样应单独运行，避免并行构建和回归测试干扰。

实际执行记录及本轮结果见 [validation.md](validation.md)。后续优化优先减少一次语义动作所需的全局同步次数、扩大节点内的有效工作量；先保留上述一致性检查，再考虑放宽同源事件的并行限制。

本轮 mHC 前后处理代码槽、完整程序外部响应敏感性测试及八卡复现说明见 [mHC 前后处理验证](mhc_pre_post_code.zh.md)。
