# 有限代码驻留与完整程序边界

离散事件引擎已支持代码空间申请、装载和释放，并将 Engram WKV、六类 attention/index dense 投影，以及激活量化打包、Q 归一化、输出归一化的完整程序接入全模型导出器。B1、初始 S=127、一个 decode step 的完整 40 层及 LM head 已运行并通过对照。配置分别保留各次接入范围，默认配置保持此前版本。其余核程序的代码驻留仍待接入，整机容量状态保留为静态布局通过、运行时生命周期待完整核对。

## 为什么需要显式代码空间

离线清单覆盖 99 个完整原生程序、143 个不同 ELF 镜像。ELF 是编译后可加载的可执行文件。按原生构建保存的代码段大小核算，最大镜像为 3,085,956 B，不同镜像合计 36,268,096 B。每核预留的代码镜像区为 3,200,000 B，另计不可变表。

单个镜像能放入预留区，只证明一次装载可行。核在不同算子之间切换时，还需要明确哪些代码已驻留、何时可覆盖，以及装载占用的带宽。不同镜像大小相加也不等于同时驻留峰值。

`tests/kernel_code_catalog.py` 从封存的原生输入清单检查 source、ELF 和代码段大小文件的哈希，生成镜像与阶段、完整复合程序之间的映射。本轮使用的清单在 `docs/gates/logs/wse8-core-host-portfolio/native_code_catalog.json`。

## 实现与边界

`fast_runtime/reservations.py` 提供原子多资源申请：一次申请可以包含代码区和临时数据区，也可以覆盖不连续核组。所有资源都足够时才更新占用；否则申请排队，且不占住其中一部分。仲裁仅接收依赖已满足的操作，不把尚未就绪的低编号程序排在其他请求前面。

`fast_runtime/code_residency.py` 提供 `append_program()`，当前接受一个闭合、无环、单核的完整程序。外部输入依赖由调用者传入；程序内部不能再次申请缓冲或发起外部通信。这样可以在同一次申请中拿到完整数据工作区和代码槽，避免嵌套申请形成持有等待。

本轮采用明确的保守假设：每次启动都冷装载，整个程序独占一个代码槽，不保留跨启动代码缓存。加载按真实代码段大小向上对齐到 64 B，依次经过 HBM 读取、NoC 传输和 SRAM 写入。HBM 是高带宽存储器，NoC 是片上网络。只有写入完成后，入口计算才可就绪；释放等待全部程序末端完成。原生核局部时序模型中的取指和 SRAM 服务仍保留，代码从 HBM 搬入 SRAM 的装载是另一个物理阶段。

代码与数据共享现有有限资源和事件队列。每核代码容量显式配置为 `per_core_code_image_bytes`。镜像 backing 在每卡 HBM 中登记范围，相同镜像同范围可复用，不同内容的重叠范围会被拒绝。控制器暂取目标 die 的第一个 HBM 接口位置；这是可替换的映射假设，不改变每卡共享的 10 TB/s 带宽预算。

接入整机导出器时，仍需把代码 backing 放到权重及状态地址之后，并保留跨程序存活的数据缓冲。mHC 多核组合、router 的 panel/owner 和其他含中间通信的上下文需要各自确定申请与释放边界。不能把这些程序随意拆成独立阶段后宣称完整驻留已验证。

## 实际测试条件与结果

资源机制测试使用三个程序，依次映射到 core 0、core 0、core 1。每个程序占用一个 4096 B 代码槽和 2048 B 数据区，加载 512 B 代码。两个同核程序顺序完成，另一核允许重叠；代码写完之前计算不会开始，最后访问完成之前不会释放。将 HBM 首响应从 660 ticks 改为 7260 ticks、其余参数保持不变后，总时间由 88,170 ticks 变为 101,370 ticks，相关计算均后移，流量保持一致。1 tick 为 1/66 ns。

同一测试还检查了交叉资源申请、不连续核组、未来释放时间，以及旧 staging 申请与新统一分配器的兼容性。对于同一份仅含 staging 的计划，两条分配路径的全部开始/结束时间、流量、峰值占用和事件数一致。

完整程序测试使用此前与 SuperScalarModel 配对的 Engram 5-panel、6-panel 连续程序，保持其形状、数据类型、阶段顺序、本地 SRAM 服务和成本参数。两个完整程序在 core 0 排队，第三个 5-panel 程序在另一 die 的 core 34 并行。每次占用 3.2 MB 代码槽和 8 MB 临时数据区。三个代码装载共传输 6,742,080 B，HBM 与网络 payload 字节一致；对齐及每条链路的 wire 字节另由引擎统计。

测试逐个检查所有内部事件位于代码可见与释放之间，且镜像哈希、版本一致。加入装载后，各完整程序局部时长与封存预测的差值小于一个 33-tick NoC 周期；差值来自全局起点改变后的采样对齐。该测试复用了已有 SSM 对照，不产生新的原生核精度测量结论。

另外，当前引擎重放了全部 99 个封存程序的局部计划：294 个阶段配置、141 个复合配置的完整程序预测 ticks 均未改变。此项检查排除了新资源机制对原有局部时序预测的意外修改。正在运行的整体宿主测速仍使用冻结的旧运行时快照，二者的源码哈希分别保存。

## 重跑

在 worktree 根目录执行：

```bash
D="$(cd ../.wse-toolchains/wse8-decode && pwd)"
W=designs/wse_parallel
H=docs/gates/logs/wse8-core-host-portfolio
export PYTHONPATH="$W"
"$D/venv/bin/python" "$W/tests/code_residency_contract.py" \
  --output outputs/code-residency/contract.json
"$D/venv/bin/python" "$W/tests/code_program_lifecycle.py" \
  --portfolio "$H/corpus/portfolio.json" \
  --catalog "$H/native_code_catalog.json" \
  --program 93adb68503e9b7bf59f8 --program 0f1179d7f49a57d3253d \
  --output outputs/code-residency/engram
"$D/venv/bin/python" "$W/tests/core_host_portfolio.py" verify-model \
  --output "$H/corpus"
```

实际记录在 `docs/gates/logs/wse8-code-residency/`，包括完整事件计划、原始事件、summary 和验证结果。完整程序的 HBM 地址和镜像信息在 `engram/plan.json` 的 `code_backings` 中。测试输出明确保留 `full_decode_residency_validated: false`，后续整机接入完成后另行验证和出具性能结果。


## 完整 B1 decode 的 Engram 接入

新增配置 `configs/deepseek_v41_flash_1017_wse8_engram_code.yaml` 在原快速配置上开启 `engram_code_residency`。导出器把现有每卡 136 核、6.8 MB/core 的 Engram 临时空间申请扩充为代码与数据一起申请；连续 5/6-panel 计算及结果收集仍使用原依赖和操作编号。代码槽保守地持有到整组结果收集结束。

每卡 HBM 在原有布局末端增加两份对齐镜像，共 4,494,720 B。此次显式采用 port 0/router 36 作为代码来源，跨 die 目的核使用实际路由。一次只允许一份镜像处于读取到网络交付阶段：下一份 HBM 读取等待上一份网络交付完成。这个限制防止多个完整响应在源端无限积压；它是保守的整镜像分阶段服务假设，尚未建立控制器物理 FIFO 容量模型。代码 backing、队列中的描述符和实际传输字节分别记录。

完整运行使用 `synthetic full-shape`、B=1、S=127、steps=1、seed=1017，与此前基线保持相同模型、IR、决策和成本参数。新验证逐项比较了原来的 475,436 个操作：只有新增代码入口门控及原子资源声明，其他操作与依赖不变；200 个阶段配置、117 个复合配置及其出现位置完全一致，因此复用对应已通过的 SSM 精度证据。

| 项目 | 原基线 | 加入有限 Engram 冷装载 |
|---|---:|---:|
| 模型预测 decode 时延 | 954.8757465 ms | 978.9407225 ms |
| 时延变化 | — | +2.5202% |
| 新增 HBM / NoC payload / SRAM 字节 | — | 各 611,281,920 B |
| 每核代码槽峰值 | 未单独约束 | 3,200,000 B |

新运行的准备、模拟、绘图宿主时间分别为 5.476 s、6.347 s、0.538 s，全入口用时 14.254 s。记录时后台仍有离线原生 SSM 测速，因此这些用时是本次运行观测，不用于宣称优化加速比。整体核内宿主加速比仍由独立完整程序组合测量。

单次完整运行命令：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tools/run_decode.py all \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8_engram_code.yaml \
  --batch-size 1 --context-len 127 --decode-steps 1 --seed 1017 \
  --backend event-cost --value-mode synthetic \
  --output outputs/wse8-engram-code-b1
```

实际产物在 `docs/gates/logs/wse8-code-residency/decode-b1-bounded/`，其中 `comparison.json` 保存配置复用及逐操作对照，`bundle/code_residency.json` 保存每个物理核的代码来源和可见性映射；HTML、Perfetto 和 SVG 由同次执行事件生成。早先未限制源端镜像积压的探索运行保留在 `decode-b1/`，不作为当前策略结果。

## Dense 投影的有限代码装载

`configs/deepseek_v41_flash_1017_wse8_code.yaml` 同时开启 Engram 与 dense 代码驻留。Dense 包括 Q 的两级投影、窗口 KV、输出的两级投影和 index Q 投影，共 12 种实际原生镜像配置。镜像大小为 39,496–1,097,956 B，哈希和完整操作签名保存在 `fast_runtime/dense_code_images.json`。

每个 dense 分片在原 scratch 申请中同时取得完整代码槽。每卡另有一个动态代码传输名额，单位是 slot，不计为 SRAM 字节；只有数据与代码空间已经取得的程序才申请这个名额。它从 HBM 读取持有至目标 SRAM 写完，再允许下一份代码装载。目标核完成原生输出写回后释放 scratch 与代码，结果缓冲独立存活到收集结束。不同卡的装载、后续代码装载与先前程序计算均可重叠。这里每次启动均按冷装载计算；缓存复用和更高的加载并发度尚未验证。

为防止结果缓冲提前占满 staging 后无人能取得 scratch，导出器计算保守占用上界：同一请求取各层/步的最大输出保留量，同一卡的不同请求相加，再加该核最大的 dense scratch。B1 的最大组合为 268,544 + 6,963,200 = 7,231,744 B，小于 8,000,000 B，余量 768,256 B。这个检查利用同一请求层间和步间的既有串行依赖；超限配置会明确失败，需要另行限制请求接纳。

验证条件固定为 synthetic full-shape、B=1、S=127、steps=1、seed=1017。新计划保留原有 475,436 个操作的计算内容，只增加代码门控及资源声明。全部 200 个阶段配置、117 个复合配置和出现位置与已通过 SSM 对照的基线一致。完整 40 层及 LM head 排空，输出 token 不变；在新进程中重放导出 bundle，summary 和原始时序 trace 的内容哈希均一致。

| 项目 | 原基线 | Engram 冷装载 | Engram + dense 冷装载 |
|---|---:|---:|---:|
| 模型预测 decode 时延 | 954.8757465 ms | 978.9407225 ms | 1515.1328665 ms |
| 新增代码流量，HBM/NoC payload/SRAM 各自 | 0 | 611,281,920 B | 15,055,227,904 B |
| 已接入的 dense 启动次数 | 0 | 0 | 28,288 |

Dense 装载新增 14,443,945,984 B。这一策略使预测时延比仅接入 Engram 时增加约 54.77%；它体现冷装载、单来源端口和有限传输接纳的成本。代码装载是独立的系统假设，核内原生周期预测没有按此结果调整。每核代码槽峰值仍为 3.2 MB，原来的逐核容量表保持不变，新增镜像 backing 单独计入每卡 HBM。

本次宿主准备 6.169 s、模拟 9.968 s、绘图 0.601 s，总入口用时 19.357 s。后台仍有原生 SSM 测速，这些是运行时间记录，不作为受控加速比。PyPTO 在进程退出时报告 nanobind 引用泄漏警告，命令退出码为 0，IR、计划、模拟与验证产物均已生成；原始 stderr 保留在运行日志。

动态传输测试使用四个 512 B 镜像程序，每核代码槽 4096 B、staging 1024 B；第一项声明的 release 为 10 亿 ticks，其余为零。同卡名额峰值为 1，未来程序未阻塞已就绪程序，不同卡独立推进。额外的因果测试只把一个 dense activation 的依赖改回代码装载前的 acquire，验证器按预期拒绝。当前引擎对全部 99 个封存完整程序的局部预测 ticks 也保持一致。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tools/run_decode.py all \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8_code.yaml \
  --batch-size 1 --context-len 127 --decode-steps 1 --seed 1017 \
  --backend event-cost --value-mode synthetic \
  --output outputs/wse8-code-b1
```

实际产物在 `docs/gates/logs/wse8-dense-code/`：`decode-b1/comparison.json` 为完整逐操作对照，`visibility-contract.json` 为入口可见性测试，`decode-b1-replay/identity.json` 为独立重放。泳道、Perfetto 和 SVG 在 `decode-b1/`。代码覆盖仍限于上述两个程序族，B8 新策略尚待运行；本报告保留这两项为未完成。

## 请求归属核上的打包和归一化

`configs/deepseek_v41_flash_1017_wse8_owner_code.yaml` 在前述配置上增加 `owner_code_residency`。它覆盖 activation pack、Q norm 和 output norm：输入宽度 1280、5120、8192 的三种激活量化打包程序，以及 Q 归一化、输出归一化两种完整程序。五份镜像的代码段分别为 28,540、68,488、35,812、3,960、52,384 B。匹配条件包含算子类型、形状、输入与输出精度、布局和原生程序标识，原生 ELF、PyPTO source 与 manifest 哈希再次核对通过。

这些程序已有完整的单核申请、输入写入、原生读取、计算、写回和释放链。接入后，原 workspace 申请同时取得完整代码槽；原写回后释放两者。外部结果仍保留到原消费者完成。代码装载与 dense 共用每卡一个动态传输名额，公共装载器只负责 HBM→NoC→SRAM 和名额释放，完整程序边界由各接入模块检查。

容量检查将新增程序的 workspace 也纳入最大可运行空间，与提前保留的输出合计；B1 的最小余量仍为 768,256 B。B8、S=127、steps=3 的静态容量检查也通过，但尚不据此声明 B8 新策略的完整运行通过。

测试仍固定为 B=1、S=127、steps=1、seed=1017、synthetic full-shape。完整 40 层及 LM head 排空，新增 209 次装载、8,498,368 B 代码流量。原来的 200 个阶段配置、117 个复合配置及出现位置均未改变，输出 token 相同。新进程重放得到相同 summary 和时序 trace 哈希；在一个输入依赖上故意绕过代码可见性时，验证器拒绝该计划。公共装载器重构后，旧 dense-only 配置的完整 B1 summary 和 trace 也与重构前逐字节一致。

| 项目 | Engram + dense | 再加入 owner 程序 |
|---|---:|---:|
| 模型预测 decode 时延 | 1515.1328665 ms | 1511.4870505 ms |
| 新增代码流量，HBM/NoC payload/SRAM 各自 | 15,055,227,904 B | 15,063,726,272 B |
| 新接入 owner 程序次数 | 0 | 209 |

时延下降 3.645816 ms 来自有限接纳改变了共享资源的排队顺序。第 0 层的完整事件对照显示，Q 激活打包和窗口 KV 激活打包原本同时读取 owner SRAM；代码槽互斥后，两者顺序执行。Q 打包的计算段仍为 822,680 ticks，其 SRAM 读取区间从 3,491,928 ticks 缩短为 1,808,598 ticks，写回区间也缩短。随后 Q norm 完成时间后移约 1.445 ms，窗口 KV 投影完成时间提前约 3.403 ms，attention 输出完成时间最终提前 78.6 μs。这些区间存在重叠，不能相加作为总时延分解；它们用于解释当前仲裁规则下的具体变化，不构成普遍加速结论。

本次宿主准备、模拟、绘图分别为 6.695 s、10.435 s、0.645 s，入口总耗时 20.810 s。与此前一样，后台原生测速仍在执行，整体核内加速比使用单独的程序组合测量。当前引擎对全部 99 个封存完整程序的局部预测 ticks 再次核对，均未改变。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tools/run_decode.py all \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8_owner_code.yaml \
  --batch-size 1 --context-len 127 --decode-steps 1 --seed 1017 \
  --backend event-cost --value-mode synthetic \
  --output outputs/wse8-owner-code-b1
```

本轮证据位于 `docs/gates/logs/wse8-owner-code/`。`decode-b1/comparison.json` 保存逐操作和配置比较，`replay-identity.json` 与 `loader_refactor-identity.json` 保存两项完全一致性检查，`contention_diagnostic.json` 和 `layer0-{before,after}.json` 保存上述排队分析的原始事件。`tests/kernel_code_catalog.py --derived-catalog <path>` 现可复核已派生的镜像清单；完整命令及源码哈希随 `verification.json` 保存。其他程序族的代码映射继续列为未完成。

## mHC 连续程序：存储边界审计

以下是接入前保留的存储审计，运行时接入结果见下一节。`tests/mhc_storage_contract.py` 读取原生 manifest、ELF、实际 SRAM regions 和映射后的操作，核对源程序及所有原生输入文件哈希，再检查完整生产计划中的数据消费者。审计结果保留 `runtime_residency_implemented=false`。

这次审计纠正了两个容易遗漏的边界。第一，owner 兼任系数核时，系数投影、RMS 和 Sinkhorn 属于同一个连续 ELF，代码租约必须覆盖整个上下文。第二，24 个系数在 RMS 申请临时空间之前已经写入 gather buffer；RMS 输出、Sinkhorn 最终输出也都有各自的后续消费者，不能随某个内部阶段的 scratch 一起释放。

原生图中按 256 B 对齐的 RMS 数据区为 310,016 B，gather 区为 256 B，Sinkhorn 数据区为 60,672 B。其中最终输出占一个 256 B 区，逻辑数据是 24 个 FP32 值、96 B。最终布局为 pre（offset 0，16 B）、post（offset 16，16 B）、combine（offset 32，64 B）；后续 post 程序从 offset 16 连续读取 post 与 combine，共 80 B。

经过审计的持久布局从已有每核 4 MB workspace 中划出，每请求使用 82 个 256 B 槽，共 20,992 B：40 层×两个分支的 80 个最终结果槽、一个 raw gather 槽、一个 RMS mix 槽。每个结果槽保留至该请求最终 token 完成，跨 step 复用由实际反馈依赖保护。Sinkhorn 临时 staging 为 60,416 B；原有 RMS staging 预算暂保守保留，移至持久区的字节作为未用余量，不再重复提供给其他数据。

本次实际审计的是已有 B1、S=127、steps=1、seed=1017 的完整计划：

- 80 个 mHC 上下文、48 个生产物理起始核位置均有明确映射；13 个原生参考中，无 owner 系数的两个参考逐逻辑核 ELF 相同，因此允许在明确记录的 SoC 路由映射下复用这些镜像。实际位置与参考位置分别保存。
- 160 个最终结果消费者均有从生产者到输入写入的依赖路径，并有从消费到最终 token 的路径。
- 79 次 raw gather 复用、79 次 RMS mix 复用均找到前一次读取完成到下一次写入前置操作的路径。
- 系数 staging 和 RMS staging 按每核全部求和，再加 Sinkhorn 临时区和提前保留输出，最大为 860,672 B，小于 8,000,000 B。审计同时确认系数 staging 的释放位于 RMS admission 之前。

这份单步记录不证明跨 step 复用已运行；字段 `cross_step_reuse_observed=false` 保留该边界。这份审计本身不更新性能数字；下节记录随后接入执行器的区间、版本、workspace 有限占用和完整代码租约。

```bash
PYTHONPATH=designs/wse_parallel \
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tests/mhc_storage_contract.py \
  --portfolio docs/gates/logs/wse8-core-host-portfolio/corpus/portfolio.json \
  --catalog docs/gates/logs/wse8-owner-code/native_code_catalog.json \
  --bundle docs/gates/logs/wse8-owner-code/decode-b1/bundle \
  --output outputs/mhc-storage-contract-b1.json
```

实际记录为 `docs/gates/logs/wse8-mhc-code/storage-contract-b1.json`。其中的操作 ID、数据区地址、镜像哈希及依赖路径可直接回查所用原生参考和生产 bundle。

## mHC 连续程序：运行时接入与复测

`configs/deepseek_v41_flash_1017_wse8_mhc_code.yaml` 已把上述存储契约接入离散事件执行器。mHC 的 24 个系数程序及 owner 上连续执行的 RMS/Sinkhorn 共同申请所有参与核的代码槽，同时申请 owner 的 60,416 B Sinkhorn 临时空间。已有 coefficient/RMS 临时空间仍在原位置按需申请。完整镜像装载完成后才放行 residual 读取；最终 Sinkhorn 写回完成后释放代码与临时空间。

原生目录重新核验后得到 58 个不同 ELF、12 类 owner 角色。无 owner 系数的两份原生参考属于同一类，因此 13 份原生参考归并为 12 类；实际运行位置按生产布局映射，保留对应原生程序 ID。公共装载器新增显式 group 模式：每个目标核必须已包含在整个程序的代码申请中，才允许向该核加载镜像。

持久数据使用已有 workspace 中的 20,992 B/request。真实基址由常驻权重、代码、栈、staging 逐段累加得到，并核对 workspace 末端加通信区恰好等于 SWA 起点。状态账本以 4 B 为粒度记录有效版本：事务获得 SRAM 入口时登记，写完成时提交版本，读完成时解除占用。24 个 gather 写各自提交后，完整 96 B 才可读；同版本读可以重叠，未完成写与其他重叠访问冲突。版本取 `step*80+layer*2+branch`，覆盖同一步内暂存区复用和跨步结果槽复用。账本只检查有效性，不产生额外的算术结果或模拟延迟。

B1 条件固定为八卡、完整尺寸、B=1、初始 S=127、steps=1、seed=1017、synthetic 决策。与前一版 owner-code 配置相比，计算配置、决策和 token 不变，新增 80 个完整 mHC 上下文、1,983 次物理核镜像装载，HBM、NoC payload、SRAM 各增加 303,256,576 B。累计显式代码流量为 15,366,982,848 B。

| B1 检查项 | 实际结果 |
|---|---:|
| 完整 40 层和 LM head | 完成并排空 |
| 模型预测时延 | 1522.9974585 ms |
| 相对 owner-code 前一版 | 增加 11.510408 ms，约 0.762% |
| workspace 峰值，owner core | 20,992 B |
| 全核 staging 最大值 | 7,548,896 B / 8,000,000 B |
| 持久字段写入 / 读取 | 各 5,760 个 4 B word |
| 宿主准备 / 模拟 / 绘图 | 6.251 / 9.772 / 0.592 s |
| 完整入口宿主耗时 | 19.786 s |

对照脚本逐项核对原计划的 475,436 个操作，允许的变化限于代码门控、资源申请与明确的持久字段元数据。200 个阶段配置、117 个复合配置及各自出现次数保持不变；当前运行时重放全部 99 个完整局部计划的预测 ticks 也保持不变。新的状态字段不进入核计算配置键，其物理地址、版本和流量由单独的计划验证器及运行时账本检查。B1 新进程只读取 bundle 重放，summary 和 timed trace 哈希完全相同。

小测试使用 256 B workspace、四次独立 4 B 写、两次重叠的 16 B 读及一次新版本覆盖，SRAM 首响应为 660 ticks。启用/关闭账本时逐事件起止时间和流量相同。最后一个写未完成、旧版本读取、在途释放、同核地址重叠、偏离物理基址、持久字节多于计费服务字节均被拒绝。完整 B1 计划上的四项独立变异也被拒绝：绕过代码可见性、外层租约放错卡、结果版本错误、workspace 基址偏移。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tools/run_decode.py all \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8_mhc_code.yaml \
  --batch-size 1 --context-len 127 --decode-steps 1 --seed 1017 \
  --backend event-cost --value-mode synthetic \
  --output outputs/wse8-mhc-code-b1
```

实际产物在 `docs/gates/logs/wse8-mhc-code/`。`decode-b1/comparison.json` 保存完整对照，`persistent-state.json` 保存字级可见性测试，`visibility-contract.json` 保存整图变异测试，`native-catalog-validation.json` 核对实际 ELF/manifest/regions，`replay-identity-b1.json` 保存独立重放哈希。代码驻留覆盖当前扩展到 Engram WKV、dense、owner 打包/归一化和连续 mHC 系数路径；mHC pre/post 本身及其他程序族的完整代码生命周期仍需逐项接入。整体容量状态继续保留为部分运行时验证。

### 摘要 trace 的宿主内存处理

完整 B8 运行暴露了宿主记录器的额外成本：摘要模式原先先保存所有完成事件，随后才筛选展示窗口。新增代码操作后，展开计划达到 15,093,233 个操作、约 4.315 GB JSON；一次运行中的系统采样记录到 `33.8G` physical footprint（`sample` 的原始显示单位）。`ps` 当时约 3 GB 的 RSS 只表示当前驻留量，遗漏了压缩内存，不能据此判断没有内存压力。

摘要模式现在在完成事件处累计完整 request/step/layer 跨度和每卡流量，只保存原有展示窗口。被省略的事件仍检查起止时间和全部父依赖；窗口外的父完成时刻来自完整完成时间数组。保留规则和聚合函数由旧后处理与新流式路径共用，detail/none 接口保持原行为。最终 done 后释放已经复制的操作详情，网络 drain 仍按原事件处理源端所有权。

同一六节点用例覆盖了窗口外 SRAM/HBM 父节点、窗口内子节点、窗口外网络排空、跨卡传输和下一步 token。两种记录路径在 summary/detail/none 下的汇总和 trace 序列化结果完全一致。完整 B1 bundle 的新进程对照也得到相同 summary 和 timed trace 哈希。此次改变减少宿主保存的数据，不改变模型时间；B8 的同 bundle 重放结果见下一节。

宿主物理内存已读取为 25,769,803,776 B，即 24 GiB。`sample` 的 `G` 显示后缀在本报告中原样保留，不擅自换算为十进制 GB；单独测量的 Python peak RSS 使用准确 byte 数。

### 八卡三步结果与记录器收益

B=8、初始 S=127、steps=3、seed=1017、synthetic full-shape 的完整 `all` 运行已结束，每步完整调度 40 层及 LM head，24 个 token 完成。这份包含四类显式代码装载的计划共有 15,093,233 个操作。其中 mHC 有 1,920 个完整上下文、57,600 个显式持久访问，提交和读取各 138,240 个 4 B word，租约及事务全部排空。

| B8 三步项目 | 结果 |
|---|---:|
| 模型预测总时长 | 10026.0506025 ms |
| 全系统预测吞吐 | 2.393764 token/s |
| 每请求相邻 token 平均间隔 | 3008.622294 ms |
| 每卡 owner 的持久 mHC workspace 峰值 | 20,992 B |
| 任一核 staging 峰值 | 7,986,752 B / 8,000,000 B |
| 最大逐核静态 SRAM 预算 | 99,482,048 B / 100,000,000 B |
| 最大逐卡静态 HBM 预算 | 61,580,212,736 B / 128,000,000,000 B |

相对之前没有这四类显式代码装载的 B8 基线，预测时长增加约 36.994%。这是 Engram WKV、dense、owner 打包/归一化和连续 mHC 四类代码策略的合并影响，不能全部归因于 mHC。B1 中单独增加 mHC 的前后比较仍为上表所述约 0.762%。代码策略目前为每次完整程序冷装载、每卡一个装载名额，属于显式的保守假设。

旧记录方式的完整入口实测：准备 121.559 s、加载 20.303 s、模拟与记录 472.922 s、绘图 5.594 s，总计 903.981 s；其余时间用于序列化、整图验证等。流式摘要在同一 bundle 的独立进程重放中，加载 19.942 s、模拟与记录 263.554 s，重放入口总计 312.009 s。重放入口不重新准备或绘图，两个总计不直接相除。**相同模拟阶段实测加速为 1.794 倍，减少 44.3%**；新旧 summary 和 timed trace 的 SHA256 均一致。

B1 另做了两对串行、独立进程测量，每对先旧方式再新方式，均使用同一 bundle：10.038→9.215 s、9.838→9.326 s。按两次平均值计算，模拟阶段约加速 1.072 倍。第二对使用 Python `resource` 记录的进程峰值 RSS 为 1,952,890,880→1,295,056,896 B。B8 的一秒系统采样观察值为 `33.8G`→`20.1G` footprint；它与 peak RSS 属于不同口径，也不是两个进程结束时的完整峰值。

这些测量各自保留边界：B1 只有两对，B8 只有一对；旧 B8 在开发过程中运行，并受到已记录的内存压力影响，不据此给出统计置信区间。`time -l` 在工作负载结束后的资源查询因 `kern.clockrate` 访问限制报错，原始日志保留；模拟本身完成，时间来自入口生成的 JSON。第二对 B1 改用 `tests/measure_decode_replay.py`，成功读取准确的 peak RSS 字节数。

新流式实现还把 mHC 审计索引限定到实际需要的节点和后继。原操作对照顺序加载两份大计划，并对相同的规范化操作投影计算逐行 canonical JSON SHA256，避免同时保留两个多 GB 图；各局部成本配置及出现次数仍单独核验。

本轮机器可读结果为 `summary-stream-performance.json`、`stream-identity-b8.json` 及 `decode-b8/` 下的结果文件。HTML、Perfetto、SVG 使用已核对相同的事件数据，可直接查看 `decode-b8/swimlane.html`、`perfetto.json` 和 `overview.svg`。

```bash
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tools/run_decode.py all \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8_mhc_code.yaml \
  --batch-size 8 --context-len 127 --decode-steps 3 --seed 1017 \
  --backend event-cost --value-mode synthetic \
  --output outputs/wse8-mhc-code-b8
```

B8 的完整原操作对照已通过：11,410,225 个原操作的规范化摘要一致，294 个阶段配置、141 个复合配置及出现次数均与封存的 SSM 精度清单相同，逐项最大时延误差仍为 7.675%。`stream-identity-b8.json` 记录新旧执行 trace 的完全一致性；`render-contract-b8.json` 从 165,966 个保留事件核对了 568,158 个物理服务区间、193,914 条依赖和 17,360 条轨道。

独立 `verify` 入口发现并修复了前端频率表模块的路径依赖，现已分别在新进程中通过 B1、B8 验证。最新源码还重新执行了 B1 `all`：新导出的 plan、summary 和 timed trace 均与原 B1 相同；准备 6.309 s、模拟 9.323 s、绘图 0.583 s，总计 19.081 s。证据见 `latest-all-identity-b1.json`。

SVG 总览显示资源占用包络，包含提前申请、跨步保留到最终 token 的 workspace；逐操作运行和等待时间可在 HTML 中筛选。上述通过项仍限定在本次配置和已接入的生命周期范围，完整任务的代码、其他工作区与通信缓冲覆盖继续保留为未完成。
