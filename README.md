# wse-sim

## 无 HBM 的 64 卡解码仿真

**DeepSeek-V4.1-Flash-1017 每卡 Batch64，完整一步 Decode 为 22.385791 ms，主干前五层为 2.312080 ms。** 本次在 910B1 上运行离散事件仿真，包含 3 层草稿、40 层主干、输出投影、采样及全部服务排空。

| 版本 | 一步延迟 | 每用户 token/s | 每卡 token/s |
|---|---:|---:|---:|
| WSE 四处理单元（PE）校准版 | 22.385791 ms | 145.18 | 9,291.61 |
| 上一版 WSE 四 PE | 22.435659 ms | 144.86 | 9,270.96 |
| [DeepInfer 950DT 公开曲线](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/decode_pareto_ascend.png) | 约 24.784 ms | 约 131.13 | 约 8,373.83 |

WSE 仿真采用无预热的单步结果。950DT 的稳态吞吐取自官方曲线，按每用户每步平均输出 3.25 个 token 反推延迟。与这个参考点相比，WSE 预测延迟降低 9.68%，每卡吞吐提高 10.96%。

### 下载并查看泳道

下载 HTML 后用浏览器直接打开。两张前五层泳道来自同一次完整运行，均以整步开始为零点。

- [第 0 卡硬件泳道](resource_timeline.html)（约 29 MiB）可切换第 0～4 层，展开核和 PE 查看矩阵、向量、寄存器、片上存储及通信。文件内嵌全部 12,570,748 条事件，逐条核对了时刻、依赖及工作量。
- [64 卡阶段泳道](front5_timeline.html)展示各卡的注意力与混合专家（MoE）流水，共 640 个阶段。
- [逐层对比报告](snapshot/ep64-b64/latest/index.html) · [文字版](snapshot/ep64-b64/latest/comparison.zh.md) · [整步摘要](snapshot/ep64-b64/latest/summary.json) · [56 项验收](snapshot/ep64-b64/latest/verification.json) · [泳道核查](snapshot/ep64-b64/latest/lane_audit.json) · [逐核分配](snapshot/ep64-b64/latest/sram_placement.json)
- [SuperScalarModel 单核校准与算子泳道](snapshot/ep64-b64/latest/ssm_calibration.html)覆盖长序列注意力和专家计算。整步使用专家矩阵分块周期、门控激活及类型转换等校准项。注意力继续分阶段调度，片上存储访问单独计费，独立算子的整段访存周期不重复计入。

64 卡采用 64 路专家并行（EP64），全局共 4,096 个请求，上下文长度 131,072。每卡 4 个芯粒，每片 34 核，每核 4 个 PE，频率 1.65 GHz。高带宽显存（HBM）容量和带宽均为零。每卡提供 22 GB 片上静态存储（SRAM）和 220 TB/s 带宽，独享 1 TB 主机固态盘与 384 GB/s 主机到设备链路。压缩键值缓存（KV cache）、滑窗、专家和共享稠密权重常驻片上，编号 0、5、7 的三批查询保留展开的 KV。芯粒两两直连，每对每方向 10 TB/s。同机卡对单向 112 GB/s，跨机每卡和整机共享出口各 896 GB/s。

### 复现当前结果

在 910B1 仓库根目录运行下列命令。完整参数见[运行记录](snapshot/ep64-b64/latest/calibrated.args.json)。最后一条命令仅用于生成便于发布的单文件硬件图，需 Node.js 20 或以上版本。

```bash
bash snapshot/ep64-b64/run_nohbm_fast.sh ssm-step outputs/ssm-b64
python3 designs/wse_parallel/tools/audit_pe4.py outputs --run ssm-b64
node --max-old-space-size=4096 designs/wse_parallel/tools/pack_timeline.mjs outputs/ssm-b64/resource_timeline.html outputs/ssm-b64/packed.html
```

### 历史对照

| 运行范围 | 主干第 0 至 4 层 | 第 0 卡硬件流水 | 64 卡阶段总览 | 仿真源码 |
|---|---:|---|---|---|
| 早期完整解码步内截取 | 3.592223 ms | [硬件泳道](https://github.com/bobobobo271/wse-sim/blob/997b4511a4dbd72e83362e1253c83ffbfe7a09b4/resource_timeline.html) | [阶段泳道](https://github.com/bobobobo271/wse-sim/blob/997b4511a4dbd72e83362e1253c83ffbfe7a09b4/front5_timeline.html) | [997b451](https://github.com/bobobobo271/wse-sim/tree/997b4511a4dbd72e83362e1253c83ffbfe7a09b4) |
| 前五层独立运行 | **3.013950 ms** | [硬件泳道](snapshot/ep64-b64/standalone-front5/resource_timeline.html) | [阶段泳道](snapshot/ep64-b64/standalone-front5/front5_timeline.html) | [8d7e2ea](https://github.com/bobobobo271/wse-sim/tree/8d7e2eafb0e286b881f85c89e109961de7644273) |

- 独立五层的[摘要](snapshot/ep64-b64/standalone-front5/summary.json)、[验收记录](snapshot/ep64-b64/standalone-front5/verification.json)和[逐核分配](snapshot/ep64-b64/standalone-front5/sram_placement.json)
- [存储方案和历次实验记录](designs/wse_parallel/fixed_ep64/nohbm-plan.zh.md)

### 在 910B1 上运行其他配置

下文的 `latest` 是早期完整一步的基础参数组，保留供各方案叠加选项。当前发布结果使用 `ssm-step`。

在服务器的仓库根目录执行。除原项目依赖外，加速版需要 Cython 3、setuptools 和支持 C++17 的编译器。验证环境使用 Python 3.12.14、NumPy 2.5.5、Cython 3.3.2、setuptools 84.2.1 和 GCC 10.3.1。两条命令分别运行独立五层和完整一步，请为每次运行指定新的输出目录。

```bash
bash snapshot/ep64-b64/run_nohbm_fast.sh standalone-front5 outputs/fast-five
bash snapshot/ep64-b64/run_nohbm_fast.sh latest outputs/fast-step
```

脚本会编译调度器、校验输入、运行仿真、生成泳道图并执行验收。设置 `WSE_NATIVE_SCHEDULER=0` 可使用当前代码的 Python 路径，跳过编译。加速版仍逐个预订资源和计数，只有需要写入流水的卡和链路才构造完整的事件详情。静态缓存只保存路线、消息大小和固定的计算成本。队列、通信槽和资源空隙按本次运行的状态计算。

`summary.json` 中的 `host_seconds` 记录从模型初始化到仿真结束的服务器用时，包含运行期间的流水采集，另计编译、渲染和验收。硬件模型时间是 `model_ticks / 66000000` 毫秒。

同一配置的两次运行可用以下命令比较。工具核对摘要（排除服务器用时和源码指纹）、逐核 SRAM 分配、流水清单，以及第 0 卡前五层解压后每条记录的内容和顺序。两个目录都要有原始的 `front5_resource_capture/layer_*.jsonl.gz`，仓库发布的 HTML 和摘要无法替代原始流水。

```bash
python3 designs/wse_parallel/tools/check_simulator_equivalence.py outputs/reference-five outputs/fast-five
```

### 在完整布局上筛选算子

以下命令沿用同一份 40 层权重、全部压缩历史和两批展开后的键值缓存。前两条只跑主干第 0～4 层，不执行草稿。第三条只用第 0 卡分层计时，保留跨层缓存，每层结束后排空服务。它包含注意力和共享专家，排除了路由专家、跨卡通信、采样以及嵌入和 Engram 的耗时。完整吞吐请用最后一条命令验证。

```bash
bash snapshot/ep64-b64/run_nohbm_fast.sh layout-front5 outputs/layout-five
bash snapshot/ep64-b64/run_nohbm_fast.sh reuse-front5 outputs/reuse-five
bash snapshot/ep64-b64/run_nohbm_fast.sh probe outputs/probe
bash snapshot/ep64-b64/run_nohbm_fast.sh reuse-step outputs/reuse-step
```

后三条命令启用同层多批次权重复用、跨层索引复用、滑窗多播、短索引分级归并和索引查询多播。第 24、28、32、36 层的每个分片只有 128 个候选，每个候选都保留分数和原始位置。各芯粒先把每行 4,096 个候选归并成 512 个，再从四份结果里选出全局前 512 个。候选数量、显式位置、工作区和通信都计入模型。这里验证的是调度和数据量，未做模型数值推理。

### 验证草稿、索引和专家流水

在 910B1 的同一环境中运行。下列四种模式都使用完整模型的驻留布局，包含 3 层草稿的存储预算。日常修改先跑相关的局部检查，再跑 64 卡前五层。多项改动筛选完后再验证整步。

| 命令中的模式 | 执行范围 | 主要核对内容 |
|---|---|---|
| `pipeline-probe` | 第 0 卡，逐层运行注意力和共享专家 | 第 0～39 层及草稿三层的时长、读写量与缓存版本 |
| `probe-draft` | 64 卡，草稿三层至置信度采样 | 路由专家贡献数、三位置滑窗、跨卡路由 |
| `pipeline-front5` | 64 卡，主干第 0～4 层，冷启动 | 同布局下五层独立用时与硬件流水 |
| `pipeline-step` | 64 卡，草稿、主干、采样和状态更新 | 总吞吐、逐层结束时刻、存储容量和数据依赖 |

```bash
bash snapshot/ep64-b64/run_nohbm_fast.sh pipeline-probe outputs/pipeline-probe
bash snapshot/ep64-b64/run_nohbm_fast.sh probe-draft outputs/pipeline-draft
bash snapshot/ep64-b64/run_nohbm_fast.sh pipeline-front5 outputs/pipeline-five
bash snapshot/ep64-b64/run_nohbm_fast.sh pipeline-step outputs/pipeline-step
```

草稿专家按原有 64 列分片解包权重，多个输入批次复用同一批解包结果。草稿每个请求有三个位置，192 行按六批 30 行和一批 12 行处理。先从每个请求的滑窗读取 128 行旧记录，按需多播，再追加三个新位置。主干提前启动的专家只把上投影解包结果保留到后续批次，另外两组投影仍需等待普通暂存区释放。

第 20 层在完整打分后，每 8 个分数取一次最大值。每行从 16,384 个块中选出 2,048 个块，按编号排序，使用原候选工作区中的 2 MiB 存放 256 行编号。第 24、28、32、36 层先读编号，再取 16,384 个键。两个独立缓冲区各处理 32 行，每核分两次解包共 128 个键。索引代价沿用原向量模型，排序按每编号 11 次操作估算。仿真检查事件和字节数，未执行真实张量排序或精度验证。

`host_seconds` 适合比较同一工作负载在服务器上的运行时间。比较两次调度器实现时，固定同一算子配置，用上面的等价检查工具比对摘要、逐核布局和五个解压后的流水文件。比较算子方案时，以各阶段结束时刻之差分摊一步耗时。首卡就绪到末卡完成的区间会跨层重叠，不能直接相加。

### 复现早期无 HBM 对照

在仿真服务器上使用历史对照表中对应的源码提交，进入仓库根目录。使用已安装项目依赖的 Python 环境和 Bash 4 以上版本。下例运行完整一步。独立五层请选择 `8d7e2ea`，并将 `profile` 改为 `standalone-front5`。

```bash
set -e
profile=latest
snap=snapshot/ep64-b64
out=outputs/nohbm-b64-$profile
export PYTHON=python3 PYTHONPATH="$PWD/designs/wse_parallel"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$snap/nohbm-inputs" && sha256sum -c sha256.txt)
mapfile -t opts < <(sed "s|^trace.input.json$|$snap/nohbm-inputs/trace.input.json|;s|^hot.input.json$|$snap/nohbm-inputs/hot.input.json|" "$snap/$profile/options.txt")
bash "$snap/run_nohbm_front5.sh" "$out" designs/wse_parallel/configs/fixed_ep64/nohbm-ssd.json "${opts[@]}"
if [[ $profile == latest ]]; then
    "$PYTHON" designs/wse_parallel/tools/report_b64_full_step.py --run "$out"
else
    "$PYTHON" designs/wse_parallel/tools/verify_nohbm_front5.py --run "$out" --baseline "$snap/$profile/summary.json"
fi
```

原始选项按运行顺序保留，重复指定的展开批次数和批次编号以最后一组为准。`latest/options.txt` 末尾的 `--full-step` 启用完整解码步。直接调用 `snapshot/ep64-b64/run.sh` 会使用原 HBM 基线。摘要沿用旧字段名 `direct_hbm_stats`，在本次无 HBM 运行里它与 `no_hbm.sram_backing` 相同。检查配置请看 `hardware.no_hbm`、`hardware.hbm_bytes_per_card`、`hardware.hbm_Bps_per_card` 和 `memory.per_card_hbm_bytes`。

## 八卡仿真框架

八卡 WSE 上 DeepSeek-V4.1-Flash-1017 decode 的离散事件仿真框架。
这是 **2026-12-02 的在研进度快照**，由 pyCircuit 的 `designs/WSE_parallel`
基线及本地 `codex/wse8-decode` 改动独立导出，保留原目录结构。

默认快速路径采用组件成本模型；SuperScalarModel（SSM，核指令时序模拟器）
用于离线精度验证。原生 C++/GFSIM WSE 后端及核耦合入口也保留。
PyPTO 生成真实计算 IR；完整尺寸测试采用合成数据/决策，缩小尺寸数值闭环单独验证。

## 冻结进度

| 项目 | 已取得的证据 |
|---|---|
| 完整尺寸 | 八卡，40 层及 LM head；B=1 单步、B=8 三步，初始 context_len=127，seed=1017 |
| 核内精度 | B8 清单含 294 个阶段配置、141 个复合配置，逐项误差 <10%，最大 7.6752% |
| 核内宿主测速 | 99 个去重完整程序各一次，原生核回调 4945.431 s / 快速时序窗口 0.024173 s，约 204585 倍 |
| 最新 B8 时序 | 模型预测 9.696856 s，24 token；宿主模拟 264.558 s，准备 72.260 s、加载 20.257 s、绘图 5.274 s |
| 多核地址映射 | 相同 ELF、不同非零输入，跨 die/跨卡 SwiGLU 和完整 FP4 K5120/N32 分片；4 组双核测试，最大时延误差 0.26508%，输出精确、事务排空 |

测速不包含快速侧功能 oracle，也不是按完整 decode 调用次数衡量的端到端加速比。
模型时延是配置及假设下的预测，并非硬件实测。完整尺寸数据为 synthetic full-shape；
官方权重生成质量尚未验收。

### 尚未完成

- routed/shared expert 完整程序的代码装载、多播和释放生命周期接入。
- 其余算子的代码、工作区和通信缓冲生命周期核对；全目标仍未标记完成。
- 本轮多核地址适配已验证四组真实程序，尚未完成全部原生程序的适配器回归。
- 新机器从零安装依赖后的完整构建尚未复验。本快照是进度保存，不是已验证的独立安装发行版。

精度清单中 `all_latency_configs_passed=true` 和 `passed=false` 并存是有意保留的：
前者是核内时延项通过，后者保留整体验收未完成状态。

## 目录与证据

- [框架及历史验证说明](designs/wse_parallel/README.md)
- `designs/wse_parallel/frontend/`、`kernels/`：PyPTO、lowering 和核程序生成。
- `fast_runtime/`：组件成本、共享资源、依赖、容量及事件调度。
- `src/`、`include/`、`cosim/`：原生 WSE 和真实 SSM 接口。
- `tests/`、`tools/`、`configs/`：验证、统一入口和硬件配置。
- [冻结进度及运行条件](snapshot/progress.json)、[核内宿主测速](snapshot/core-host-speedup.json)、[多核地址精度](snapshot/multicore-address-accuracy.json)。
- `snapshot/operator-inventory-{b1,b8}.json.gz`：保留逐配置结果和对应关系的完整压缩清单。
- [源码清单及依赖状态](snapshot/source-manifest.json)：源 commit、分支、每个源码文件的 SHA-256。

![最近一次 B8 三步模型时间总览](snapshot/overview.svg)

历史报告中的绝对路径和 `docs/gates/logs/` 指向原工作区的原始证据。
Git 中保存源码、配置、压缩验证清单、关键摘要和上面的两份 HTML。大型 ELF、全量 Perfetto trace、权重和工具链保存在各自的运行及依赖目录。

## 在现有依赖环境重跑

从本仓库根目录运行；`D` 指向已有冻结依赖目录。生成新输出目录，避免覆盖历史 bundle。

```bash
D="$(cd ../.wse-toolchains/wse8-decode && pwd)"
export PYTHONPATH="$D/pypto/python:designs/wse_parallel:designs/wse_parallel/frontend:designs/wse_parallel/kernels:designs/wse_parallel/tests"
"$D/venv/bin/python" designs/wse_parallel/tools/run_decode.py all \
  --deps-root "$D" \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8_mhc_owner_code.yaml \
  --backend event-cost --fidelity fast --value-mode synthetic \
  --batch-size 8 --context-len 127 --decode-steps 3 \
  --seed 1017 --trace-level summary --output outputs/wse8-snapshot
```

`export / simulate / render / verify` 支持分阶段执行，详见入口 `--help`。
新机需另外准备 PyPTO、SSM、独立 GFSIM、官方模型源码/权重头元数据及编译工具链。
版本见 `snapshot/source-manifest.json`、`snapshot/model_sources.json` 和
`designs/wse_parallel/dependency.lock.json`。

`snapshot/ssm-working-tree.patch` 是相对固定 SSM commit 的**累计补丁**，
包含源码树中已有两份局部补丁及后续修正；恢复时只在干净的指定基线上应用一次，
不要与局部补丁重复叠加。`snapshot/ssm-additions/` 保存对应新增语义说明。
原构建脚本具有本地工具链路径约定，跨机器安装仍需适配并验证。

## 轻量快照检查

沿用上述 `D` 环境（本次 Python 3.14.7）；请勿使用旧系统 Python。

```bash
mkdir -p outputs
PYTHONPATH=designs/wse_parallel "$D/venv/bin/python" designs/wse_parallel/tests/summary_stream_contract.py --output outputs/summary-stream.json
PYTHONPATH=designs/wse_parallel "$D/venv/bin/python" designs/wse_parallel/tests/persistent_state_contract.py --output outputs/persistent-state.json
```

这些检查分别验证摘要流式采集等价性、有限状态存储及完成后可见性；不代替完整 decode 和原生核精度测试。

保留 pyCircuit 的 BSD-3-Clause 许可及上游归属。外部依赖遵守各自许可证。

## 64 卡 WSE-lite / 950DT 比较分支

`wse-sim_vs_950DT` 新增独立的分析级入口 `tools/run_comparison.py`，覆盖固定
nextn=3 的 draft + target verification，并输出原生分层 Perfetto。
本轮采用白皮书峰值、显式效率假设和资源预约；与上面的八卡 SSM 校准结果分开报告。

- [比较入口与复现说明](designs/wse_parallel/comparison/README.zh.md)
- [参数、放置和建模边界](designs/wse_parallel/comparison/assumptions.zh.md)
- 运行产物目录：`outputs/comparison/`，不纳入 Git。

固定 EP64、8台×8卡mesh及服务器路由器互联的六点入口见
[`designs/wse_parallel/fixed_ep64/README.md`](designs/wse_parallel/fixed_ep64/README.md)。
该入口使用用户指定10 TB/s跨Die链路；server内任意两卡单向56 GB/s，
每卡7个内部端口和8个外部端口，8张卡共同竞争448 GB/s/server/方向的外部出口。
Die内采用8×5二维mesh，SRAM独立收发、经共享网络路由；不执行部署搜索。

### 验证芯粒内候选键读取

`local-*` 使用完整驻留布局。第 20 层的索引键在每个芯粒保留一份副本，四个存储核各保存 17 字节的列分片。每张卡从原候选归并区划出 108,134,400 字节，包含副本、对齐和两组请求缓冲。历史键假定在预填充阶段就位。解码时，新键与原始历史一起更新，选择编号可用且暂存区释放后，再提前读取候选键。查询投影只在草稿层和四个候选打分层提前。这里按连续分片估算片上读写与路由开销。

在 910B1 的仓库根目录运行。第一条核对 43 层单卡局部算子，第二条检查 64 卡前五层，第三、四条比较第 20～24 层，最后一条测量三层草稿。全部通过后，可用 `local-step` 运行完整一步。

```bash
bash snapshot/ep64-b64/run_nohbm_fast.sh local-probe outputs/local-probe
bash snapshot/ep64-b64/run_nohbm_fast.sh local-front5 outputs/local-five
bash snapshot/ep64-b64/run_nohbm_fast.sh pipeline-candidates outputs/before-candidates
bash snapshot/ep64-b64/run_nohbm_fast.sh local-candidates outputs/after-candidates
bash snapshot/ep64-b64/run_nohbm_fast.sh local-draft outputs/local-draft
```

第 20～24 层对照把第 19 层输出和残差系数设为零时刻可用。仿真从空闲的硬件资源开始，沿用完整模型的路由顺序，连续执行五层注意力、共享专家、路由专家及卡间通信。对照时核查 `candidates.json` 中的末卡完成时刻、候选条数、各算子计算量及专家贡献行数。这段计时含第 20 层副本更新和第 24 层首次复用，不能直接替代整步吞吐。

### 比较片上权重分片传输和跨层预取

`packet-*` 沿用 `local-*` 的候选键副本和完整模型布局。每次最多搬运 512 KiB 权重，各包分别预订源核、链路和目的核，矩阵乘法等所有分片到齐后启动。每张卡额外保留一批展开后的键值缓存（KV），三批的编号为 0、5、7。第 0 批与 Engram 投影暂存区分时复用。第 14 层开始投影前，每卡要等齐第 13 层八个头组的最后一次读取。第 14 层的 KV 写入再等待 Engram 门控完成。

`ordered-*` 在上述配置上提前搬运主干第 5～9 层的非本核稠密权重。仿真器先为上一层的专家计算和通信排好时间，在目标核最后一次使用旧权重后，从空闲时段中安排下一层的传输。每个分片第一次用于计算时核销预取，后续使用才计为复用。整步验收检查预取字节数和首次使用字节数是否相等。

在 910B1 上先比较同一窗口的不同模式。各窗口从原模型重建索引的位置起算，入口残差和混合系数在零时刻就绪，入口前没有资源排队。窗口之间有重叠，请分别比较末卡完成时间。前五层模式只运行主干第 0～4 层，不向第 5 层发起预取。整步模式还会执行三层草稿、采样和状态更新。

```bash
bash snapshot/ep64-b64/run_nohbm_fast.sh packet-probe outputs/packet-probe
bash snapshot/ep64-b64/run_nohbm_fast.sh packet-draft outputs/packet-draft
bash snapshot/ep64-b64/run_nohbm_fast.sh packet-front5 outputs/packet-front5
for variant in local packet ordered; do
    for window in early engram; do
        bash snapshot/ep64-b64/run_nohbm_fast.sh "$variant-$window" "outputs/$variant-$window"
    done
done
for variant in local packet; do
    bash snapshot/ep64-b64/run_nohbm_fast.sh "$variant-late" "outputs/$variant-late"
done
bash snapshot/ep64-b64/run_nohbm_fast.sh ordered-step outputs/ordered-step
```

`early` 对应第 2～9 层，`engram` 对应第 8～15 层，`late` 对应第 20～24 层。三者均输出 `window.json`，包含各层结束时刻、算子计算量、权重流量、资源占用率和专家贡献行数。比较仿真器本身的速度时，固定模式、输入和采集范围，用 `check_simulator_equivalence.py` 核对两个五层目录。

### 提前复用注意力的 KV 暂存区

`handoff-front5` 使用 `packet-front5` 的完整布局。每个暂存区各自跟踪八个头组的读者。所有头组完成注意力加权求和归并后，下一批即可往这个区里写压缩 KV。保留版本要等上次索引选择发布，原有滑窗、投影和路由仍按各自的依赖执行。`handoff-step` 保留 `ordered-step` 对第 5～9 层的权重预取。以下命令在 910B1 的仓库根目录执行。

```bash
for mode in packet-front5 handoff-front5 handoff-early handoff-engram handoff-late; do
    bash snapshot/ep64-b64/run_nohbm_fast.sh "$mode" "outputs/$mode"
done
for mode in packet-tail handoff-tail both-tail; do
    bash snapshot/ep64-b64/run_nohbm_fast.sh "$mode" "outputs/$mode"
done
```

`tail` 连续运行第 20～39 层。第 24、28、32、36 层要读取第 20 层产生的候选编号。`packet-tail` 等待整块暂存区释放，`handoff-tail` 提前读取已选中的压缩 KV，`both-tail` 同时提前读取滑窗历史。比较同一窗口的 `window.json` 时应同时检查各层完成时刻、专家贡献行数、索引和 KV 计数、权重传输、矩阵运算量及解包开销。窗口从无先前排队的状态开始，多个窗口有重叠。

本轮 910B1 上，原始独立五层配置 `standalone-front5` 的服务器用时为 431.06 秒，模型时间为 3.013950 ms。完整布局的 `handoff-front5` 用时 436.37 秒，模型时间为 3.116832 ms。两次都含原始流水采集，编译、渲染和验收另计。完整一步已经验收的 `ordered-step` 用时 2,767.37 秒，模型时间为 35.026620 ms。此整步采用提前复用 KV 暂存区之前的版本。

### 提前准备下一块路由专家输入

在 910B1 的仓库根目录运行以下命令。同名 `handoff-*` 模式提供对照，两个版本都按完整模型分配片上存储。

```bash
for mode in stream-front5 stream-early stream-engram stream-late stream-tail; do
    bash snapshot/ep64-b64/run_nohbm_fast.sh "$mode" "outputs/$mode"
done
```

路由专家有两套交替使用的暂存区。上一块完成门控激活和多播后，下投影只读独立的激活区。这时可以复用输入区及门控临时区。收到下一块 32 行输入后，各核每次解包 16 行。下一块矩阵计算仍要等全部输入就绪、旧输出写完。草稿层和提前借用注意力空间的首块沿用原调度。

每卡 64 个请求、64 路专家并行，完整布局的独立五层由 3.116832 ms 降至 3.030155 ms。第 2～9、8～15、20～24、20～39 层的独立窗口分别为 6.188742、6.099979、4.009429、15.073690 ms。窗口相互重叠，单层用时受前一层排队状态影响。第 5、9、39 层各有一次回退，最大的为 10.09 微秒。分块后，两块输入共用一次权重读取的机会减少，仿真保留了额外的片上读写。完整解码可用 `stream-step`，上述数字来自窗口测试。

仿真器对单包传输直接计算收发字节，分开缓存不同大小的片上通信路径。跨服务器发送路径按源端复用，接收路径还按到达交换路由器的传播时间区分。每次都重新查询空闲时段并预订链路。比较版本时请固定运行模式和采集范围，保留两次原始流水进行等价性检查。

### 主干专家输入双缓冲和跨层权重预取

在 910B1 的仓库根目录运行。筛选算子时先用 `balance-front5`，再按改动涉及的层选择连续窗口。完整仿真用 `balance-step`，输出目录需要另取新名。

```bash
bash snapshot/ep64-b64/run_nohbm_fast.sh balance-front5 outputs/balance-five
for mode in balance-early balance-engram balance-late balance-tail balance-draft; do
    bash snapshot/ep64-b64/run_nohbm_fast.sh "$mode" "outputs/$mode"
done
bash snapshot/ep64-b64/run_nohbm_fast.sh balance-step outputs/balance-full
```

主干专家矩阵乘法在只有一块常规 32 行输入时交替使用两块输入缓冲。每块输入占 32 KiB，两个权重块和累加器合计 144 KiB，总计 208 KiB，低于单个处理单元的 256 KiB 寄存器预算。下一次读取须等对应槽位的上次矩阵计算结束。累加还要等上一块归约维度的计算或上一组输出写回。16 行尾块、两块共用权重、提前借用注意力缓冲的首块及草稿层均沿用原调度。

第 5～9、14 层的注意力输出投影按四个芯粒分成四组。每核计算 160 列，每组处理 2,048 个输入通道。模型计入片上多播、目标写入和四份单精度部分和的归并。第 5～9 层沿用整组预取。第 20～39 层中，如果本核的权重放在其他核上，上一层的最后一个读者释放本核暂存区后即可搬运下一层权重。当前放置下，第 25 层起有这类搬运。草稿层只预取第 41、42 层权重。所有搬运都从片上静态随机存储器（SRAM）发起。

新模式沿用 `stream-*` 的布局和路由。独立前五层保留全部 43 层的存储预算。第 2～9、8～15、20～24、20～39 层窗口分别对应 `early`、`engram`、`late`、`tail`。草稿窗口从第 40 层运行到置信度采样。比较各版时请固定每卡请求数、输入文件、路由、采集范围和模型布局。窗口有重叠，完整延迟以整步排空为准。

2026 年 12 月 16 日在 910B1 验证，`balance-step` 的冷启动整步为 33.490688 ms，按每步每请求 3.25 个输出 token 折算为每卡 6,210.7 token/s。该次仿真用时 2,760.95 秒，含前五层流水采集，编译、验收及渲染另计。按每层末卡完成时间与前一层末卡完成时间的差值计算，主干第 1～39 层均未超过上一轮 `ordered-step`。两次整步之间还包括 KV 暂存区提前释放和专家输入分块的改动。

`balance-front5` 独立运行的模型时间为 3.003776 ms。在相同参数下，复用通信线路上的资源对象、缓存未变化的缓冲槽释放时间并精简采集后，服务器用时由 416.76 秒降至 381.53 秒。两版 207,063,665 个事件、逐核放置和第 0 卡及相关链路 3,549,941 条流水记录一致。完整一步在这些仿真器改动前启动，整步内截取的前五层为 3.108845 ms。以上结果与文首两个历史快照分别计时。

### 四芯粒直连的 64 卡无 HBM 整步仿真

在 910B1 的仓库根目录运行。前两条固定最新的索引刷新和滑窗调度，只改变芯粒间互联。第三条使用原有 `balance-step` 的算子配置和新互联。单独看前五层可用 `direct-front5`。

```bash
bash snapshot/ep64-b64/run_nohbm_fast.sh refresh-step outputs/refresh-chain
bash snapshot/ep64-b64/run_nohbm_fast.sh direct-step outputs/refresh-direct
bash snapshot/ep64-b64/run_nohbm_fast.sh direct-balance-step outputs/balance-direct
```

`--die-io-full-mesh` 为每个芯粒设置一个独立进出口。34 个核各有直达本地进出口的收发通道，通道线速取每核 SRAM 带宽，每端传播 0.5 ns。四个进出口两两直连，每对每方向共享 10 TB/s，单跳传播 4 ns。进出口假定内部无阻塞，三个方向可并行。片内通信仍用 8×5 网格，卡间仍走 R39。仿真计入收发两端的 SRAM 操作、64 字节传输单元中的 52 字节载荷和实际链路争用。

每卡 64 个请求，64 卡专家并行，单次冷启动。2026 年 12 月 16 日，`refresh-step` 和 `direct-step` 的完整一步分别为 33.092369 ms 和 28.371952 ms。单独保留上一轮算子配置的 `direct-balance-step` 为 28.551456 ms。完整一步包含三层草稿、40 层主干、采样和状态更新。打开本次输出目录下的 `resource_timeline.html`，展开 Card 0 → Interdie 可查看前五层的核接入通道与跨芯粒链路。

### 在 910B1 上对齐 DeepInfer 路由专家的计算精度

`fp8-step` 沿用四芯粒全互联的 `direct-step` 配置，增加 `--deepinfer-expert-fp8 snapshot/ep64-b64/fp4_fp8_probe.json`。这个选项只影响混合专家（MoE）中的路由专家。主干和草稿的 Gate、Up、Down 都按带分组缩放的 FP8 乘法、FP32 累加建模，输出转回 BF16。共享专家、路由、注意力和卡间传输格式保持原样。以下命令在 910B1 仓库根目录执行，已有完整的 `direct-step` 结果可直接作为对照目录。

```bash
bash snapshot/ep64-b64/run_nohbm_fast.sh fp8-step outputs/experts-fp8
python3 designs/wse_parallel/tools/compare_routed_fp8.py outputs/refresh-direct outputs/experts-fp8
python3 designs/wse_parallel/tools/render_expert_comparison.py outputs/experts-fp8
```

对照工具读取两份完整结果及原始采集文件，逐项检查配置、逐核放置、键值缓存计数、共享专家工作量和路由专家矩阵运算量，再用每条矩阵事件的两个操作数大小和浮点运算量反推分块形状，核对服务时间。打开 `outputs/experts-fp8/resource_timeline.html`，选择第 0～4 层和专家操作，点击“定位首个事件”查看矩阵单元、向量单元和片上存储器的时序。

专家权重以 MXFP4 格式常驻，每 32 个 4 位权重带 1 字节缩放因子。向量单元展开为 MXFP8 后，每组由 17 字节变为 33 字节。激活沿用相同的 32 元素分组。主干直接使用已分发的 MXFP8 激活，草稿在接收端量化。主干每个核持有连续 144 列，SwiGLU 门控激活后，偶数分片将最后 16 列交给相邻奇数分片。各对分片分别量化 128 和 160 列，再多播给组内 16 核。草稿使用原来的 64 列分块。两种路径都计入部分行补齐、缩放因子、片上读写和网络服务。

模型依据 DeepInfer 锁定的 [DeepGEMM-Ascend 权重转换](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_moe.hpp#L459-L468)和[矩阵输入及累加类型](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_moe.hpp#L579-L581)。仿真保留原来的权重预取、双缓冲、矩阵启动开销、16 行尾块和累加方式。MXFP8 缓存使用原有地址空间，实际读写按 33 字节一组计费。每个向量处理单元转换 1,024 个权重的 19 周期取自已有的 SuperScalarModel 探针，四个处理单元并行。仅使用探针的转换参数。矩阵单元按每核 FP8 峰值 54.0672 TFLOPS 和 55% 效率估算，激活量化沿用每元素 6 次等效操作的假设。硬件摘要中的 `routed_expert_fp8` 描述这条专家路径，`fp4_compute_dtype` 仍是通用算子的默认值。仿真评估时序和数据量，未执行模型数值精度验证。
