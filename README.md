# wse-sim

## 无 HBM 的 64 卡解码仿真

`wse-sim_noHBM_vs_950DT` 对 DeepSeek-V4.1-Flash-1017 做离散事件仿真。64 卡采用 64 路专家并行（EP64），每卡 64 个请求，上下文长度为 128K。每卡配置 22 GB 片上静态随机存储器（SRAM），合计带宽 220 TB/s，独享 1 TB 主机固态盘和 384 GB/s 主机到设备链路。两次运行的高带宽内存（HBM）容量和带宽均为零。

| 运行范围 | 主干第 0 至 4 层 | 第 0 卡硬件流水 | 64 卡阶段总览 | 仿真源码 |
|---|---:|---|---|---|
| 完整解码步内截取 | **3.592223 ms** | [硬件泳道](resource_timeline.html) | [阶段泳道](front5_timeline.html) | [997b451](https://github.com/bobobobo271/wse-sim/tree/997b4511a4dbd72e83362e1253c83ffbfe7a09b4) |
| 前五层独立运行 | **3.013950 ms** | [硬件泳道](snapshot/ep64-b64/standalone-front5/resource_timeline.html) | [阶段泳道](snapshot/ep64-b64/standalone-front5/front5_timeline.html) | [8d7e2ea](https://github.com/bobobobo271/wse-sim/tree/8d7e2eafb0e286b881f85c89e109961de7644273) |

下载 HTML 后用浏览器打开。硬件图可展开查看固态盘、主机聚合、主机到设备传输、片上网络、各核 SRAM、矩阵单元和向量单元。两行分别对应两次运行。分支最新代码还包含后续的调度和回归测试改动，表中时间按各自的运行快照记录。

**完整一步耗时 91.095 ms，每卡 2,283.3 token/s。** 仿真从 3 层草稿模型开始，经过 40 层主干、输出投影和采样，直到全部服务结束。按每请求每步 3.25 个输出 token 折算，单卡吞吐约为 DeepInfer 950DT 公开稳态曲线（约 8,373.8 token/s）的 27.3%。WSE 仿真只运行一个无预热解码步。910B1 是运行仿真的服务器。

整步将全部压缩键值缓存（KV cache）和滑窗放在 SRAM，跨层保留两批展开后的 KV。独立五层将窗口外历史归档到固态盘，能保留八批展开 KV。两组都采用合成的 Engram 查表轨迹和预置热行。完整模型的时延应以整步结果为准。

- 完整一步的[对比报告](snapshot/ep64-b64/latest/comparison.zh.md)、[摘要](snapshot/ep64-b64/latest/summary.json)、[验收记录](snapshot/ep64-b64/latest/verification.json)和[逐核分配](snapshot/ep64-b64/latest/sram_placement.json)
- 独立五层的[摘要](snapshot/ep64-b64/standalone-front5/summary.json)、[验收记录](snapshot/ep64-b64/standalone-front5/verification.json)和[逐核分配](snapshot/ep64-b64/standalone-front5/sram_placement.json)
- [存储方案和历次实验记录](designs/wse_parallel/fixed_ep64/nohbm-plan.zh.md)

### 复现已发布的无 HBM 结果

在仿真服务器上使用表中对应的源码提交，进入仓库根目录。使用已安装项目依赖的 Python 环境和 Bash 4 以上版本。下例运行完整一步。独立五层请选择 `8d7e2ea`，并将 `profile` 改为 `standalone-front5`。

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
