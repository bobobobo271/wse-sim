# 历史记录：最初双核接口联调（当前进展见 decode_bringup.md）

日期：2026-11-29。工作分支：`codex/wse8-decode`。

本轮交付包含锁定模型文件的张量审计、持久 WSE 通信实例，以及实际运行的 PyPTO → IR（中间表示）→ BlockISA ELF（可加载可执行镜像）→ SuperScalarModel（下文简称 SSM）→ 外部 SRAM 联合仿真探针。两个核执行非零 FP32（32 位浮点）矩阵乘，结果正确，真实指令和 block 退休统计非零；时序图由同一次运行的原始事件生成。

**八卡、40 层 DeepSeek decode 的核心验收尚未完成。** 当前只有标量 GEMM 的受限 lowering；完整模型算子、32 die 网络、HBM 控制器、EP8 专家并行及 token/KV 闭环仍需实现。小尺寸 B8 三步、完整尺寸 B1 三步和 B8 一步均为 `NOT_RUN_UNSUPPORTED`。这些状态写入 `operator_coverage.json`；默认 decode 入口会明确失败，不生成替代性能数字。

## 1. 代码与权威资料

| 来源 | 实际固定 revision | 本轮使用方式 |
| --- | --- | --- |
| pyCircuit WSE_parallel | `17654cdfde8df48d1a37e005b16d18e7d672f881` | 从干净基线建立本地工作分支，继续修改原生 C++/GFSIM 模型 |
| 独立 GFSIM parallel-subtree | `cc833bf4003aac17f0177067e70ecaffaf0d54c3` | CMake 保留版本及 tracked source 干净检查；从源码构建 |
| SuperScalarModel | `e3e9511f3f875a55af245ca791b9a2be5a93d0c6` | 独立 detached worktree，完整源码树构建 `gfsim_core`，应用本目录保存的补丁 |
| PyPTO | `fe82cf26536ba1b75ad7957ede33ec9d37fb7c2f` | 独立 detached worktree，递归固定 submodule，从源码构建 Python 扩展 |
| WSE 架构白皮书 | `1361e38550a7a208a1a5928a1af082c48c88bf6c` | 核对容量、频率、共享带宽与方向口径 |
| DeepSeek 检查点 | `08c8657f02291e11b6f6b63e0e16014f8e748518` | 固定官方配置、inference 源码、Engram、转换脚本、README、索引与全部 safetensors 文件头 |

原工作区 SSM 为 `ef3cc1ba` 开头的较新提交且有本地修改，PyPTO 为 `9339b96` 开头的另一提交。本轮使用独立 worktree，保留原工作树内容。实际构建使用 Clang 22.1.8、CMake 4.4.4、macOS 26.5 SDK、Python 3.14；完整版本、编译缓存、依赖包和哈希由 `toolchain.json`、各次 `manifest.json` 和命令回执记录。

PyPTO 的既有 PTOAS 路径面向其现有目标；审查中没有找到可直接完成本任务 BlockISA lowering 的现成接口。本轮直接读取真实 PyPTO IR，检查操作、形状、精度和返回关系，再使用锁定 SSM 的编码表生成小算例 ELF。没有把 PTOAS 宣称为 Linx 后端，也没有使用旧文档中的 Davinci trace 接口。

SSM 独立可执行文件与独立 GFSIM 库都使用了 `gfsim` 这个 CMake target 名。本轮分别构建，并把 WSE 的两个 archive 以不同的 imported target 名链接进探针；原生源文件和依赖版本检查均保留。双核在同一进程、同一持久网络中运行，当前测试未出现库符号或全局时间冲突；1088 核及全套内部 trace sink 的隔离验证仍待完成。

## 2. 模型与容量审计

从锁定 revision 的 48 个 safetensors 文件头提取 **96,085 个张量**，逐项与权重索引核对，总字节数与索引完全相等。仅下载文件头及代码，没有下载约 510 GB 权重；哈希覆盖这些实际下载文件，不冒充完整权重内容哈希。

| 类别 | byte | 十进制 GB | GiB |
| --- | ---: | ---: | ---: |
| 主干 routed experts | 288,777,830,400 | 288.778 | 268.945 |
| Engram 表 | 202,758,032,400 | 202.758 | 188.833 |
| text dense 等 | 9,846,748,608 | 9.847 | 9.170 |
| MTP | 7,932,874,632 | 7.933 | 7.388 |
| vision | 970,536,960 | 0.971 | 0.904 |
| 合计 | **510,286,023,000** | **510.286** | **475.241** |

`model_spec.json` 核对用户列出的 40 层、5120 hidden、2304 expert intermediate、384/top-6/1 专家、64/1 heads、512 head dim、LoRA 秩、RoPE、SWA、index、candidate、mHC 与 Engram 参数。官方压缩数组包含 MTP 对应项，主干只取前 40 项。源 2/8/14/20 的共享关系单独列出；index source 24/28/32/36 仍引用 source 20 的 KV。

官方 router 用 `sqrt(softplus(logits))`，bias 只影响 top-k 选择；所选原始分数归一化后乘 1.5。专家的 routing weight 在 SwiGLU 激活上应用，再执行 BF16 转换和 w2；把权重简单移到 w2 后可能改变舍入。mHC 前后混合关系及 20 次 Sinkhorn 已记入模型规格，设备算子实现尚待完成。

配置冻结为 8 卡、每卡 4 die × 34 core，共 1088 逻辑核；每卡 128,000,000,000 B HBM、全卡共享 10 TB/s；每核可分配 SRAM 为 100,000,000 B。单位始终用 byte 核算，未将白皮书 22 GB 总 SRAM 中未明确归属的部分纳入自由内存。

40-router/die 的候选映射把 core、Batcher、HBM 和跨 die/SU 端点分开。跨 die/card ring、端口、延迟、credit 和 Calendar 都是配置中的 `assumed` 场景，**当前只是待实现的八卡配置**。原有 40-router 原生网络回归可运行；当前 SSM 耦合探针实际使用的是 3-router 网络，拓扑写在每次 manifest 中。

`tensor_placement.json` 给出逐张量的类别、形状、checkpoint dtype、分片、地址偏移和实际字节数。routed experts 按 expert_id mod 8；Engram 按 row mod 8。MTP、视觉分支关闭且不预留容量。一个专家三组 FP4 packed 矩阵及 scale 正好为 18,800,640 B，此值只作 backing storage，不作为 Local Tile。

需特别处理的精度变化：40 层 wo_a 从 checkpoint FP8 展开为 BF16，额外增加 1,342,177,280 B/card，并消费相应 scale。LM head 方案保留 BF16 backing；官方参考展开为 FP32 时还会增加 1,323,827,200 B/card。逐 tile 转 FP32 的设备路径尚待实现，因此此方案只作静态布局提案。

对 B=1、初始 S=127、3 步后的静态容量方案：每卡权重 HBM 约 61,441,983,104 B；owner 卡的 packed KV 提案为 115,700 B。逐核纳入代码、栈、staging、workspace、通信缓冲和 SWA 预留后，最大为 **97,322,368 B/core**。初次固定从 core 0 起分片曾达到 102,833,600 B/core，已通过轮换张量分片起点消除该不均衡，失败记录保留。

以上容量尚缺实际 kernel tile/临时变量生命周期、packed KV 读出反量化、candidate/page table、双缓冲及完整通信缓冲峰值，因此状态为 `STATIC_PROPOSAL_NOT_RUNTIME_VALIDATED`。`capacity_grid.json` 提供 B∈{1,8,64}、S∈{32768,131072,1048576} 的九种 HBM 容量下界，不能视为九种 decode 都可执行。

## 3. 已实现的因果链路

`frontend/gemm_probe.py` 使用真实 `pypto.language`、`program`、InCore 和 Orchestration。每核计算一个 2×2 FP32 GEMM；`kernels/lower_probe.py` 从 IR 形状和 dtype 生成 LWI/FMUL/FADD/SWI 及真实 block 边界。输入使用 seed 271、272，元素为四分之一的整数倍。该规模乘积及求和均可精确表示，数值判据是输出字节完全相等，绝对误差容限为 0。

| 核 | A | B | 实际且与参考相等的 C |
| --- | --- | --- | --- |
| 0 | [[1.5, 0.5], [0.25, -1]] | [[0.5, 1.75], [2, 1.5]] | [[1.75, 3.375], [-1.875, -1.0625]] |
| 1 | [[1.5, 0.5], [-1.75, 1.5]] | [[0.25, 0.5], [-0.25, 2]] | [[0.25, 1.75], [-0.8125, 2.125]] |

核计算由完整 `gfsim_core` 执行。启动显式使用 baremetal boot、ELF entry、独立代码/输入/输出地址、`core.soc_enable=true` 和外部 `soc_intf`。ABI（二进制接口）版本检查为 4，拒绝 `CORE_CAP_STUB`。公开 factory 能力声明仍未完整反映实际执行路径，探针使用具体 adapter 的可配置构造入口；没有仅修改 flags 来宣称完成。每实例仅配置一个 PE、一个 CUBE、一个 VEC，这是接口联调配置，尚未校准为 WSE core 的峰值规格。

本轮修复两处实际执行缺口，补丁保存在 `cosim/patches/ssm-external-store-and-darwin.patch`：

1. 标量 store 在 ROB（重排序缓冲）退休时原先只更新内部提交记录。现在提交真实 WDAT，直到收到 WRSP 才退休；写数据先在外部存储服务完成点可见。正常 HALT 也等待 wrapper 的在途事务排空。
2. wrapper 接收查询原先未填写 src_id。core 1 响应因此无法被消费，双核运行触发 MAX_CYCLES。现在查询带实际 core ID，仍以 `(src_id, txn_id)` 匹配事务；修复后双核正常结束。

| 阶段 | 发起／排队 | 服务／提交 | 完成与唤醒 |
| --- | --- | --- | --- |
| 指令取指及标量读写 | SSM 内部队列与 CoreWrapper | 外部请求经同一个持久 WSE 实例到达 SRAM | RDAT/WRSP 返回 wrapper，再由真实核流水线继续 |
| 网络传输 | 原生 `System.submit`，有限源等待队列 | 原生方向链路与共享 ejection 仲裁 | 目的可用与整棵路由树退休分别保留 |
| SRAM | SoC 共 8 个在途事务槽 | 一个共享、非流水化服务端口；首包延迟加 byte 序列化，向 NoC 边沿取整 | 完成时读出数据或按 byte_mask 写入，再传回响应 |

探针故意让两核争用一个 SRAM 端口，检验排队；它不代表八卡配置中每核独立 SRAM 端口的完整实现。物理服务带宽参数为 1 TB/s，首包延迟默认 660 ticks=10 ns。由于端口在首包延迟期间也占用，短事务有效带宽显著低于该参数，这是所选非流水化场景的结果。

全局时间使用 1/66 ns 整数 tick。core 边沿相隔 40 ticks，NoC 边沿相隔 33 ticks。重合时按全部 core Work → SoC Work → 全部 core Xfer → SoC Xfer 推进；SoC Work 在本探针中无操作，服务提交发生在 SoC Xfer。请求在下一 NoC 边沿注入，响应在随后 core Work 被采样。同一实例不被宿主线程重入调用。

## 4. 实测结果与测试条件

两个核拥有不同输入、代码和输出地址；同一 ELF/input bundle、同一时钟、三 router 拓扑、8-entry 事务队列和 1 TB/s 服务端口保持不变。worker 对照只改变独立 GFSIM 的宿主 worker 数，延迟对照只改变首包延迟。

| 条件 | core 0 cycles | core 1 cycles | 全局完成 ticks | 完成时间 ns |
| --- | ---: | ---: | ---: | ---: |
| 首包 10 ns，workers=0 | 2570 | 2015 | 102800 | 1557.576 |
| 首包 10 ns，workers=1/2/4 | 2570 | 2015 | 102800 | 1557.576 |
| 首包 20 ns，workers=4 | 4963 | 3880 | 198520 | 3007.879 |

各核均退休 59 条指令和 6 个 block。不同 worker 的原始规范事件逐字节一致；首包延迟增加时数值输出与退休工作量不变，实际完成时间增长。SSM 的公开 `stall_cycles` 当前没有已定义的有效统计实现，报告使用服务和排队事件，并列实际核周期，不把该字段的零值解释为没有 stall。

默认双核场景产生 146 个请求和 146 个响应；运行时 PV（零时功能访问）写次数为 0；正常 HALT 且全部事务、网络排空。SRAM 读取 8,960 B、写入 40 B；网络注入/接收 payload 均为 11,336 B，包含请求及响应协议负载；沿所有路由边累计 wire bytes 为 41,472 B。每 flit 的 52 B payload/64 B wire、每方向 128 GB/s 上界与事件互斥检查通过。

共享 SRAM 服务区间合计 1,533 ns，占全局测量窗口 98.42%；有效读写带宽为 5.778 GB/s。事务排队等待总和为 9,683.5 ns，是多个事务等待的加总，存在重叠，不能与服务时间相加作为总 latency。核心利用率、CUBE/VEC 忙时未采集。

测量窗口从第一次 core 时钟前的全局 0 到全部正常完成及排空；输入/ELF 的初始化 PV 装载在窗口外。此探针没有模型权重热身或 steady-state token 窗口。构建、导出、模拟、绘图宿主耗时另存命令回执和渲染 manifest；单次宿主时间不作为 worker 加速结论。

| 验证 | 条件与结果 |
| --- | --- |
| 原生 WSE CTest | 原型、40-router、持久实例三项；保留原有串行／batch／workers 对照，全部通过 |
| 持久通信新增用例 | 同源两 flow、release=5、队列深度 2 拒绝第三项、运行时注入、完成／退休依赖、drain 后复用；payload 312 B、wire 576 B 守恒 |
| SSM CTest | 完整源码树 factory、port、wrapper、boot 四项通过；仅代表这些已有用例及本轮探针覆盖 |
| 真双核执行 | 两个非零 GEMM、真实退休、全部响应、精确输出；修复前 MAX_CYCLES 日志保留 |
| 因果与资源 | 请求→到达→服务→可见→响应顺序、SRAM 单端口互斥、NoC 方向互斥、8-entry 容量、整数时钟和 drain 检查通过 |
| bundle 拒绝测试 | 缺失 ELF、未知 opcode、悬空依赖、未声明精度、地址越界五项拒绝；适用于受限探针 schema |

## 5. 已验证运行入口和产物

在本工作区，依赖位于 `../.wse-toolchains/wse8-decode/{pypto,ssm,venv,model,model-headers}`；GFSIM 位于仓库 `.gfsim-parallel-src`。保持这些固定版本即可运行。以下命令从本仓库根目录执行，输出目录必须是新的，避免覆盖已有 bundle：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tools/run_decode.py all \
  --scope probe --cores 2 --workers 4 \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8.yaml \
  --cmake ../.wse-toolchains/cmake-4.4.4-macos-universal/CMake.app/Contents/bin/cmake \
  --output docs/gates/logs/wse8-decode-20261129/reproduce-all
```

这个命令完整执行审计、构建、导出、独立进程模拟、验证和绘图，**scope 明确为双核探针**。`build / export / simulate / verify / render / audit` 可单独运行。导出不保留跨进程 Python 对象；模拟只消费 bundle 文件及已构建 simulator：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_decode.py simulate \
  --scope probe --bundle docs/gates/logs/wse8-decode-20261129/reproduce-all/bundle \
  --workers 2 --output docs/gates/logs/wse8-decode-20261129/replay-new-process
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tools/run_decode.py render \
  --scope probe --output docs/gates/logs/wse8-decode-20261129/replay-new-process
```

受限 probe 的配置和 ABI 见 bundle 的 `workload.json`、每核 `bundle.json` 与运行 manifest。代码地址、输入和输出地址由已验证 IR lowering 确定，直接编码到 kernel 中；当前没有通用 kernel 参数块 ABI。`expected.bin` 只用于结束后的 oracle 比较，未装载为设备结果。

正式证据目录为 `docs/gates/logs/wse8-decode-20261129/`：

- `reproduce-all/`：统一入口全流程；model_spec、memory report、逐张量放置、bundle、ELF、IR、原生反汇编、timed events、summary、manifest、验证与可视化。
- `comparison/comparison.json`：同一 bundle 的 workers=0/1/2/4 以及首包 10/20 ns 对照，逐 case 原始记录保留。
- `probe-contract.json`：五项 bundle 契约拒绝检查。
- `model-audit/`：初次逐核容量超额记录；`model-audit-balanced/`：分片起点轮换后的静态提案。
- `coupled-two-core/`：src_id 修复前的失败运行；早期构建和 store 修复记录也保留。

打开 `swimlane.html` 可离线缩放、筛选、查看事务和折叠资源；`perfetto.json` 可导入 Perfetto/Chrome Trace；`overview.svg` 与可用时生成的 `overview.png` 为同一事件数据的总览。没有采集到的内部执行单元活动不会被画成 idle。时间单位和 trace schema 见 [trace/README.md](trace/README.md)。

SVG/PNG 已渲染并目视检查。浏览器工具的 URL 策略拒绝 `file:` 协议，本轮 HTML 的浏览器交互验收未完成；保留生成文件和静态脚本检查，不将此项标记为 UI 通过。统一入口首次重链后的 WSE 可执行文件曾被 macOS 杀死；保留该次日志，补齐本地 ad-hoc 签名步骤后，整轮 `all` 通过。

修改 B/S 目前只影响静态审计：`audit --batch-size 64 --context-len 1048576 --decode-steps 3 --output <新目录>`。拓扑和 precision 的八卡配置同样只进入静态方案；它们尚不能改变一个可运行的完整 decode。真实检查点／prefill 状态的设备装载接口、packed KV backing 和闭环 token 反馈都尚未实现。

## 6. 剩余验收工作

下一步应在已有实执行接口上补齐合法 CUBE/VEC kernel、FP4/FP8 解包反量化、norm/mHC、attention/index/top-k、MoE、Engram 和 LM head，再建立张量版本、KV 更新与真实 token 反馈。与此同时，WSE 原生模型需要实现 router 有限缓冲与 credit、非开放 Calendar、多 die/card、卡级共享 HBM/SU 和 collective 协议；不能将现有三节点探针直接解释为八卡。

完成一层及 packed cache 的设备对照后，才具备执行 40 层小尺寸闭环和完整尺寸严格 case 的条件。目前缺口属于未完成的实现，不是已通过测试的配置选项。完整模型的 TPOT（每个输出 token 的耗时）、token/s、层关键路径、HBM/SU 带宽与官方权重生成质量均无本轮测量结果。

本轮未提交、推送、发布或合并远端变更。源码在 `codex/wse8-decode`；SSM 的修改位于任务专用 detached worktree，并以补丁纳入本分支交付。
