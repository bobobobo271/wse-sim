# mHC 前后处理：代码生命周期与 SSM 延迟敏感性验证

本轮把 mHC（manifold-constrained Hyper-Connections，流形约束超连接）前处理和后处理的完整可执行程序接入有限代码槽。前处理完成四路残差混合和归一化；后处理完成分支输出与四路残差的加权组合。它们与已接入的系数投影、RMS 和 Sinkhorn 连续程序使用不同 ELF，分别记录代码容量和装载流量。

## 实现与假设

两个完整代码段分别为 52,092 B、46,672 B；按 64 B 对齐，装载量分别为 52,096 B、46,720 B。普通前处理和首层恒等混合前处理使用同一 ELF，输入不同。镜像清单由已封存的原生程序生成，并通过 `kernel_code_catalog.py` 复核 source、ELF、原生 manifest 和操作签名。

当前场景假设每次启动都冷装载完整程序：原有 staging 预留与 3,200,000 B 代码槽原子获取，经卡内共享 HBM、NoC 和目标 SRAM 完成装载，最后在完整写回结束后释放。每卡只允许一个代码传输占用槽。这个策略表示有限资源下的保守装载场景；尚未实现持久指令缓存的命中与替换预测。

前处理还从常驻位置读取归一化权重 gamma。gamma 传输可以和代码加载重叠，输入 store 同时等待二者完成。原来的残差和系数生产者依赖保持不变，持久 workspace 中的系数版本仍由运行时账本检查。代码槽、staging 和 workspace 分属既有有限池，未新增虚拟计算核或额外 SRAM。

开关 `mhc_owner_code_residency` 单独启用本次扩展；原 `owner_code_residency` 覆盖保持为激活打包、query norm 和输出 norm。当前配置入口不递归解析 `inherits`，因此新配置明确列出完整功能开关。

## 测试条件和比较范围

全尺寸运行采用八卡 EP8、卡内 TP、PP=1、DP=1，初始上下文 127，seed=1017，确定性非零合成数据。B1 执行一步，B8 执行三步；每步遍历 40 层和 LM head。统一时间量子为 1/66 ns，核周期 40 ticks，NoC 周期 33 ticks。核侧 SRAM 首包延迟为 660 ticks，即 10 ns，其余 WSE 参数沿用上一轮配置。

对照分两层：与上一轮 `mhc_code` 配置比较新增策略对时延和宿主时间的影响；与无代码槽策略的封存完整 decode 比较全部原操作、token、成本配置及出现次数，并核对新增 HBM/NoC/SRAM 字节等于各代码族的装载字节总和。后者使用规范化逐行 SHA256，保留操作顺序和字段内容，只排除已声明的代码依赖、资源申请和持久状态标记。

核侧单独测试三个完整原生程序：普通前处理、恒等混合前处理、后处理。固定 seed=1059、BF16[4,5120] 输入、同一 ELF、同一核配置，只把外部 SRAM 首包延迟设为 5 ns、40 ns，合计六项。检查输出逐字节一致、退休指令/块数量与封存参考相同、请求响应排空、完整原生运行的 SRAM 地址/大小/读写方向多重集一致。预取可能跨越 release 标记，计时窗口内的访问数量差异另外保留。SSM 时长取本次真实 release→commit 事件窗口，扣除同次 finisher 边界服务；快速模型使用完整计算和 SRAM 窗口，不修改拟合参数。核对照与整机运行串行执行，避免互相影响宿主计时。

## 复现

从 `pyCircuit-wse-parallel` 工作树执行：

```bash
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tools/run_decode.py all \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8_mhc_owner_code.yaml \
  --batch-size 8 --context-len 127 --decode-steps 3 --seed 1017 \
  --backend event-cost --value-mode synthetic --workers 1 \
  --output outputs/wse8-mhc-owner-code-b8
```

六项 SSM 对照复用封存原生输入，重新执行真实核：

```bash
PYTHONPATH=designs/wse_parallel:designs/wse_parallel/tests:designs/wse_parallel/kernels \
../.wse-toolchains/wse8-decode/venv/bin/python \
  designs/wse_parallel/tests/mhc_owner_response_accuracy.py \
  --portfolio docs/gates/logs/wse8-core-host-portfolio/corpus/portfolio.json \
  --binary docs/gates/logs/wse8-core-host-portfolio/wse_ssm_probe \
  --output outputs/wse8-mhc-owner-response
```

运行证据统一保存在 `docs/gates/logs/wse8-mhc-owner-code/`。新测试失败时保留单项日志和输出；误差超限会以非零状态退出，不能计为通过。

## 结果

两种完整 decode 运行及六项新增原生对照已执行成功。下表的“预测时延”是设备模型时间，宿主模拟时间为当前机器上实测的 `sim_seconds`。

| 条件 | 上一轮预测时延 | 本轮预测时延 | 变化 | 本轮宿主模拟 |
|---|---:|---:|---:|---:|
| B=1，1步 | 1522.997458 ms | 1538.342195 ms | +1.0075% | 9.272 s |
| B=8，3步 | 10026.050602 ms | 9696.856179 ms | -3.2834% | 264.558 s |

B8 三步产生 24 个 token，预测整机吞吐为 2.475029 token/s。准备 72.260 s、加载 20.257 s、模拟 264.558 s、绘图 5.274 s，完整入口总计 542.567 s；其余时间包括写文件和全图检查。上一轮同样流式 summary 的独立 replay 为 263.554 s，与本轮模拟相差约 +0.38%；两者分别来自独立 replay 和含导出的 all 进程，均只采样一次，该比较用于检查量级，不作为稳定的速度回归结论。

B8 新增 3,840 次完整程序装载，增加 189,726,720 B 的 HBM 读、NoC payload 和 SRAM 写，NoC 逐边 wire 增量为 2,803,138,560 B。所有原有算子服务字节和阶段次数不变。持久状态读写均为 138,240 个 word，最终排空；staging 峰值保持 7,986,752 B。

B8 总时延降低 3.2834%，而 B1 增加 1.0075%。新增代码准入改变了并发任务到达和仲裁顺序；在原工作量与服务参数不变的条件下，这是该调度场景的结果。本轮未把 329.194 ms 的差异归因到单一资源，也不把它当作硬件加速。

新增 SSM 对照的逐项结果如下。SSM 列由本次原生 SSM 事件窗口时长除以 40 ticks 得到等效核周期；预测列由快速模型窗口时长同样换算。两者均不包含 boot 和 finisher 边界服务。

| 完整程序 | SRAM首包 | SSM等效周期 | 预测等效周期 | 绝对误差周期 | 相对误差 |
|---|---:|---:|---:|---:|---:|
| mhc-pre / input | 5 ns | 129086.925 | 126106.200 | 2980.725 | 2.3091% |
| mhc-pre / input | 40 ns | 559274.100 | 561714.450 | 2440.350 | 0.4363% |
| mhc-pre / identity | 5 ns | 129086.925 | 126106.200 | 2980.725 | 2.3091% |
| mhc-pre / identity | 40 ns | 559274.100 | 561714.450 | 2440.350 | 0.4363% |
| mhc-post / input | 5 ns | 197402.700 | 195018.450 | 2384.250 | 1.2078% |
| mhc-post / input | 40 ns | 1065043.650 | 1067158.950 | 2115.300 | 0.1986% |

六项最大误差为 2.3091%，均小于 10%。5 ns 测试中，计时窗口内少了一次 64 B 代码读取；`boundary-audit.json` 对照了 10 ns 原生参考、本次原生和快速模型的窗口直方图，差异地址位于 ELF 代码段。完整运行的地址多重集严格相同。测试因此保留固定 release→commit 窗口，报告边界差异，不对预测结果作补偿。初始过强的“窗口访问数必须相同”断言失败记录仍保存在 `response-accuracy-initial/` 和对应日志。

全图对照保留了 11,410,225 个原始操作的规范化内容，294 个阶段配置、141 个复合配置及其出现次数均与封存精度清单相同；该清单最大误差仍为 7.6752%。本轮另重放了 99 个完整局部程序的快速模型，预测值全部未变。B1 在新进程中独立 simulate/verify，summary 和 timed trace 与 all 运行逐字节一致；旧 owner 策略的 209 个完整上下文回归通过。

B8 最大静态 SRAM 占用为 99,482,048 B/core，最大 HBM 占用为 61,580,311,552 B/card，分别低于 100,000,000 B/core 和 128,000,000,000 B/card。这里是当前张量布局和已接入生命周期的容量检查；其余程序族的运行时生命周期覆盖仍需补齐。渲染检查从 166,126 个保留事件核对了 568,318 个服务区间、194,074 条依赖和 17,731 条轨道。

独立审核先发现测试缺少退休统计相等及预期三程序集合检查，这两项已补齐后执行；后续审核认可完整访问集合与计时窗口分开核验。审核为静态复核，真实测试由主任务执行。最终验收与文件哈希见 `verification.json`。

完整任务仍需覆盖其他程序族的代码、工作区和通信缓冲生命周期；本轮验证范围为 mHC 前后处理的接入与上述局部核对照，最终通过项以 `verification.json` 为准。全尺寸使用合成数据，模型预测与官方权重生成质量分开报告。
