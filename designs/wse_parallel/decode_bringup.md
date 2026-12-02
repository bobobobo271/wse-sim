# 八卡 decode 联合仿真实施记录

更新日期：2026-11-30；分支：`codex/wse8-decode`。这是持续实施记录，完整模型验收仍在进行。

最新通过的是修正 mHC 归约方向后的完整第2层：B1、初始context127、hidden/intermediate32、384专家/top-6、EP8与卡内TP2。真实PyPTO程序经过IR和BlockISA ELF，由16个真实SSM实例与八卡WSE网络联合执行；packed KV/index、量化MoE和packed SWA均包含在内。workers=1/4的原始事件、summary及最终输出逐字节一致。

B1与B8的40层三步程序已改用修正后的mHC，产物名为`decode40-b1-three-mhc-fixed-v1`与`decode40-b8-three-mhc-fixed-v1`。B1已导出，独立simulate进程正在校验bundle；B8仍在导出。两者均为缩小维度诊断，执行及完整数值验收完成前不计入通过。真实5120→2304专家投影正在单独验证；目标完整尺寸40层及LM head尚无通过结果。
## 当前语义修正

对照锁定官方`Block.hc_post`发现旧实现的混合矩阵方向错误。官方沿输入副本轴归约，等价于`comb.T @ residual`；旧前端和旧CPU参考同时写成`comb @ residual`。因此，下表中包含mHC的历史通过结果只保留为原程序的执行一致性证据，不能证明官方mHC语义正确。完整模型验收继续为未通过。

修正后，`mhc-post-axes-v1`使用非对称4×4混合矩阵、四路不同residual、hidden32和seed1017。独立参考使用显式broadcast/reduce；真实SSM输出在零容限下逐字节相等，错误方向的最大差异为0.6171875，能够明确区分两个公式。完整第2层重跑为`source-e384-mhc-fixed-v1`；B1/B8三步重导出为`decode40-b1-three-mhc-fixed-v1`和`decode40-b8-three-mhc-fixed-v1`。

旧B1单步和B8单步均完成40层、LM head、设备token选择及全部事务排空，原生最终logits通过原容限，全事件因果检查通过。逐层检查分别还有1项和2项超出原容限，未调宽容限：B1为第38层，B8为request2第37层和request7第36层。这些结果与mHC语义问题一起保留在`mhc-post-semantic-audit.json`及各run的`semantic-audit.json`。旧B1三步运行和使用旧语义的新B8导出已经停止，保留现场。

## 修正后的通过结果

| 目录 | 控制条件 | 实际结果 |
| --- | --- | --- |
| `source-e384-mhc-fixed-v1` | B1/S127、第2层、hidden/intermediate32、384专家/top-6；FP4 routed、FP8 shared/activation、BF16 MoE输出、packed SWA；EP8/TP2、seed1017 | 1,428,788核周期，459,321指令、89,713块退休；93,912事务排空。完整层数值及全事件因果检查通过 |
| `source-e384-mhc-fixed-workers4` | 与上一行使用同一bundle、二进制及延迟，仅workers由1改4；核0/1采集6936–17293 cycles窗口 | events、summary、output逐字节一致；保留原生PipeView/SwimLane、统一Perfetto及离线HTML |
| `quant-linear-rect-fp4-v1` / `quant-linear-rect-fp8-v1` | 96→64单投影；非零dyadic输入、seed1017；实际packed HBM和scales、FP8激活、BF16输出 | FP4：166,088核周期、6,954事务；FP8：149,292核周期、6,305事务。两项零容限且全部排空 |
| `transpose-column-v7` | FP32 4097×3转置，seed1017，跨4096行分块边界 | 40,121核周期、2,342事务排空；零误差 |
| `row-expand-v5` | 257×32乘257×1；非零、正负及零值，seed1017；完整M32 tile使用原生行广播，尾部采用加载/存储分解 | 30,087核周期，786指令、146块退休；1,745事务排空，输出逐字节一致 |
| `quant-linear-flat-v1` | FP4 96→128，384组E8M0 scale；较大逐元素张量按连续4096元素分块 | packed读取、scale解码、广播、矩阵计算及BF16结果的零容限检查通过 |

这里的周期来自SSM，访存与通信来自持久WSE系统；均为各自测试从启动至排空的区间，不作为完整decode的TPOT。张量及事件详情以各目录的`bundle/`、`execution.events.jsonl`、`execution.summary.json`和`validation.json`为准。

## 历史运行证据

以下包含旧mHC方向的记录，适用范围受前述语义审计限制。



所有路径以仓库根目录为基准，运行产物位于 `docs/gates/logs/wse8-layer-20261129/`。测试使用固定种子 1017 或测试文件明确记录的派生种子；核时钟 1.65 GHz，NoC 时钟 2 GHz，时间量子 1/66 ns，实际 `gfsim_core` 保留取指、CUBE、VEC、标量及退休时序。

| 产物目录 | 测试条件与结果 | 验收范围 |
| --- | --- | --- |
| `reproduce-source-ep8/` | B=1、初始位置 127、hidden=32、2 attention heads、16 routed experts/top-6；八卡各一真实核实例。1,754 个 IR 操作完成，113,138 条指令、21,029 个 block 退休；110,220 笔事务全部返回。输出最大绝对误差 4.76837e-6，预设绝对/相对容限均为 2e-5 | 第 2 层；压缩 KV 为 FP4+E4M3 scale，index 为 FP4+E8M0 scale；dense/expert 仍为明确标记的 FP32 诊断 |
| `engram-hash-v3/` | layer_id=1/14，INT64 乘法/XOR/余数；12 个 hash 和动态行读取全部精确相等 | 设备哈希、合成压缩词表；不代表官方 tokenizer 映射验证 |
| `engram-v1/` | hidden32、mHC4、3 种 n-gram、每种2 heads、head32；FP8 表和 FP8 投影权重，真实 E8M0 scales；67,360 指令、11,910 block 退休 | 六个查表值、量化激活、投影和最终 BF16 输出精确相等；四路 gate 最大误差 5.96e-8，预设容限2e-5 |
| `engram-eight-card-v2/` | 表按256 B分组跨8卡HBM放置，scales在owner0；6个实际hash查表，全部BF16输出精确相等；HBM实际访问1,152 B，其中表数据6条128 B cache line | 已验证远程行查找，未扫描整张表 |
| `quant-moe-v1/` | B1、hidden/intermediate32、16 experts/top6；routed FP4+E8M0、shared FP8+E8M0、激活FP8、输出BF16；316,624指令、63,037 blocks退休，67,003事务排空 | 六个专家、shared和最终BF16值精确相等；FP32 router分值/权重容限2e-5；使用下述历史标量适配路径 |
| `quant-source-ep8-v1/` | B1、S127、hidden/intermediate32、16 experts/top6，完整第2层；量化MoE与packed KV/index联合执行。421,115条指令、82,366个blocks退休，93,861事务排空；1,557,673核周期，62,306,920 ticks | 新标量共享路径；六个专家、shared和MoE最终BF16精确一致；其余输出最大绝对误差1.90735e-6，预设容限2e-5；attention仍为FP32诊断 |
| `quant-source-packed-swa-v1/` | 上一行条件增加FP8数据/E8M0 scale的SWA环形缓存；442,256指令、86,430 blocks退休，97,013事务排空；1,720,636核周期，68,825,440 ticks | packed SWA逐字节一致，量化MoE的BF16精确一致，其余最大绝对误差2.86102e-6；同一层完整执行 |
| `b8-source-ep8-v1/` | B8、S127、完整第2层、八卡各一核、同一组专家权重、八个非零不同residual；930,187指令、173,064 blocks退休，274,865事务排空；938,308核周期，37,532,320 ticks | 八owner首个操作均在tick8613释放、25245完成；router/index决策全部通过，输出最大绝对误差4.29153e-6；该case的dense/MoE为FP32诊断 |
| `packed-swa-v2/` | 三次attention，position127/128/129，packed数据和scale由前一步设备输出直接传递；78,182指令、14,924 blocks退休，24,606事务排空 | 六个packed版本在各自生产者完成点逐字节检查；ring为127/0/1，读取反量化BF16精确一致，其他浮点最大绝对误差1.86265e-8；不是40层闭环 |
| `scalar-pressure/latency-control.json` | 同一ELF、seed1017，160组INT64读写/乘加；只改变外部SRAM首包延迟660→1320 ticks，完成周期130,899→240,727；两次均退休14,885指令、2,081 blocks | 输出逐字节一致、事务排空、运行时PV写入为0；验证实际外部响应改变核等待 |
| `index-130-v3/` | position129、ratio1、130个有效位置、2×32 index heads、top8；打包数据、scale和排名精确相等 | 非2次幂行宽修复；浮点正负零按数值相等，packed bytes仍逐字节检查 |
| `tiled-matmul-v1/` | M33/N159/K261、非零二进制小数输入；输出精确相等，原生CUBE分块执行 | 三个维度的尾块，单个tile不超过64 KiB |
| `token-feedback-v2/` | 只输入初始 token 5；SSM 计算 LM head、argmax 和 INT32 索引，下一步动态读取 embedding，产生 54→58→26 | 三步控制反馈；尚未插入40层主干 |
| `packed-kv-v4/` | 4×32 非零输入，含全零块和小数值块；block16，64 B FP4 数据+8 B E4M3 scales | packed bytes、scales、BF16 读出精确相等 |
| `mx-quant-v2/` | block32；零块、小数值块及2次幂上下相邻FP32数；分别检查FP4/FP8和E8M0 | scale选择、packed bytes、反量化输出精确相等 |
| `token-argmax-v2/` | vocab513/129280，seed1017非零FP32 logits；255、256及末位置人为设为并列最大值。16,088指令、2,838 blocks退休，219,732事务排空 | 两个INT32输出均精确为255；分组归约使用线性空间，验证尾块和最小ID规则；仅token选择算子 |
| `wide-reduction-v2/` | 33×513、3×20481，精确二进制小数，首行全负；15,862指令、2,905 blocks退休，31,526事务排空 | sum/max对照独立FP64 oracle逐字节相等；原生行归约每次至多256源CELL，较宽行通过设备部分和归约 |
| `mhc5120-v2/` | hidden5120、mHC4、20次Sinkhorn；合成非零FP32参数，fn按sqrt(32/hidden)缩放以保持系数分布；67,996指令、12,277 blocks退休，77,165事务排空 | 四个中间/最终检查全部通过；最终最大绝对误差8.94070e-8，预设绝对/相对容限2e-5；完整mHC尺寸，精度仍是FP32诊断 |
| `wide-address-v2/` | 512 MiB有限地址空间，分配器跨过保留的MMIO页；card0执行实际加法，从card7 HBM读取256 MiB以上地址 | 32个高地址HBM读取均到router1156，输出精确、798事务排空；只改变workers=1/2/4时规范事件、模型时间、统计及输出逐字节相同 |
| `source-tp2-guard-v4/` | B1、S127、hidden/intermediate32、E16/top6，完整第2层；EP8、每卡2个真实核，输出列分片；129,578指令、24,113 blocks退休，36,430事务排空，797,240核周期 | 1,994个IR操作完成，路由和index在生产者完成点检查；最大绝对误差3.81470e-6，预设容限2e-5；所有运行时地址处于声明分配内。dense/MoE仍为FP32诊断 |
| `source-e384-tp2-quant-v2/` | B1、S127、hidden/intermediate32、384 experts/top6；EP8＋TP2，FP4 routed、FP8 shared、packed SWA；483,705指令、93,907 blocks退休，99,184事务排空，1,564,041核周期 | 9,581个IR操作、55项数值检查通过；六个expert/shared/MoE的BF16精确一致，其他最大绝对误差2.86102e-6，容限2e-5；attention仍为FP32诊断 |
| `lazy-terabyte-v1/` | 2 TiB有限功能地址空间；card0计算32×32加法，card7 HBM输入位于1 TiB以上；FP32合成输入仅由bundle的生成规则描述 | 32个高地址HBM读、375事务排空，167指令/28 blocks退休，43,207周期；输出逐字节一致、运行时PV写入0。只验证大地址和按需生成，不代表完整尺寸模型 |
| `e8m0-lookup-v1/` | UINT8编码0/1/127/254，真实INT32索引和1 KiB设备表读取；482指令、46 blocks退休，90事务排空 | FP32位模式分别为00400000/00800000/3f800000/7f000000，零容限 |
| `source-e384-unified-export-v1/` | 统一入口分别执行export、simulate、verify、render；条件同384专家v2，新增core0–3的1,200,000–1,205,000周期原生采集 | ELF、全部外部事件、summary及16核输出与v2逐字节一致；数值和全事件检查通过，泳道图已生成 |
| `source-e384-tp2-lookup-v3/` | 384专家v2改用小批E8M0设备查表；468,579指令、90,841 blocks退休，97,012事务排空，1,486,782周期 | 完整第2层数值检查通过；计算路径改变产生真实周期变化，不是固定时长重放 |
| `packed-copy-v2/` | seed1017，33×257 B切片，源/目的行跨度518/523 B，非零偏移，跨行和tile尾块；491指令、85 blocks退休 | UINT8及FP4原始位和未覆盖哨兵均精确一致；1,074事务排空，25,805周期；整层tile拷贝回归另行记录 |
| `sram-pool-v1/` | 声明96 MiB合成权重容量，仅消费其中4 KiB；同ELF、输入、workers1和SRAM660 ticks，仅切换溢出放置策略 | HBM与同卡core1 SRAM均输出精确、411事务排空；周期4,978→3,486，全事件校验通过；这是布局控制测试，未将未读取权重计为计算 |

第 2 层八卡测试的模型时间为 **813,129.697 ns**，方向链路累计 wire bytes 为 40,097,536 B，其中 SU 为 1,676,032 B。累计 wire bytes 包含各跳，并非单次应用 payload。核处于执行、访存及依赖等待的总周期为 1,341,664；该值不能作为完整 decode 的 TPOT。

原始事件、逐核退休统计、逐卡流量和校验结果分别在 `execution.events.jsonl`、`execution.summary.json`、`verification.json`。`overview.svg/png` 使用同一事件的像素时间桶展示占用：桶被着色表示至少一个真实事件相交，不是利用率测量。HTML/Perfetto 保留精确事件、事务与依赖。原生核细节只在 manifest 指定的采集窗口内可见。

`execution.kv_state_events.jsonl`将实际data/scale生产者的完成时间合并为缓存行可用点，附带请求、source、位置、压缩比、ring、版本、地址和字节范围；它不自行估计耗时。八请求第2层生成16个KV/index追加事件。原地覆盖的旧SWA版本在生产者完成点校验，不能在最后一步结束后再从同一地址读取旧版本。`packed-swa-v1/`保留了因此失败的旧测试记录，`v2`改为正确的生产者检查点。

## 当前可复现命令

从仓库根目录执行。Python 使用已构建 PyPTO 的虚拟环境，系统自带 Python 3.7 不支持本工具。先完成 `build`，再运行以下独立阶段；`simulate` 只读取导出的 bundle。

```bash
export WSE_DECODE_PYTHON=/Users/bo/Documents/ChatGPT/Pycircuit/.wse-toolchains/wse8-decode/venv/bin/python
export PYTHONPATH=/Users/bo/Documents/ChatGPT/Pycircuit/.wse-toolchains/wse8-decode/pypto/python
"$WSE_DECODE_PYTHON" designs/wse_parallel/tools/run_decode.py all \
  --config designs/wse_parallel/configs/deepseek_v41_flash_1017_wse8.yaml \
  --scope layer2-ep8-mixed --cores 8 \
  --batch-size 1 --context-len 127 --decode-steps 1 \
  --backend ssm-coupled --workers 4 \
  --output outputs/deepseek_wse8_layer2
```

这组参数的 `export / simulate / verify / render` 已分步运行，产物目录为上表的 `reproduce-source-ep8/`；`all` 是相同阶段的顺序入口。历史 `reproduce-ep8/` 是第0层，不能混作第2层数据。主验收所要求的默认40层B1三步入口仍拒绝运行未支持的范围。

Engram 独立算子的已执行命令：

```bash
"$WSE_DECODE_PYTHON" designs/wse_parallel/tests/engram_pipeline.py \
  --ssm /Users/bo/Documents/ChatGPT/Pycircuit/.wse-toolchains/wse8-decode/ssm \
  --output outputs/engram_operator
```

## 实现与假设

原生 WSE 网络已经扩展为 8卡×4die×40router，共1,280个router。每die 0–33映射core，34/35为Batcher，36/37为HBM端口，38为跨die端点；die0的39连接SU。当前是显式假设的双向卡间线、die间线和die内5×8梳形路由。有限credit、源队列和16槽Calendar均参与实际仲裁；默认12槽collective、4槽PGAS。HBM的10 TB/s由同卡全部端口共享。SU按两个发送端口各896 GB/s配置，端点未使用的端口预算不转移到别的连接。credit释放时即时返还，尚未增加反向credit传播时延。

实际 SSM 配置每核1 PE/CUBE/VEC。已验证的EP8测试实例化8个核、每卡1个；TP2路径实例化16个核、每卡2个，按矩阵输出列分片并显式读取、计算和拼接，已通过上述完整单层验证。1088是目标逻辑核数，136核/卡的完整放置及峰值规格匹配仍待完成。每个核只推进自己的时钟边沿，SoC在同一物理时间点提交一次。所有请求共享权威功能存储，运行时PV写入计数为0；写完成对应外部可见数据。跨卡专家通过原生请求/响应访问和生产者完成门控保持因果。

BlockISA lowering直接消费PyPTO IR。已支持FP32 CUBE/VEC、行归约、比较选择、BF16/FP8/FP4转换、设备整数索引、INT64哈希与合法矩阵tile。TCVT的等位宽FP32→INT32转换和多CELL拆分曾暴露SSM实现问题，修复及契约在随附SSM补丁中。XOR的64位修复位于代码生成器：显式选择`SrcRType=3`，避免默认32位右操作数转换。

锁定依赖、模型来源、96,085个张量的容量审计和最早双核因果测试保留在 [历史审计记录](decode_probe_history.md)。历史报告的3-router、全开Calendar和仅GEMM描述只对应当时探针，不代表当前八卡实现。配置中的norm_eps已按官方inference/config.json固定为1e-20，hc_eps为1e-6；较早诊断bundle的精度和常数以其自身IR为准，不追溯改写旧结果。

## 正在补齐的验收项

40层整图产物在 `decode40-v2/`（单步）与 `decode40-three-v1/`（三步）。三步包含120个层实例及设备token反馈，oracle token为15→53→41；这些值目前是参考结果。历史单步执行在第2层的 `selected16_scale` 停滞，230万到320万周期均只退休50,846个blocks，详见 `failure-audit.json`。下述标量修正已通过独立及整层回归；`shared-scalar`前缀保存新的40层重跑。仍需完成所有层的精度契约、source2/8/14/20共享KV及index重新索引、多请求owner并发、卡内TP、跨kernel状态及workspace复用、B8/127/3小尺寸闭环、完整尺寸B1三步与B8一步。SSM旧版WAW警告已核实：诊断使用cacheline范围，调度使用字节范围。修正保留真实重叠写的阻塞，字节范围、WRSP释放及标量共享访存契约测试均通过。

完整模型性能、逐核动态容量峰值和真实checkpoint功能验证尚无通过结果。当前没有外部阻塞；上述项目是实施工作，不列为用户需要解决的依赖问题。


## 2026-11-30 标量访存适配修正

长序列暴露了旧路径的限制：标量写在退休时经过外部WRSP，又进入私有L1D shadow；后者的SCB（Store Combining Buffer，写合并缓冲）refill在第2层停滞。早期算子数值和事件仍保留，但这条路径没有通过40层验收。

新增显式配置 `core.soc_private_external=true`，把WSE管理的标量地址送入原生TLSU共享访存队列，保持有限队列、数据相关、返回通道和真实写响应。这个配置默认关闭，只在WSE adapter开启。已补齐共享load向IEX（指令执行前端）返回数据的通道、标量写退休门控，以及共享标量请求的BRIDGE_TABLE标记。后者保证外部WRSP返回原生写合并缓冲；此前写虽已在WSE完成，缓冲却收不到响应。修正后通过上述标量延迟对照、完整第2层量化MoE回归，以及factory/wrapper/boot三项原生CTest。修正后的性能数据均来自重跑，历史周期保留原适配器版本。

三步诊断使用256 MiB的有限功能地址空间。它不是额外设备SRAM：按90 MB/活跃核的外部分配预算，将37,641,472 B分配迁入同卡HBM，另预留10 MB/核给boot、栈与原生内部状态。这项预留仍是待完整布局审计的假设。布局已经校验；运行和完整硬件容量验收尚未完成。

扩展B8时发现并修正了两个主机/地址问题。第一，验证器对每个操作调用`issubset(tensors_dict)`，调用栈采样显示时间集中在集合构造/交集；现在使用逐项字典查询，并保留八项契约拒绝测试。第二，功能地址范围超过256 MiB后与原生MMIO（内存映射控制寄存器）页重叠。现已保留`[0x10000000,0x10010000)`，普通高地址按真实regions表路由，验证器和原生入口均拒绝重叠。`decode40-b8-packed-swa-v1/failure-audit.json`保留256处分配冲突及中止证据；修正版为`decode40-b8-packed-swa-v2/`。

宽归约的v1测试也保留失败记录：64 KiB以内的tile仍可能超过SSM行归约的256源CELL上限；发布构建未触发该内部assert，产生错误数值。lowering现在按256列构造合法部分归约树，低层发射器拒绝更宽的单次归约。上述v2使用相同输入和零容限通过。该约束不同于单个Local Tile的容量上限。

## 卡内分片与可执行范围检查

TP2把可分片矩阵的输出列分给同卡两个真实SSM实例。PyPTO IR保留权重view、两个matmul及assemble，访存和拼接都有原生执行事件。第二核独立运行后，暴露了原先由单核程序顺序隐含保证的路由依赖：专家权重view可能早于路由结果。`source-tp2-v2/failure-audit.json`保留提前释放事件。修正版给每个专家操作添加经设备检查的routing producer控制依赖，工作负载、原生schedule、验证器和泳道图使用同一关系。`source-tp2-guard-v4`完整单层已通过数值及全事件因果检查，模型时间483,175.758 ns，主机执行447.887秒；该时间包含实际初始化取指、计算、等待及排空，不作为整模型TPOT。HTML、Perfetto、SVG和PNG保留全部操作及0–400,000 ticks发起的访存事务，详细窗口外显示灰底。

40层长任务还暴露了程序尾部的取指问题。零填充没有合法块头，SSM前端在等待依赖期间继续扫描，较短专家程序的取指最终越过已声明SRAM分配。旧B1单步运行在tick 852,873,960出现首个未映射请求，来自core7、地址63,832,128、长度64 B。证据位于`decode40-v2/shared-scalar.allocation-audit.json`，该运行已中止，退出码130。替代运行`decode40-guard-v3`保持原模型输入、IR和决策，重新生成合法尾块；此次仍是缩小维度诊断。

新生成器在finisher后添加合法的直接自跳转块，字节计入ELF和代码容量；原生adapter同时拒绝未声明地址，给出核号、地址和长度。`wide-address-guard-v1`使用seed1017、32×32非零输入、八卡拓扑、高地址HBM权重和新尾块。全部输出逐字节一致，32条高地址HBM读路由到1156，374个事务全部排空，43,193 core cycles。运行时所有地址都处于声明的物理分配内；workers=1/4分别实测主机2.469/2.842秒，两者事件及summary逐字节一致。这是地址与取指控制测试的周期，不是decode延迟。

40层的当前重跑目录是`decode40-guard-v3`（B1一步）、`decode40-three-guard-v2`（B1三步）和`decode40-b8-packed-swa-guard-v3`（B8一步）。前代`shared-scalar`及B8 v2因已确认的尾部取指缺陷中止，分别保留`restart-audit.json`或`allocation-audit.json`。新任务继续使用原始功能输入和IR，替换可执行尾部；尚未完成的运行不计入通过表。

## 384专家、大地址与产物一致性

384专家的完整第2层保存每卡48个专家的全部三组packed权重和scales。在32×32诊断形状下，每卡有效内容78,336 B，含填充后的专家分配110,592 B。路由通过六次真实设备argmax和移除操作产生选中rank 0–5，未选中项记为6；最小expert ID打破并列。它避免了384×384成对比较工作区。旧成对版本`source-e384-tp2-quant-v1`在3,000,000周期上限退出且事务未排空，明确保留为失败。

通过的v2模型时间为947,903.636 ns；累计逐跳wire为1,677,568 B，其中SU为78,336 B。该时间是完整单层诊断的启动到排空区间。它不用于推算40层TPOT。`resource_details.json`按实际事务记录每个操作的读写、排队及网络字节，未归属操作的启动取指单列。`memory_report.json`列出1088个逻辑核的实例化状态、已分配容量和显式native预留，`tensor_placement.json`保留逐张量dtype、地址及物理分段；名称分类用于阅读，原始字节核算以region表为准。该case最大外部SRAM分配为2,979,328 B/活跃核。native内部寄存器、队列和栈的完整审计仍独立标为待完成。

按页功能存储以4 KiB为物化单位；未写页面按已声明的版本化生成规则读出，timed write只在原有WSE可见点提交。`paged-storage-contract.json`检查128 GB生成范围、跨页部分写、byte mask和越界，在2 TiB地址空间中仅物化8 KiB。`wide-address-lazy-control/equivalence.json`在同一ELF、输入、workers=1、SRAM延迟660 ticks条件下，确认新旧存储的全部事件、summary和输出逐字节一致。

1 TiB地址首次原生运行在预取阶段失败：SSM的`HWPFInfo`字段是64位地址，构造函数却接收32位参数。修正构造函数及同类分支表查找参数后，`terabyte-address-v2`和`lazy-terabyte-v1`通过。修复保留在SSM补丁；新二进制独立命名，正在执行的40层任务仍使用其启动时固定的镜像。生成规则文件由bundle哈希和IR张量元数据共同校验，更改seed后即使重算文件哈希也会被一致性检查拒绝。

新增`--sram-placement card-pool`诊断场景按物理核使用同卡SRAM。超出活跃核90 MB外部分配预算的完整张量可移入其他核，每个目的仍保留100 MB容量限制和独立的1 TB/s端口。远程读写经过实际NoC及端口队列；只承担存储的核在`memory_only_core_routers`中列出，不计为执行过计算。默认`assigned-core`仍保留HBM溢出策略。两种场景不直接混合比较整模型性能。

新构建记录还包含生成的SSM配置源码、头文件和链接archive哈希；运行开始前固定二进制及bundle哈希，原生程序另写实际core覆盖项。启动时工作区源码快照与二进制构建证据分别标记，避免把运行期间的编辑误记成正在执行的实现。最终观测可以显式选择张量；未观测数据不记为数值验证通过，设备执行和原始时序事件不受该选择影响。


## 大图导出与最新单层回归

`source-e384-tp2-tilecopy-v4`使用B1、S127、第2层、hidden/intermediate32、384专家/top-6、EP8和卡内TP2。packed数据拷贝由真实UINT8 tile加载/存储完成；FP4两个半字节的位模式保持不变。完整层运行1,430,035核周期，458,906条指令和89,671个块退休，93,879笔事务排空；全部数值检查及事件检查通过。它是缩小尺寸完整层的结果，完整尺寸性能继续单独验收。

`packed-copy-v3`检查非零随机数据和未覆盖区域的sentinel：源35×518 B，从(1,3)提取33×257 B，写入35×523 B目标的(1,5)。UINT8与FP4按相同字节验证，输出零误差；函数返回dtype也已与实际IR一致。`sram-pool-stream-v2`在相同输入、ELF、workers=1和SRAM延迟660 ticks下复验96 MiB容量场景，HBM溢出和同卡远程SRAM分别为4,978和3,486核周期。两者与旧导出器的所有原始事件、summary、输出及八份ELF逐字节一致。

大图导出曾把整个指令列表装入内存，并在每核重复完整张量目录。现在指令元数据采用流式读写，每核只保存自己的操作映射及原图哈希，已固定的源程序和IR可共享本地硬链接。生成的设备代码和时序逻辑保持原语义。`streaming-parser-spool-v2`使用同一个完整第2层源程序与输入，比较官方`pl.parse_program`和分段AST输入；真实PyPTO IR、ELF及映射均一致。另有12项图契约拒绝测试，覆盖新返回类型和观测范围检查。

B1三步保留已完成的前端产物，使用`--origin-bundle`继续分核，输出为`decode40-b1-three-quant-pool-v3`。B8三步的流式导出为`decode40-b8-three-quant-pool-v4`。两项都使用量化MoE、packed SWA和card-pool场景；在原生执行、全部数值及事务验证完成前，仍标为进行中。


## 完整尺寸 lowering 的容量修正

`quant-linear-full-fp4-v1`保持5120输入、2304输出及真实FP4 packed/scales。代码生成后有123,912,048 B代码，分核器按既定90 MB外部分配预算拒绝，日志明确记录`executable and resident allocations exceed SRAM budget`。这项失败不是性能通过。

缩减代码使用两项真实指令分解：大批逐元素操作按连续4096元素tile执行；按行广播的完整32行tile采用原生TROWEXPAND/M32，尾部仍用精确加载/存储。RowMajor与不完整M32的失败结果保留在`row-expand-v1`至`v4`。原生TTRANS的尝试也保留失败记录，当前转置使用已验证的分块列加载/存储。各操作仍执行全部元素及实际外部请求。完整投影的后续目录为`quant-linear-full-fp4-v2`、`v3`，以各自最终校验结果决定通过状态。

CPU量化oracle改为向量化的码本邻值查找，只减少参考计算的主机时间。`vectorized-oracle-contract.json`逐项比较全部码本值、中点及其相邻FP32值、正负号、signed zero和seed1017的随机输入；FP4的2,140个值、FP8的3,568个值与原逐项枚举算法一致。设备代码及模型时间不由oracle计时产生。

离线HTML已加入层级折叠、每页48泳道、缩放平移、request/step/layer/card筛选和原始事件跳转；JS静态语法及SVG/PNG渲染已检查。当前内置浏览器拒绝打开本地file URL，因此尚无浏览器交互操作通过记录。
