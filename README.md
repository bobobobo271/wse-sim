# wse-sim

用离散事件模拟 DeepSeek-V4.1-Flash-1017 的一次解码（Decode）。模型固定为 64 卡专家并行（EP64），每卡 64 个请求，全局 4,096 个请求。仿真器根据算子依赖、硬件资源占用和传输时间计算延迟，不需要模型权重文件。

[完整一步对比](results/index.html) · [前五层硬件泳道](results/resource_timeline.html) · [64 卡阶段泳道](results/front5_timeline.html) · [单核算子校准](results/ssm_calibration.html)

下载仓库后，用支持 `DecompressionStream` 的浏览器直接打开 HTML。硬件泳道约 27 MiB，包含第 0 卡及关联外部链路的 11,762,054 条事件。选中主干层，按 Die → Core → PE 展开即可查看矩阵、向量和访存的先后关系。

## 基准与时间范围

| 场景 | 模型时间 | 计时范围 |
|---|---:|---|
| 完整一步 | 22.345495 ms | 3 层草稿、40 层主干、输出投影、采样、状态更新，直到全部服务结束 |
| 完整一步中的前五层 | 2.283181 ms | 从首卡可进入主干第 0 层到末卡完成第 4 层，保留跨层重叠 |
| 单独执行前五层 | 2.235693 ms | 从初始化后的常驻状态开始，跳过草稿，关闭后续层专用预取 |

前两行来自[同一次完整仿真](results/summary.json)，在 910B1 上耗时约 58 分钟。第三行是[单独执行前五层的复跑结果](results/front5_regression.json)。两种运行的初始状态不同，比较版本时应当使用同一模式。

[DeepInfer 的 950DT 曲线](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/images/decode_pareto_ascend.png)在每卡 64 个请求处约为 131.13 token/s/用户。按每步平均输出 3.25 个 token 反推约 24.784 ms。曲线反映预热后的稳态吞吐，本文的 WSE 数据来自无预热的单步仿真。[读图数据](wse_sim/data/950dt_digitized.json)和[对比方法](results/comparison.zh.md)列出换算依据。

当前版本按 [DeepInfer 的精度配置](ARCHITECTURE.md) 计算权重、激活和传输字节。默认用 16 位浮点数（BF16）回传专家输出，每卡占用 20.758 GB 片上存储。固定其余配置，仅改用跨机压缩返回时，整步为 22.348525 ms。[三组对照数据](results/delta.json)和[权重统计](results/checkpoint.json)可供核查。

## 在仿真服务器上运行

以下命令在 910B1 的仓库根目录执行。需要 Linux、支持 C++17 的编译器、Python 3.10 以上版本和对应的开发头文件。验证环境为 Linux AArch64、Python 3.12.14、NumPy 2.5.5、Cython 3.3.2。构建时 Cython 把调度器编译为本机扩展。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m wse_sim --help
```

| 命令 | 用途 |
|---|---|
| `python -m wse_sim front5 --output outputs/front5` | 单独仿真主干第 0 至 4 层，生成两张泳道图 |
| `python -m wse_sim full --output outputs/full` | 仿真完整一步，同时采集主干前五层，生成 950DT 对比 |
| `python -m wse_sim analyze --output outputs/full` | 从已有运行目录重新检查时序并生成图表 |

新运行需要空目录。保留 Python 默认的断言检查。每次运行自动使用本机调度器，将底层数学库线程数设为 1。分析模式需要原始采集目录 `front5_resource_capture/`，其中每一层都有压缩的事件流。仓库的 `results/` 仅供浏览和核查，原始流已嵌入发布版硬件图。

运行目录中的 `summary.json` 记录最终配置、输入与代码指纹、各层耗时和资源统计。`sram_placement.json` 记录逐核放置。`lane_audit.json` 检查同一硬件单元的事件是否重叠。完整一步还会生成 `verification.json`、`comparison.json` 和 `comparison.zh.md`。

## 代码与假设

[仿真框架阅读指南](ARCHITECTURE.md) 按一次解码的执行顺序介绍文件分工、方法继承关系和硬件事件计时。

| 位置 | 负责的内容 |
|---|---|
| [配置](wse_sim/config.py) · [输入数据](wse_sim/data/) | 加载模型、部署参数和校准样本，检查 Engram 地址与热行清单 |
| [运行入口](wse_sim/__main__.py) · [解码](wse_sim/decode.py) | 选择运行模式，采集阶段与硬件事件 |
| [调度器](wse_sim/engine/) | 依赖、资源预约、路由和 Cython 本机扩展。每秒 660 亿个计时刻度 |
| [工作负载](wse_sim/model/workload.py) · [核](wse_sim/model/core.py) | 草稿和主干层、注意力、混合专家（MoE）、矩阵与向量执行 |
| [存储](wse_sim/model/storage.py) · [互联](wse_sim/model/network.py) | 片上存储放置、主机查表、芯粒与卡间传输 |
| [验收](wse_sim/report.py) · [泳道](wse_sim/render.py) | 整步依赖检查、对比指标及离线 HTML |
| [算子校准](calibration/) · [回归测试](tests/) · [工具](tools/) | SuperScalarModel 对照、组件测试、两次运行的一致性检查与泳道压缩 |

每卡 4 个芯粒，每芯粒 34 个核，核频率 1.65 GHz。每核 4 个处理单元（PE），各有矩阵与向量单元，共享发射及访存端口。路由专家权重以 4 位浮点格式存放，展开到 8 位浮点做矩阵乘，以 32 位浮点累加。核级成本来自部分算子的 SuperScalarModel 校准和分析估算。

每卡片上静态存储器（SRAM）22 GB，合计带宽 220 TB/s，无高带宽显存（HBM）。专家和共享稠密权重、压缩的键值缓存（KV cache）及滑窗均常驻片上。每卡独享 1 TB 固态硬盘（SSD），主机到设备带宽 384 GB/s。当前算例中 1,024 次主机请求全部用于 Engram 查表，使用合成轨迹和 75% 预置热行命中率。[SSD 服务参数](wse_sim/data/ssd.json)是建模假设。

芯粒两两直连，每对每方向 10 TB/s。同服务器两卡直连每方向 112 GB/s。单卡跨机网卡与服务器共享出口的单向上限均为 896 GB/s。以上容量和带宽按十进制计算。

## 验证与发布

```bash
python -m unittest discover -v
python tools/compare_runs.py outputs/front5 outputs/repeat
python -m pip wheel --no-deps . --wheel-dir dist
```

对比命令需要两份同模式的原始运行。工具检查摘要、放置清单、采集清单以及逐层解压后的事件指纹，排除宿主耗时和源码指纹。只有从 `d7f4699` 迁移时才加 `--from-d7f4699`，以核验旧输入指纹并对齐更名的字段。测试中保留了独立端口夹具，用于验证共享资源竞争。安装包仅包含 `wse_sim`、数据和模板。

[整步检查](results/verification.json)、[采集清单](results/manifest.json)和[泳道核对](results/lane_audit.json)都记录了同一份摘要的校验值。完整仿真启动后，`model/workload.py` 为旧测试补上了精度开关的默认值。发布配置显式打开了这个开关，修改前后独立五层的事件指纹一致。

可选的 `node tools/pack_timeline.mjs outputs/full/resource_timeline.html outputs/full/compact.html` 使用 Node.js 20 以上版本逐层压缩原始硬件图并核对解码结果。发布页和原始事件不进入安装包。

[BSD 3-Clause 许可证](LICENSE)
