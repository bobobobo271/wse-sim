# SuperScalarModel 算子校准

常规 Decode 仿真直接读取 [校准输入](../wse_sim/data/)。只有重新测量单核算子时才需要外部 SuperScalarModel（SSM）模拟器。

- `pe4_native.py`、`pe4_chains.py` 和 `ssm_vec_*_probe.py` 生成矩阵、向量与转换指令，核对单个和四个处理单元的时序。
- `ssm_vector_ops.py` 与 `check_ssm_ops.py`、`check_ssm_grid.py` 验证向量算子。`ssm_fa.py` 和 `check_ssm_fa.py` 验证寄存器内的分块注意力。
- `ssm_stream.py` 生成长序列 FlashAttention（分块注意力）和专家短链。`ssm_expert_full.py` 生成 Gate、Up、门控激活、量化及 Down 全流程，包含不同分片之间的数值交接。
- `check_stream_cost.py` 定义完整样本集、输入尺寸和种子，核对执行周期与数值结果。`replay_stream_images.py` 检查输入镜像能否逐字节重建。`report_stream_cost.py` 从已有样本生成[离线校准报告](../results/ssm_calibration.html)。

## 单个注意力样本

在 910B1 的仓库根目录激活已安装 wse-sim 的 Python 环境。把 `SSM_ROOT` 设为已准备好原始模拟器、指令生成脚本和 `configs/fourpe.conf` 的外部目录。样本目录需要尚未创建。

```bash
python calibration/ssm_stream.py "$SSM_ROOT/bin/gfsim.original" outputs/d_fa_131_32_128_1017_0 fa 131 32 128 1017 0
```

五个整数依次为键值位置数、分块宽度、每个处理单元的输出宽度、随机种子和地址偏移。四个处理单元合计输出 512 列。完整专家程序和全样本验收使用脚本中锁定的模拟器 SHA-256 指纹。原始模拟器、外部配置和样本目录由校准环境提供。

独立算子样本包含特定的访存延迟和溢出写回。整步仿真按资源分别调度矩阵、向量和 SRAM，避免重复计算访存时间。
