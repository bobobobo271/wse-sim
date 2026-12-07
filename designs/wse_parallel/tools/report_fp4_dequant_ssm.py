"""Audit saved FP4 dequant SSM evidence and report unfitted EP64 model error."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--ssm', required=True, type=Path)
    a = p.parse_args(); root = a.output.resolve(); ssm = a.ssm.resolve()
    names = ['k128_seed1017', 'k2304_seed1017', 'k5120_seed1017',
             'k128_seed1059', 'k128_cycle', 'k128_latency1320']
    rows = []
    for name in names:
        folder = root/name
        c = read(folder/'comparison.json'); v = read(folder/'validation.json')
        s = read(folder/'execution.summary.json')
        reference = Path(v['native_command'][1])
        assert sha(reference/'core0/kernel.elf') == v['elf_sha256']
        assert sha(reference/'manifest.json') == v['bundle_sha256']
        for rel, expected_hash in read(reference/'manifest.json')['file_sha256'].items():
            assert sha(reference/rel) == expected_hash, f'changed bundle file: {reference/rel}'
        assert v['numeric_exact'] and c['numeric_exact'] and s['numeric_equal']
        assert s['stop_code'] == 0 and s['drained'] and s['sent'] == s['received'] > 0
        assert s['retired_insts'] > 0 and s['retired_blocks'] > 0
        assert sha(folder/'execution.core0.tensor_weights_bf16.bin') == v['output_sha256']
        window_cycles = c['native_ticks']/40
        assert 0 < window_cycles < s['cycles']
        predicted = c['prediction']['ticks']/66000
        assert abs(c['signed_relative_error'] - (predicted/c['native_us']-1)) < 1e-12
        traffic = {tag: sum(x['bytes']*x['count'] for x in c['accesses'] if x['read'] == rd)
                   for tag, rd in [('read_bytes',True), ('write_bytes',False)]}
        rows.append({'case': name, 'k': c['k'], 'n': c['n'], 'seed': c['seed'],
                     'sram_first_ticks': c['sram_first_ticks'],
                     'fast_us': predicted, 'native_us': c['native_us'],
                     'signed_relative_error': c['signed_relative_error'],
                     'matched_production_latency': c['sram_first_ticks'] == 660,
                     'numeric_exact': True, 'retired_insts': s['retired_insts'],
                     'retired_blocks': s['retired_blocks'], **traffic,
                     'sram_service_fraction': c['native_sram_service_sum_ticks']/c['native_ticks'],
                     'host_native_seconds': read(folder/'execution.scheduler.json')['host_simulation_seconds']})
    base = root/names[0]; cycle = root/'k128_cycle'
    cycle_equal = {f: sha(base/f) == sha(cycle/f) for f in
                   ['execution.events.jsonl', 'execution.summary.json', 'execution.core0.output.bin',
                    'execution.core0.tensor_weights_bf16.bin']}
    assert all(cycle_equal.values())
    assert rows[0]['native_us'] == rows[3]['native_us']
    assert rows[-1]['native_us'] > rows[0]['native_us']
    for name in names:
        assert read(root/name/'execution.scheduler.json')['skipped_core_cycles'] == [0]
    blocks = read(base/'native_blocks.json')
    phases = Counter()
    for b in blocks:
        t = b['tensor']
        phase = ('scale_decode' if '_scale_' in t else 'fp4_cast' if t.endswith('_values')
                 else 'bf16_cast' if t.endswith('_bf16') else 'multiply_and_scale_broadcast')
        phases[phase] += b['cycles']
    timing_pass = all(abs(r['signed_relative_error']) <= .1 for r in rows if r['matched_production_latency'])
    data = {'schema_version': 'fp4-dequant-ssm-audit-1',
            'status': 'functional_pass_timing_fail' if not timing_pass else 'functional_and_timing_pass',
            'functional_runs_passed': len(rows), 'timing_within_10_percent': timing_pass,
            'production_cost_changed': False, 'cases': rows, 'cycle_control_byte_equal': cycle_equal,
            'k128_vector_slot_cycles_by_phase': dict(phases),
            'vector_slot_scope': 'allocation to retirement; not pure ALU compute cycles',
            'limits': ['Existing general lowering and aggregate fast model differ in materialization and synchronization.',
                       'One PE / one Vec SSM configuration, not WSE silicon measurements.',
                       'Finite E8M0 codes 112..138; special codes and subnormal extrema not covered.',
                       'BF16 output is N-by-K row-major; downstream Cube layout conversion is out of scope.',
                       'No whole-decode resimulation or coefficient fitting in this experiment.']}
    save(root/'summary.json', data)
    table = '\n'.join(f"| {r['k']} × {r['n']} | {r['fast_us']:.6f} | {r['native_us']:.6f} | {r['signed_relative_error']*100:.3f}% |"
                      for r in rows[:3])
    largest=rows[2]; small=read(base/'comparison.json')
    text = f'''# FP4 反量化：当前 EP64 快速模型与 SSM 对照

## 结论

当前 `fixed_ep64` 的反量化时延尚未达到10%精度要求。本轮完成六次真实 SSM 执行，输出均与独立参考逐字节一致；三个匹配默认访存参数的形状，快速模型比现有可执行 lowering 的完整时延低估约99%。数值通过的是新执行的 SSM kernel，不是没有执行数值运算的快速模型。

| K × N | 当前快速模型（μs） | SSM完整反量化路径（μs） | 有符号相对误差 |
|---|---:|---:|---:|
{table}

相对误差定义为 `(预测－SSM)/SSM`。K=2304对应down投影，K=5120对应gate/up投影，N=64是当前单核分配的列块。K=128用于小块及控制变量实验。没有重新拟合参数。

## 测试条件与计时范围

- 每次一个实际 `gfsim_core`，一个PE、一个Vec、一个Cube，单线程，1.65 GHz；`soc_enable=true`，外部SRAM服务由既有WSE适配器负责。实际覆盖参数保存在各case的 `execution.core_config.json`。
- 基线SRAM首响应660 ticks（10 ns），共享端口1 TB/s；1 tick=1/66 ns。输入及输出均在本核SRAM，没有HBM或跨卡通信。
- 输入为N×K的FP4 E2M1 packed张量，低半字节对应较早元素；每32个连续K元素配一个E8M0 scale字节。输出为N×K BF16。对照不含下游Cube要求的转置/布局变换。
- 固定seed1017，另用1059检查输入变化；包含全部16种FP4码、正负零、正负非零值及112–138的scale码。此区间输出精确可表示为BF16，故要求逐字节相等，容差为零。特殊scale码和极端下溢另属未覆盖范围。
- PyPTO程序通过现有 `read_mx` 与 `GraphLowering` 生成非空IR和真实BlockISA ELF。CPU只构造输入与oracle。输出由SSM执行产生，退休指令、退休block、事务排空均检查通过。
- 比较完整“读取packed权重/scale → 解码 → 相乘 → BF16结果可见”窗口。SSM取入口doorbell完成到出口完成、扣除出口doorbell服务；初始化、boot及finisher不在该窗口内。快速侧直接调用当前 `_gemm_service`，计入SRAM读、Vec和MEM写回三段，未复制另一份拟合公式。

## 差距来自哪里

快速模型把每个权重归为4个等效操作，读取packed输入一次、写出BF16一次。现有原生lowering把FP4转FP32，用8轮比较/选择解码E8M0，再物化scale广播、相乘和转BF16；中间张量落SRAM，并包含同步与指令调度。

K=5120、N=64时，快速侧读174,080 B、写655,360 B；原生窗口记录读{largest['read_bytes']:,} B、写{largest['write_bytes']:,} B，包含中间值、广播、填充及取指等实际请求。原生SRAM服务累计约占窗口{largest['sram_service_fraction']*100:.2f}%。此外，原生外部接口对64/128 B等小请求逐次收费，快速侧将整块访问合为一次服务，首响应成本不同。

因此，上表测得的是**当前聚合模型与现有原生实现之间的完整路径偏差**，不是“FP4解码硬件必然需要2.229 ms”。原生lowering仍有显著优化空间；SSM源码也含SF8/E8M0的TCVT实现，但当前PyPTO `read_mx` 没有使用该路径，本轮没有将源码支持当成已跑通的优化kernel。

小块原生trace另记录Vec槽位的分配至退休区间：FP4转换278 cycles、scale解码1094 cycles、乘法及scale广播666 cycles、BF16转换280 cycles，合计2318 cycles。快速侧Vec预约为{small['prediction']['vec_cycles']:.3f} cycles。这些原生槽位区间包含等待，不能当作纯算术吞吐校准值。

当前64卡结果中的“Vec-bound”应理解为**受现有反量化成本假设约束的调度结果**。旧八卡 `fast_runtime` 的校准记录不能用于证明这套后来新增的 `fixed_ep64` 聚合公式达到10%。本轮保留生产公式，避免直接拿一个低效lowering的端到端时延去乘大Vec成本。

## 控制变量检查

1. 相同ELF、输入、SRAM参数：`cycle`与`event`的原始事件、退休摘要和输出全部逐字节相等；两侧均无跳过核执行周期。这里切换的是SoC推进方式，不是用cost-event替代核执行。
2. K128/N64只将seed从1017改为1059：各自输出精确匹配oracle，完整模型时延相同。
3. 同一ELF和输入只将首响应从10 ns改为20 ns：SSM从{rows[0]['native_us']:.6f} μs增至{rows[-1]['native_us']:.6f} μs。此项用于验证外部等待响应，硬件参数与生产默认不同，不列入默认模型的误差评分。

宿主运行时间单独保存在JSON。小块基线开启详细trace，其余默认关闭；这些宿主时间不用于宣称加速比。

## 复现

仓库根目录运行，使用全新输出目录：

```bash
PYTHONPATH=../.wse-toolchains/wse8-decode/pypto/python \\
../.wse-toolchains/wse8-decode/venv/bin/python \\
  designs/wse_parallel/tests/fp4_dequant_ssm.py \\
  --ssm ../.wse-toolchains/wse8-decode/ssm \\
  --binary ../pyCircuit-wse-parallel/docs/gates/logs/wse8-local-address/wse_ssm_probe \\
  --k 5120 --n 64 --seed 1017 \\
  --output outputs/fp4_dequant_ssm_reproduce/k5120_seed1017
```

将K替换为128或2304即可复现其他形状。`--trace`采集原生核trace；小块已有约221 MiB，默认关闭大块详细采集。`--replay-from 原case目录 --scheduler cycle`可复用完全相同的ELF和输入，`--latency 1320`用于外部服务延迟控制。`--score-only`只读取已运行证据重新评分。

各case保留PyPTO源码、IR、ELF、反汇编、输入、oracle、退休统计、执行事件、数值验证与比较JSON。`summary.json`明确标记 `functional_pass_timing_fail`；本轮不重跑64卡decode，也不改变硬件或生产代价参数。
'''
    (root/'report_zh.md').write_text(text)
    snapshot = root/'source_snapshot'; snapshot.mkdir(exist_ok=True)
    files = ['tests/fp4_dequant_ssm.py','tools/report_fp4_dequant_ssm.py',
             'fixed_ep64/gemm_pipeline.py','fixed_ep64/mapping.py','configs/fixed_ep64/hardware.json',
             'frontend/quant_graph.py','frontend/attention_graph.py','kernels/lower_graph.py',
             'kernels/tile_codegen.py','tests/owner_core_pipeline.py','tests/local_fused_probe.py']
    for rel in files:
        dest=snapshot/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(ROOT/rel,dest)
    configs=snapshot/'ssm_configs'; configs.mkdir(exist_ok=True)
    for src in (ssm/'configs').glob('*.toml'):
        shutil.copy2(src,configs/src.name)
    (root/'ssm_working_tree.patch').write_bytes(subprocess.check_output(['git','-C',str(ssm),'diff','HEAD','--']))
    manifest={'python':sys.version,'platform':platform.platform(),
              'branch':subprocess.check_output(['git','-C',str(ROOT),'branch','--show-current'],text=True).strip(),
              'ssm_commit':subprocess.check_output(['git','-C',str(ssm),'rev-parse','HEAD'],text=True).strip(),
              'binary_provenance':'existing statically linked full gfsim_core/WSE probe; binary SHA256 is authoritative; local source patch retained, not a fresh build attestation',
              'native_commands':{name:read(root/name/'validation.json')['native_command'] for name in names},
              'files':{str(f.relative_to(root)):sha(f) for f in sorted(root.rglob('*')) if f.is_file() and f.name != 'manifest.json'}}
    save(root/'manifest.json',manifest)
    print(json.dumps({'status':data['status'],'functional_runs_passed':len(rows),'timing_within_10_percent':timing_pass,'report':str(root/'report_zh.md')},indent=2))


if __name__ == '__main__':
    main()
