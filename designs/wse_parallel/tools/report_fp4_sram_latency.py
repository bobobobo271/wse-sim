"""Check same-ELF SRAM first-response controls and report native timing."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    a = p.parse_args(); root = a.run.resolve()
    rows = []
    hashes = {}
    for k in (128, 2304, 5120):
        baseline = root/f'k{k}_seed1017'; control = root/f'k{k}_latency0'
        bv, cv = (read(x/'validation.json') for x in (baseline, control))
        assert bv['latency'] == 660 and cv['latency'] == 0
        for key in ('elf_sha256', 'probe_sha256', 'bundle_sha256', 'output_sha256', 'seed', 'k', 'n'):
            assert bv[key] == cv[key], key
        assert read(baseline/'execution.core_config.json') == read(control/'execution.core_config.json')
        bs, cs = (read(x/'execution.summary.json') for x in (baseline, control))
        for s in (bs, cs):
            assert s['numeric_equal'] and s['drained'] and s['stop_code'] == 0
            assert s['sent'] == s['received'] > 0
            assert s['retired_insts'] > 0 and s['retired_blocks'] > 0
        assert bs['retired_insts'] == cs['retired_insts']
        assert bs['retired_blocks'] == cs['retired_blocks']
        for x in (baseline, control):
            v = read(x/'validation.json')
            reference = Path(v['native_command'][1])
            assert sha(reference/'core0/kernel.elf') == v['elf_sha256']
            assert sha(reference/'manifest.json') == v['bundle_sha256']
            for rel, expected in read(reference/'manifest.json')['file_sha256'].items():
                assert sha(reference/rel) == expected
            assert sha(x/'execution.core0.tensor_weights_bf16.bin') == v['output_sha256']
            assert read(x/'execution.scheduler.json')['skipped_core_cycles'] == [0]
            for filename in ('validation.json','execution.summary.json','execution.core_config.json',
                             'execution.scheduler.json','execution.events.jsonl','comparison.json'):
                hashes[str((x/filename).relative_to(root))] = sha(x/filename)
        old, new = (read(x/'comparison.json') for x in (baseline, control))
        rows.append({'k':k, 'n':64, 'baseline_us':old['native_us'], 'zero_latency_us':new['native_us'],
                     'reduction_percent':100*(1-new['native_us']/old['native_us']),
                     'speedup_model_time':old['native_us']/new['native_us'],
                     'numeric_exact':True,'same_retirement':True,'retired_insts':cs['retired_insts'],
                     'retired_blocks':cs['retired_blocks'], 'drained':True,
                     'control_native_command':cv['native_command'],
                     'new_native_host_seconds':read(control/'execution.scheduler.json')['host_simulation_seconds'],
                     'source':'previous-turn control' if k==128 else 'new run'})
    report={'schema_version':'fp4-sram-first-response-control-1','verified':True,'cases':rows,
            'controls':'same ELF, initial image, binary, core config and bandwidth; adapter first-response argument 660 -> 0 ticks',
            'scope':'full dequant window, excluding boot and completion-doorbell service; zero first latency retains finite transfer time, queues, core timing and clock alignment',
            'production_config_changed':False,'file_sha256':hashes}
    (root/'sram_latency_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    table='\n'.join(f"|{r['k']}×64|{r['baseline_us']:.3f}|{r['zero_latency_us']:.3f}|{r['reduction_percent']:.2f}%|{r['speedup_model_time']:.2f}×|" for r in rows)
    text=f'''# 取消SRAM首响应延迟后的反量化复测

只将原生适配器的首响应参数从660 ticks（10 ns）改为0。三个形状均使用原来相同的ELF、初始输入、SSM binary、核配置及1 TB/s传输带宽；没有改写Vector运算周期。K128复核上一轮已经完成的零延迟证据，本轮新执行K2304与K5120。均为单核、单PE、单Vec，1.65 GHz，seed1017，N64，FP4+E8M0到BF16。

|K×N|原10 ns首响应（μs）|取消首响应后（μs）|耗时下降|模型时间加速比|
|---|---:|---:|---:|---:|
{table}

计时仍为完整反量化路径：入口完成到输出完成，扣除结束doorbell服务，初始化与finisher不计。带宽传输耗时、有限队列、时钟取整、核内取发射/执行/退休和同步仍保留；“首响应为0”不表示所有访存免费。这里的加速比是模拟出来的设备完成时间之比，宿主耗时另列于JSON。

三个case的BF16输出均逐字节等于独立oracle，也与原输出一致；退休指令和block数量与对应10 ns case完全相同，所有请求均有响应，事务排空，stop_code=0。复核ELF、bundle、输入文件、核配置、binary和输出哈希，保留原始事件。

结果表明，原生路径的串行首响应收费造成很大开销。取消后仍有中间张量落SRAM、scale广播与解码、指令和同步成本，不能把剩余的完整时间直接作为纯Vec服务时间。当前生产快速模型与原生lowering仍不是相同数据流，本轮没有重新宣称10%精度通过。

本轮使用测试入口的 `--latency 0 --replay-from 原case目录`；生产硬件配置与64卡decode结果未改动。完整原生命令与逐项哈希保存在 `sram_latency_comparison.json`。

例如在仓库根目录，以新的输出目录复现K5120：

```bash
PYTHONPATH=../.wse-toolchains/wse8-decode/pypto/python \\
../.wse-toolchains/wse8-decode/venv/bin/python designs/wse_parallel/tests/fp4_dequant_ssm.py \\
  --ssm ../.wse-toolchains/wse8-decode/ssm \\
  --binary ../pyCircuit-wse-parallel/docs/gates/logs/wse8-local-address/wse_ssm_probe \\
  --k 5120 --n 64 --latency 0 \\
  --replay-from outputs/fp4_dequant_ssm/k5120_seed1017 \\
  --output outputs/fp4_dequant_ssm_reproduce/k5120_latency0
```
'''
    (root/'sram_latency_comparison_zh.md').write_text(text)
    print(json.dumps({'verified':True,'cases':rows},indent=2))


if __name__ == '__main__':
    main()
