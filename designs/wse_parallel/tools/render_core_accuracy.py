"""Render a sealed operator inventory as a self-contained, searchable report."""

import argparse
import hashlib
import json
from pathlib import Path


def render(source, output):
    raw = source.read_bytes()
    inventory = json.loads(raw)
    rows = []
    for category, key in (
        ("核阶段", "stage_configurations"),
        ("完整复合路径", "composite_configurations"),
    ):
        for case in inventory[key]:
            config = case.get("config", {})
            op = config.get("operation", {})
            occurrences = case["occurrences"]
            rows.append(
                {
                    "id": case["case_id"],
                    "category": category,
                    "name": op.get("name", case.get("composite")),
                    "status": case["status"],
                    "config": config or {"stages": case["ordered_stage_configs"]},
                    "cost_basis": case.get("cost_basis"),
                    "instances": len(occurrences),
                    "mapping_examples": occurrences[:4],
                    "reference": case["reference"],
                    "pending": case["pending"],
                }
            )
    data = {
        "source": str(source.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "metadata": {
            k: v
            for k, v in inventory.items()
            if k
            not in (
                "stage_configurations",
                "composite_configurations",
                "operator_case_ids",
            )
        },
        "rows": rows,
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(PAGE.replace("__REPORT_DATA__", payload))
    return {
        "stage_configurations": len(inventory["stage_configurations"]),
        "composite_configurations": len(inventory["composite_configurations"]),
        "sample_count": sum(
            len((r["reference"] or {}).get("samples", [])) for r in rows
        ),
        "source_sha256": data["sha256"],
        "output": str(output.resolve()),
    }


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WSE 核内时延精度逐项对照</title>
<style>
body{font:15px/1.6 system-ui,sans-serif;color:#24334b;background:#f4f6fa;margin:0}main{max-width:1450px;margin:auto;padding:28px}
h1{margin:0 0 12px;font-size:26px}p{max-width:1150px}section,article{background:white;border:1px solid #dce2ec;border-radius:8px;padding:16px;margin:14px 0}
.bar{position:sticky;top:0;background:#f4f6faf5;padding:12px 0;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:1}
input,select{font:inherit;padding:7px;border:1px solid #bbc7d8;border-radius:5px}input{min-width:340px}button{font:inherit;cursor:pointer}
.small{font-size:13px;color:#53627c}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;background:#f5f7fb;padding:12px}
.pass{color:#166446}.fail{color:#a42c37}.pending{color:#8b5a11}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;border-bottom:1px solid #e2e6ed;padding:8px;vertical-align:top}th{background:#edf2f8}td.num{text-align:right;font-variant-numeric:tabular-nums}details{margin:10px 0}.scroll{overflow:auto}code{overflow-wrap:anywhere}
</style><main><h1>WSE 核内时延精度逐项对照</h1>
<p>参考为实际 SuperScalarModel（SSM）核执行；预测为快速离散事件模型。每个样本的绝对相对误差须严格小于 10%。核阶段和完整复合路径分别验收；复合路径还检查各子段，汇总值不能掩盖单项超限。</p>
<p class="small">时间采用统一 tick，1 tick = 1/66 ns，等效核周期 = tick/40（核频 1.65 GHz）。这里评估核内及其本地访存窗口；WSE 网络及端到端时延不设 10% 门槛。原始 JSON 保留全部操作映射，页面只展示前四个映射实例。命令为实际执行记录，重跑时请另设输出目录。</p>
<section id="summary"></section><details><summary>报告来源、版本与复现命令</summary><pre id="metadata"></pre></details>
<div class="bar"><input id="query" aria-label="筛选算子或配置" placeholder="算子名称、配置 ID、shape 或 dtype"><select id="status" aria-label="状态"><option value="">全部状态</option><option value="passed">通过</option><option value="out_of_tolerance">误差超限</option><option value="not_run">未完成</option></select><select id="category" aria-label="范围"><option value="">全部范围</option><option>核阶段</option><option>完整复合路径</option></select><span id="count"></span></div>
<div id="results"></div></main><script type="application/json" id="data">__REPORT_DATA__</script><script>
'use strict';
const report=JSON.parse(document.getElementById('data').textContent), meta=report.metadata;
const statuses={passed:'通过',out_of_tolerance:'误差超限',not_run:'未完成'};
function node(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;}
function details(parent,title,value){const d=node('details');d.append(node('summary',title));d.append(node('pre',typeof value==='string'?value:JSON.stringify(value,null,2)));parent.append(d);}
function fmt(x,d=3){return Number.isFinite(x)?x.toLocaleString('en-US',{maximumFractionDigits:d}):'—';}
function sampleTable(samples){const wrap=node('div',undefined,'scroll'),table=node('table'),head=node('tr');
 ['样本/条件','SSM 等效周期','预测等效周期','绝对误差 / tick','相对误差','状态'].forEach(t=>head.append(node('th',t)));table.append(head);
 for(const [i,s] of samples.entries()){const r=s.reference||{},label=s.test||s.phase||s.panel||i+1;
  const latency=r.latency??r.local_sram_first_ticks, conditions=[String(label),r.seed!==undefined?'seed='+r.seed:'',latency!==undefined?'SRAM 首响应 '+fmt(latency/66)+' ns':''].filter(Boolean).join(' · ');
  const tr=node('tr'),error=s.relative_error,ok=Number.isFinite(error)&&Math.abs(error)<.1;
  [conditions,fmt(s.native_ticks/40),fmt(s.predicted_ticks/40),fmt(Math.abs(s.predicted_ticks-s.native_ticks)),Number.isFinite(error)?fmt(error*100,4)+'%':'—',ok?'通过':'未通过'].forEach((t,j)=>tr.append(node('td',t,j===5?(ok?'pass':'fail'):j?'num':'')));table.append(tr);
 }wrap.append(table);return wrap;}
const info=document.getElementById('summary');
info.append(node('strong','核时延全配置验收：'+(meta.all_latency_configs_passed?'全部通过':'尚未全部通过'),meta.all_latency_configs_passed?'pass':'pending'));
const maxError=meta.max_all_paired_absolute_relative_error;
info.append(node('p',`核阶段 ${meta.unique_stage_configurations} 项，${JSON.stringify(meta.stage_status_counts)}；完整复合路径 ${meta.unique_composite_configurations} 项，${JSON.stringify(meta.composite_status_counts)}。已配对项最大绝对相对误差 ${Number.isFinite(maxError)?fmt(maxError*100,4)+'%':'尚无数据'}。`));
info.append(node('p','整体核内宿主加速比：'+(meta.overall_paired_core_host_speedup===null?'尚未完成同负载测量':fmt(meta.overall_paired_core_host_speedup)+' 倍')+'。局部窗口倍率不替代这一结果。'));
document.getElementById('metadata').textContent=JSON.stringify({source:report.source,sha256:report.sha256,...meta},null,2);
function refresh(){const query=document.getElementById('query').value.toLowerCase(),status=document.getElementById('status').value,category=document.getElementById('category').value;
 const matches=report.rows.filter(r=>(!status||r.status===status)&&(!category||r.category===category)&&(!query||JSON.stringify([r.name,r.id,r.config]).toLowerCase().includes(query)));
 const results=document.getElementById('results');results.replaceChildren();document.getElementById('count').textContent=matches.length+' / '+report.rows.length+' 个配置';
 for(const r of matches){const box=node('article'),title=node('details'),state=r.status==='passed'?'pass':r.status==='not_run'?'pending':'fail';
  title.append(node('summary',`${r.name} · ${r.category} · ${statuses[r.status]||r.status} · ${r.id}`,state));
  title.addEventListener('toggle',()=>{if(!title.open||title.dataset.loaded)return;title.dataset.loaded='1';
   title.append(node('p',`${r.instances} 个映射实例；时序依据：${r.cost_basis||'各核阶段的连续执行路径'}`,'small'));
   if(r.pending)title.append(node('p',r.pending,'pending'));
   details(title,'配置与 PyPTO 映射',{config:r.config,mapping_examples:r.mapping_examples});
   const ref=r.reference;if(ref){title.append(sampleTable(ref.samples));for(const [i,s] of ref.samples.entries()){if(s.component_checks){const d=node('details');d.append(node('summary',`样本 ${i+1}：各子段误差`));d.append(sampleTable(s.component_checks));title.append(d);}}
    details(title,'原始证据、内核哈希与实际执行命令',ref);}
  });box.append(title);results.append(box);
 }}
for(const id of ['query','status','category'])document.getElementById(id).addEventListener('input',refresh);refresh();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.inventory, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
