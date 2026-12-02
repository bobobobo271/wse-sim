"""Plots only recorded scheduler events and measured candidate result files."""
import csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

ROOT=Path(__file__).resolve().parents[1]

def frontier(rows):
    return sorted([r for r in rows if not any(s['X_tokens_s_user']>=r['X_tokens_s_user'] and s['Y_tokens_s_card']>=r['Y_tokens_s_card'] and (s['X_tokens_s_user']>r['X_tokens_s_user'] or s['Y_tokens_s_card']>r['Y_tokens_s_card']) for s in rows)],key=lambda r:r['X_tokens_s_user'])

def previews(out):
    trace=out/'trace';p=json.loads((trace/'preview_events.json').read_text());m=json.loads((trace/'trace_manifest.json').read_text())
    t0=m['start_tick'];scale=66e6
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(15,9))
    colors={'cube':'#dc6653','vec':'#6399cc','hbm':'#e3b64d','link':'#76aa85','mem':'#a27ab0','sram':'#b0bcc7'}
    layers={}
    for e in p['bounds']:
        if e['kind']=='link':continue
        key=(e['card'],e['layer'])
        if key not in layers:layers[key]=[e['start_tick'],e['end_tick']]
        else:layers[key]=[min(layers[key][0],e['start_tick']),max(layers[key][1],e['end_tick'])]
    for (card,layer),(start,end) in layers.items():
        color='#9164ad' if 40<=layer<=42 else '#dc9b35' if layer==43 else ('#4c81ad' if layer%2 else '#8bb7ce')
        ax.plot([(start-t0)/scale,(end-t0)/scale],[card,card],color=color,lw=3,solid_capstyle='butt')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#9164ad',label='Draft layers 40–42'),Patch(color='#4c81ad',label='Target layers 0–39 (alternating)'),Patch(color='#dc9b35',label='Head / sampling')],ncol=3,loc='upper center')
    ax.set(xlim=(0,(m['end_tick']-t0)/scale),ylim=(-1,64),xlabel='Simulated time from measured iteration start (ms)',ylabel='Physical card',title='64-card WSE-lite: layer progress through one complete speculative iteration')
    fig.text(.5,.005,'Bars show layer progress spans, including waits; they do not represent continuous compute utilization.',ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(out/'perfetto_overview.png',dpi=150);plt.close(fig)
    detail=p['detail'];core=[e for e in detail if e.get('core_id') in [0,1]]
    fig,ax=plt.subplots(figsize=(15,6));keys=sorted(set(e['resource'] for e in core));names=[k.replace('System/Cards/Card 0/','') for k in keys]
    for i,key in enumerate(keys):
        seg=[(( (e['start_tick']-t0)/scale,i),((e['end_tick']-t0)/scale,i)) for e in core if e['resource']==key]
        ax.add_collection(LineCollection(seg,colors=colors.get(key.split('/')[-1].lower(),'gray'),linewidths=8))
    lo=min(e['start_tick'] for e in core);hi=min(max(e['end_tick'] for e in core),lo+int(0.25*scale))
    ax.set(xlim=((lo-t0)/scale,(hi-t0)/scale),ylim=(-1,len(keys)),yticks=range(len(keys)),yticklabels=names,xlabel='Global measured time (ms)',title='Card 0 / Die 0 / cores 0–1 / units — first 250 µs of layer 20')
    fig.tight_layout();fig.savefig(out/'perfetto_core_detail.png',dpi=160);plt.close(fig)
    # Follow a real HBM -> coalesced NoC -> core compute boundary.
    mem=next(e for e in detail if e['op_name']=='attention.weight_refill')
    group=[e for e in detail if e['op_name'].startswith('attention.weight_refill') or (e.get('core_id')==0 and e['op_name'].startswith('attention.q_a_kv_projection'))]
    group=sorted(group,key=lambda x:(x['start_tick'],x['event_id']))
    hbm=[e for e in group if e['op_name']=='attention.weight_refill'][:1]
    links=[e for e in group if 'noc_scatter' in e['op_name'] and e.get('kind')=='link'][:4]
    units=[e for e in group if e.get('core_id')==0][:3]
    selected=hbm+links+units
    fig,ax=plt.subplots(figsize=(15,6));base=mem['start_tick']
    for i,e in enumerate(selected):
        a=(e['start_tick']-base)/66000;b=(e['end_tick']-base)/66000
        ax.plot([a,b],[i,i],lw=10,color=colors.get(e.get('kind'),'gray'),solid_capstyle='butt')
        ax.text(a,i+.2,f"event {e['event_id']} · {e['bytes']:,} B",fontsize=8)
    # Explicit dependency relationships through joins, drawn at the observed
    # group-completion boundaries. No adjacency-based invented dependencies.
    if links and units:
        ax.annotate('',xy=((links[0]['start_tick']-base)/66000,1),xytext=((mem['end_tick']-base)/66000,0),arrowprops={'arrowstyle':'->','color':'#555'})
        ax.annotate('',xy=((units[0]['start_tick']-base)/66000,len(hbm)+len(links)),xytext=((max(e['end_tick'] for e in links)-base)/66000,len(hbm)+len(links)-1),arrowprops={'arrowstyle':'->','color':'#555'})
    ax.set(yticks=range(len(selected)),yticklabels=[e['op_name']+'\n'+e['resource'].split('/')[-1] for e in selected],xlabel='Time from weight request (µs)',ylim=(-.7,len(selected)),title='Layer 20, Card 0: HBM → tree NoC reservation → SRAM → Cube → MEM')
    ax.set_xlim(left=-1,right=max((e['end_tick']-base)/66000 for e in selected)*1.18)
    ax.invert_yaxis();fig.tight_layout();fig.savefig(out/'perfetto_dataflow_detail.png',dpi=160);plt.close(fig)

def render(out):
    out=Path(out);src=json.loads((ROOT/'configs/comparison/950dt_digitized.json').read_text())
    rows=json.loads((out/'candidates.json').read_text())
    points=src['points']
    # Accommodate explicit field names in the locked digitization file.
    print('digitization fields',points[0].keys(),flush=True)
    xs=[p['tokens_per_s_per_user'] for p in points]
    ys=[p['tokens_per_s_per_card'] for p in points]
    if any(x is None for x in xs):raise ValueError('unknown digitization schema')
    baseline=sorted([r for r in rows if not r['optimized']],key=lambda r:r['X_tokens_s_user'])
    opt=frontier([r for r in rows if r['optimized']])
    fig,(ax,zoom)=plt.subplots(2,1,figsize=(12,10),gridspec_kw={'height_ratios':[2,1]})
    ax.plot(xs,ys,'o-',color='#d97b34',label='950DT official offline benchmark (PNG digitized ±2 px)')
    for label,rr,color in [('WSE-lite fixed EP64 prediction',baseline,'#688fc8'),('WSE-lite optimized Pareto prediction',opt,'#43956e')]:
        ax.plot([r['X_tokens_s_user'] for r in rr],[r['Y_tokens_s_card'] for r in rr],'o-',label=label,color=color)
        zoom.plot([r['X_tokens_s_user'] for r in rr],[r['Y_tokens_s_card'] for r in rr],'o-',label=label,color=color)
        for r in rr:
            if r['optimized'] or r['batch_total'] in (512,2048,16384):
                zoom.annotate(f"B={r['batch_total']} / EP{r['ep']}",(r['X_tokens_s_user'],r['Y_tokens_s_card']),fontsize=7,xytext=(4,5),textcoords='offset points')
    ax.set(xlabel='Per-user generated tokens/s',ylabel='Generated tokens/s/card',title='DeepSeek-V4.1-Flash-1017 · 64 cards · S=131072\nnextn=3, acceptance=75%, τ=3.25 · WSE analytical prediction')
    ax.grid(alpha=.2);ax.legend(fontsize=9);ax.set_xlim(left=0);ax.set_ylim(bottom=0)
    zoom.set(xlabel='Per-user generated tokens/s',ylabel='Generated tokens/s/card',title='WSE prediction detail (same points; expanded axes)')
    zoom.grid(alpha=.2);zoom.set_xlim(left=0);zoom.set_ylim(0,max(r['Y_tokens_s_card'] for r in opt+baseline)*1.15)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'decode_pareto_950dt_vs_wse_lite.{ext}',dpi=170)
    plt.close(fig)
    common=[]
    if len(opt)>=2:
        a,b=max(min(xs),opt[0]['X_tokens_s_user']),min(max(xs),opt[-1]['X_tokens_s_user'])
        if a<=b:
            order=np.argsort(xs)
            for x in np.linspace(a,b,8):
                ref=float(np.interp(x,np.array(xs)[order],np.array(ys)[order]))
                pred=float(np.interp(x,[r['X_tokens_s_user'] for r in opt],[r['Y_tokens_s_card'] for r in opt]))
                common.append({'X_tokens_s_user':x,'950dt_interpolated_Y':ref,'wse_interpolated_Y':pred,'ratio':pred/ref})
    (out/'pareto_frontier.json').write_text(json.dumps(opt,indent=2));(out/'common_speed_comparison.json').write_text(json.dumps({'method':'piecewise linear readout within common point range only','points':common},indent=2))
    fields=['batch_total','ep','instances','b_per_rank','optimized','T_step_seconds','X_tokens_s_user','Y_tokens_s_card','host_simulation_seconds','events']
    with (out/'wse_candidates.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    with (out/'950dt_digitized.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    if (out/'trace/preview_events.json').exists():previews(out)
