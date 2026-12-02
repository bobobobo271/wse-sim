#!/usr/bin/env python3
"""Draw the actual configured hierarchy; no simulated timestamps are invented."""
from pathlib import Path
import json,math,argparse,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Circle
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
FONT=FontProperties(fname='/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
plt.rcParams['svg.fonttype']='none'
BLUE='#23628e';GREEN='#27785e';INK='#172b3b';GREY='#677b88';ORANGE='#b56725'
def canvas(w,h):
    fig=plt.figure(figsize=(w/120,h/120),dpi=140);ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,w),ylim=(h,0));ax.axis('off');fig.patch.set_facecolor('#f4f7fa');return fig,ax

def text(ax,x,y,s,size=15,color=INK,ha='left',weight='normal'):
    ax.text(x,y,s,fontsize=size,fontproperties=FONT,color=color,ha=ha,va='top',linespacing=1.45,weight=weight,zorder=4)
def box(ax,x,y,w,h,title,body='',fc='white',ec='#c4d2dc',ts=17,bs=13):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=10',facecolor=fc,edgecolor=ec,linewidth=1.2))
    if title:text(ax,x+14,y+12,title,ts)
    if body:text(ax,x+14,y+45,body,bs)
def line(ax,a,b,color=BLUE,lw=1.5,arrow=False,alpha=1):
    if arrow:ax.add_patch(FancyArrowPatch(a,b,arrowstyle='<->',mutation_scale=11,color=color,linewidth=lw,alpha=alpha))
    else:ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=lw,alpha=alpha)
def save(fig,out,name):
    for ext in ['png','svg']:fig.savefig(out/f'{name}.{ext}',dpi=150)
    plt.close(fig)
def render(out,run):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);run=Path(run)
    hp=ROOT/'configs/fixed_ep64/hardware.json'
    summary=run/'b64/summary.json'
    h=json.loads(summary.read_text())['hardware'] if summary.exists() else json.loads(hp.read_text())
    mesh=h.get('noc_routing')=='mesh_8x5_xy'
    m=json.loads((run/'b64/memory.json').read_text())
    pair=h['su_wire_Bps_per_card']/7/1e9;inside=h['su_wire_Bps_per_card']/1e9
    external=h['server_nic_wire_Bps_per_card']/1e9;shared=h['server_uplink_wire_Bps']/1e9
    ports=h.get('server_shared_external_ports',h['fabric_routers']);card_ports=h.get('card_external_ports',1)
    port_bw=shared/ports;router_bw=shared/h['fabric_routers'];ratio=8*external/shared
    params={'model':'deepseek-ai/DeepSeek-V4.1-Flash-1017','cards':64,'batch_per_rank':64,'global_requests':4096,'context_len':131072,'shared_prefix':126976,'private_suffix':4096,'nextn':3,'tau':3.25,'target_queries_per_rank':256,'draft_queries_per_rank':192,'target_layers':40,'draft_layers':3,'seed':1017,'EP':64,'attention_DP':64,'ENP':64,'cross_card_CP':1,'cross_card_TP':1,'PP':1,'model_instances':1,'iterations':{'warm':1,'measured':1},'pipeline':'expert_streaming','scheduler':'gap_backfill','capture_full_trace':False,'mode':'event-level analytical, synthetic deterministic routing','hardware':h,'hardware_config_sha256':hashlib.sha256(json.dumps(h,sort_keys=True).encode()).hexdigest(),'capacity':m,'provenance_note':h['status']['server_network']}
    (out/'case_parameters.json').write_text(json.dumps(params,ensure_ascii=False,indent=2))
    fig,ax=canvas(1800,1120)
    text(ax,40,23,'当前 b64 仿真配置：64卡 / 8服务器 / 每卡4 Die',24,weight='bold')
    text(ax,40,68,'采用本轮端口带宽与mesh拓扑  ·  EP64 / 请求 owner DP64 / ENP64  ·  每卡batch64，共4096请求  ·  所有链路带宽均为每方向原始线速',14,GREY)
    box(ax,30,108,1740,394,'整机：64卡构成一个模型实例；每服务器HBM 1.024 TB',ts=19)
    box(ax,490,161,300,74,'Fabric Router 0',f'每服务器 {ports//2}×{port_bw:g} = {router_bw:g} GB/s',fc='#e8f2fa',ts=16,bs=12)
    box(ax,1005,161,300,74,'Fabric Router 1',f'每服务器 {ports//2}×{port_bw:g} = {router_bw:g} GB/s',fc='#e8f2fa',ts=16,bs=12)
    xs=[62+i*210 for i in range(8)]
    for i,x in enumerate(xs):
        for ri,rx in enumerate([640,1155]):line(ax,(rx,235),(x+80+ri*18,322),BLUE if ri==0 else GREEN,.8,alpha=.48)
        box(ax,x,322,196,108,f'Server {i}',f'Card {8*i}–{8*i+7}\n8卡 full mesh',ts=15,bs=12)
    text(ax,62,450,f'每服务器外部共享 {ports}×{port_bw:g} = {shared:g} GB/s；每卡外部{card_ports}口在此汇聚（{ratio:g}:1），不重复计算出口带宽。',13)
    text(ax,62,477,'模型假设：两台共享路由器，方向独立；尚未确认与DeepInfer实际64卡scale-up互联等价。',12,ORANGE)
    box(ax,30,525,745,463,'放大一台服务器：8卡之间全连接',ts=19)
    cx,cy,rad=260,755,148;pts=[]
    for i in range(8):
        a=2*math.pi*i/8-math.pi/2;pts.append((cx+rad*math.cos(a),cy+rad*math.sin(a)))
    for i in range(8):
        for j in range(i):line(ax,pts[i],pts[j],BLUE,.8,alpha=.25)
    for i,(x,y) in enumerate(pts):
        ax.add_patch(Circle((x,y),28,facecolor='#e8f2fa',edgecolor=BLUE,zorder=3));text(ax,x,y-10,f'C{i}',14,ha='center')
    text(ax,450,600,'服务器内 mesh',17,BLUE)
    text(ax,450,635,f'每对卡：{pair:g} GB/s/方向\n每卡7条链路合计：\n{inside:g} GB/s/方向\n传播100 ns\ncredit=1024 × 64 B',14)
    text(ax,450,780,'服务器外连接',17,GREEN)
    text(ax,450,815,f'每卡{card_ports}口：共{external:g} GB/s\n整server共享：{shared:g} GB/s\n卡侧传播100 ns\n上联传播500 ns',12)
    text(ax,60,935,'mesh与外部NIC使用独立预算，这是当前模型假设。',13,ORANGE)
    box(ax,800,525,970,463,'放大一张卡：4 Die线形互联，136核',ts=19)
    for d in range(4):
        x=830+d*230
        box(ax,x,620,200,156,f'Die {d}',f'G{2*d} + G{2*d+1}\n32计算 + 2辅助核\n40个router\nSRAM 3.4 GB',fc='#eaf4ee',ts=17,bs=11.5)
        if d<3:line(ax,(x+201,695),(x+228,695),GREEN,2,True)
    text(ax,835,582,'相邻Die链路：10 TB/s/方向；4 ns；credit=16384 × 64 B',14,GREEN)
    for d in range(4):line(ax,(930+d*230,777),(930+d*230,841),GREY,1)
    box(ax,830,841,890,83,'卡级HBM：128 GB容量；全卡共享10 TB/s带宽','全卡共享预算；首包200 ns；4个Die端口r37，各自经mesh服务SRAM。',fc='#fff2df',ts=17,bs=12)
    text(ax,835,945,'主计算核128个：G0–G6承载主干专家槽；G7 shared expert；draft槽复用G0–G2。',13)
    text(ax,40,1011,'总量：256 Die · 8704核（8192主计算 + 512辅助）· 10240个Die内router · HBM 8.192 TB · 可定位本地SRAM 870.4 GB',15)
    text(ax,40,1055,'配置假设：每Die的r37接HBM、r38跨Die、r39接共享卡接口；所有SRAM可独立收发。GB/TB为十进制，128 GB≈119.21 GiB。',13,GREY)
    save(fig,out,'hardware_topology')
    fig,ax=canvas(1800,1030)
    text(ax,40,24,'Die内路由、单核资源与本次内存占用',24,weight='bold')
    box(ax,30,85,890,570,('每Die：40-router完整8×5 mesh，确定性XY路由' if mesh else '旧版：40-router梳状路由'),ts=18)
    for row in range(5):
        for col in range(8):
            x=95+col*99;y=180+row*78
            if col<7:line(ax,(x,y),(x+99,y),BLUE,1.5)
            if (mesh or col==6) and row<4:line(ax,(x,y),(x,y+78),BLUE,3)
    for n in range(40):
        x=95+n%8*99;y=180+n//8*78
        color='#e7eff7' if n<32 else '#eaf4ee' if n<34 else '#f0f0f0' if n<37 else '#ffecd2'
        ax.add_patch(Circle((x,y),22,facecolor=color,edgecolor=BLUE,zorder=3));text(ax,x,y-9,str(n),12,ha='center')
    text(ax,65,550,'r0–31：32主计算核；r32–33：2辅助核；r34–36：保留\nr37：HBM逻辑端点；r38：跨Die；r39：本Die外部出口，4 Die共享卡级NIC/mesh预算',13)
    text(ax,65,608,'mesh与Die出口：128 GB/s/方向，0.5 ns，16 credit；中间router不写入SRAM。',13,ORANGE)
    box(ax,950,85,820,570,'每核：100 MB SRAM / 1.65 GHz',ts=20)
    text(ax,980,145,'SRAM端口：1 TB/s/core，首包10 ns\n单核内部的SRAM访问共享该端口；数据搬运另有MEM资源。',15)
    box(ax,980,223,365,170,'Cube 矩阵单元','配置峰值 / core：\nBF16 13.5168 TFLOP/s\nFP8 54.0672；FP4 108.1344\n当前效率系数：0.55',fc='#e8f2fa',ts=16,bs=13)
    box(ax,1365,223,370,170,'Vec 向量单元','256 B/cycle × 1.65 GHz\n原始422.4 GB/s\n效率系数0.60 → 253.44 GB/s\nFP4先解包，再用BF16 Cube',fc='#eaf4ee',ts=16,bs=13)
    text(ax,980,420,'当前流水暂存：沿用8 MB/core，分成两个4 KB对齐的槽\n每槽上界2.1504 MB；实际槽间距3.997696 MB\n槽释放条件：本M32块输出写入HBM完成；最多两块在途。',15)
    text(ax,980,533,'固定预留 / core：代码3.2 MB；栈0.262144 MB；\nworkspace 4 MB；双缓冲8 MB；通信缓冲1 MB。',14)
    text(ax,980,600,'峰值及效率为模型配置；本次没有重新做SSM核周期校准。',13,ORANGE)
    box(ax,30,685,890,258,'b64实际放置：容量检查通过',ts=19)
    text(ax,60,740,f'每卡HBM占用 {m["per_card_hbm_bytes"]/1e9:.3f} / 128 GB\n每卡本地SRAM占用 {m["per_card_sram_bytes"]/1e9:.3f} / 13.6 GB\n最满核 {max(x["total"] for x in m["per_core"])/1e6:.5f} / 100 MB\n每卡专家FP4+scale常驻 {m["routed_fp4_scales_resident"]/1e9:.3f} GB\nEngram表HBM分片 {m["engram_hbm"]/1e9:.3f} GB；KV {m["kv_bytes"]/1e6:.3f} MB',15)
    box(ax,950,685,820,258,'时间与通信口径',ts=19)
    text(ax,980,740,'统一tick = 1/66 ns；core周期40 ticks；NoC周期33 ticks\n52 B payload → 64 B wire flit（81.25%有效载荷）\nCollective Calendar：8 ns周期，其中6 ns开放\n普通传输不使用此Calendar；传播与排队另外保留\ncredit在此路径中作为速率上界建模，并非逐flit信用队列',14)
    text(ax,40,974,'带宽/容量来自本轮hardware.json与memory.json；模型假设包括延迟、credit、效率及外部互联。全部参数另附JSON。',13,GREY)
    save(fig,out,'hardware_die_core')
    fig,ax=canvas(1800,850)
    text(ax,40,24,'15端口/card：7个内部直连 + 8个外部接口',25,weight='bold')
    text(ax,40,75,f'所有数值为单向带宽。卡侧外部接口总能力与服务器共享出口是两层约束：8×{external:g} → {shared:g} GB/s，汇聚比{ratio:g}:1。',15)
    for c in range(8):
        x=40+(c%4)*215;y=155+(c//4)*165
        box(ax,x,y,190,135,f'Card {c}',f'内部7×{pair:g}={inside:g} GB/s\n外部{card_ports}×{external/card_ports:g}={external:g} GB/s',fc='#e8f2fa',ts=17,bs=11)
    box(ax,40,530,835,126,'服务器内通信：8卡full mesh',f'任意两卡一条{pair:g} GB/s方向链路；7条方向链路/card。\n此预算与右侧跨服务器共享出口分别计账。',ts=18,bs=14)
    box(ax,940,145,810,490,f'8卡共享的服务器出口：{ports}×{port_bw:g}={shared:g} GB/s',ts=18)
    for port in range(8):
        x=965+(port%4)*192;y=228+(port//4)*110
        box(ax,x,y,170,78,f'Port {port}',f'{port_bw:g} GB/s / direction',fc='#eaf4ee',ts=15,bs=10)
    text(ax,970,472,'每个共享Port只有一份服务预算，8张卡的请求在此竞争。\n两个方向独立计账；每条事务按固定规则选择端口。',14)
    text(ax,970,550,'路由器映射假设：Port0–3 → Router0，Port4–7 → Router1。\n端口选择：(source_card + destination_card) % 8。',13,GREY)
    line(ax,(880,285),(932,285),GREEN,3,True)
    text(ax,65,700,'每张卡的8个外部接口可访问这8个共享出口；没有给每张卡再分配一套448 GB/s服务器出口。',16)
    text(ax,65,755,'接口宽度和共享总预算来自本轮用户输入；两台路由器及端口映射是显式模型假设。',14,ORANGE)
    save(fig,out,'server_port_budget')
    print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();render(a.output,a.run)
