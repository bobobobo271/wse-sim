#!/usr/bin/env python3
"""Render the configured HBM-direct EP64 topology, without simulated results."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render(config, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import FancyBboxPatch, Circle

    config, output = Path(config), Path(output)
    h = json.loads(config.read_text())
    if h.get('hbm_connection_model') != 'direct_per_core_sram':
        raise ValueError('Diagram requires the explicit direct-per-core HBM configuration')
    if (h['cards'], h['servers'], h['cards_per_server'], h['dies_per_card'], h['cores_per_die']) != (64, 8, 8, 4, 34):
        raise ValueError('This diagram layout requires 64 cards, 8 servers and 4 x 34 cores/card')
    output.mkdir(parents=True, exist_ok=True)
    for font in ('/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/STHeiti Light.ttc'):
        if Path(font).exists():
            font_manager.fontManager.addfont(font)
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
            break
    plt.rcParams.update({'font.size': 12, 'svg.fonttype': 'none', 'axes.unicode_minus': False})
    fig, ax = plt.subplots(figsize=(22, 16), dpi=130)
    ax.set_xlim(0, 2200); ax.set_ylim(0, 1600); ax.axis('off')
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    bg, ink, mute, blue, green, orange = '#fafbfc', '#233441', '#576b79', '#3c7ca4', '#268460', '#b37a29'
    fig.patch.set_facecolor(bg)
    def box(x, y, w, ht, fill='#ffffff', edge='#cbd5df', lw=1, radius=10):
        p = FancyBboxPatch((x,y),w,ht,boxstyle=f'round,pad=0,rounding_size={radius}',facecolor=fill,edgecolor=edge,linewidth=lw)
        ax.add_patch(p); return p
    def text(x,y,s,size=12,color=ink,ha='left',weight='normal'):
        ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,fontweight=weight)
    def line(x1,y1,x2,y2,color=blue,lw=1.2,alpha=1):
        ax.plot([x1,x2],[y1,y2],color=color,lw=lw,alpha=alpha,zorder=1)
    def arrow(x1,y1,x2,y2,color=blue,lw=1.8):
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='<->',color=color,lw=lw,shrinkA=0,shrinkB=0))
    def gb(v): return f'{v/1e9:g}'
    def tb(v): return f'{v/1e12:g}'

    text(60,1560,'WSE-lite EP64：HBM 直接连接每个核的 SRAM',26,weight='bold')
    text(60,1520,'连接与带宽取自 hardware.json；HBM 不再经 r37 或普通 NoC 注入。容量、峰值和其他互联配置保留。',14,color=mute)
    box(40,1140,2120,350,fill='#eff4f8')
    for r in range(2):
        x=780+330*r
        box(x,1415,290,48,fill='#dce7ef',edge=blue)
        text(x+145,1439,f'Fabric router {r}',14,ha='center',weight='bold')
    text(1100,1384,f'每 server 共享 {h["server_shared_external_ports"]} × {gb(h["external_port_wire_Bps"])} = {gb(h["server_uplink_wire_Bps"])} GB/s / 方向；每个 router 分担 4 个端口',12,ha='center',color=mute)
    for server in range(8):
        x=65+260*server; center=x+115
        for r in range(2):line(center,1350,925+330*r,1415,lw=.7,alpha=.28)
        box(x,1175,230,175,fill='#ffffff')
        text(center,1327,f'Server {server} · 8 张卡',12,ha='center',weight='bold')
        pts=[(x+40+50*i,1237+40*j) for j in range(2) for i in range(4)]
        for i,a in enumerate(pts):
            for b in pts[i+1:]:line(*a,*b,lw=.6,alpha=.25)
        for i,(cx,cy) in enumerate(pts):
            ax.add_patch(Circle((cx,cy),12,facecolor='#dceaf4',edgecolor=blue,lw=1))
            text(cx,cy,str(server*8+i),7,ha='center')
        text(center,1198,f'两两单向 {gb(h["su_wire_Bps_per_card"]/7)} GB/s',10,ha='center')
    text(65,1156,'全系统：64 张卡 = 1 个模型实例；EP=64、Attention DP=64、ENP=64、跨卡 TP=CP=PP=1',12,color=mute)

    box(40,470,2120,635,fill='#ffffff',edge='#adbfc9',lw=1.4)
    text(65,1075,'任意一张卡：4 Die × 34 核 = 136 个独立 SRAM 端点',20,weight='bold')
    text(65,1042,f'128 个主计算核；8 个辅助核；core {h["core_hz"]/1e9:g} GHz。以下绿色线仅表示直连接口，不增加独立 HBM 总带宽。',12,color=mute)
    box(100,935,2000,78,fill='#e7f4ec',edge=green,lw=1.8)
    text(1100,983,f'HBM {gb(h["hbm_bytes_per_card"])} GB / card  ·  读写共同分享 {tb(h["hbm_Bps_per_card"])} TB/s',21,ha='center',weight='bold',color=green)
    text(1100,953,f'{h["hbm_bytes_per_card"]/(1024**3):.2f} GiB；所有 136 个 SRAM 直接收发；无 NoC flit、无 r37 中转',13,ha='center',color=green)
    for die in range(4):
        x=90+525*die; center=x+230
        box(x,580,460,320,fill='#f5f8fb')
        text(center,875,f'Die {die}：G{2*die} + G{2*die+1} + 2 辅助核',14,ha='center',weight='bold')
        # All 34 cells have their own connection to the one shared HBM service.
        line(center,935,center,845,green,2)
        line(x+18,845,x+442,845,green,1.1)
        for local in range(34):
            row,col=divmod(local,17); cx=x+20+25*col; cy=798-row*67
            if row == 0:
                line(cx,845,cx,cy+18,green,.55,.7)
            else:
                # The lower endpoint has a separate wire through the gap;
                # it does not receive HBM data through the upper SRAM.
                line(cx+12.5,845,cx+12.5,cy+20,green,.55,.7)
                line(cx+12.5,cy+20,cx,cy+20,green,.55,.7)
                line(cx,cy+20,cx,cy+16,green,.55,.7)
            box(cx-10,cy-16,20,32,fill='#e4f3e9' if local<32 else '#fff1d9',edge=green if local<32 else orange,lw=.7,radius=3)
            text(cx,cy,str(die*34+local),6,ha='center')
        text(center,682,f'每核 SRAM {h["sram_bytes_per_core"]/1e6:g} MB  ·  {tb(h["sram_Bps_per_core"])} TB/s',12,ha='center',color=green)
        box(x+34,602,392,52,fill='#e4edf5',edge=blue)
        text(center,635,'8 × 5 mesh NoC · 40 routers',12,ha='center',color=blue)
        text(center,614,f'每方向链路 {gb(h["noc_wire_Bps"])} GB/s · SRAM 间通信',10,ha='center',color=blue)
        for dx in (80,230,380):line(x+dx,710,x+dx,654,blue,.8,.6)
        if die<3:arrow(x+460,620,x+525,620,blue,1.5)
    text(1100,550,f'Die 间：相邻 r38 链接，每方向 {tb(h["interdie_wire_Bps"])} TB/s；HBM 直连流量不占用这些链路',13,ha='center',color=blue)
    text(1100,517,f'每 Die 的 r39 外部接口 {gb(h["noc_wire_Bps"])} GB/s；共享卡级 mesh / NIC 与 server 出口预算',13,ha='center',color=blue)
    text(1100,488,'蓝色路径承载 SRAM↔SRAM、MoE Dispatch/Combine、Engram 请求与返回；远端 HBM 数据先落在远端 SRAM。',12,ha='center',color=mute)

    box(40,55,1020,380,fill='#f3f8f4',edge='#c4dacb')
    text(65,399,'HBM 直连服务：同一时间轴上的共同预约',18,weight='bold',color=green)
    text(65,356,f'服务时间 = {h["hbm_first_ticks"]/66:g} ns + {h["sram_first_ticks"]/66:g} ns + max(总字节 / {tb(h["hbm_Bps_per_card"])} TB/s，',14)
    text(65,324,f'                                                   各端点字节 / {tb(h["sram_Bps_per_core"])} TB/s 的最大值)',14)
    text(65,282,'• HBM 读占用目标 SRAM；HBM 写占用来源 SRAM。',13)
    text(65,250,'• 同卡请求共享 HBM；同核请求共享 SRAM；不同卡可以重叠。',13)
    text(65,218,'• 完成之后数据才可消费；等待与服务采用事件推进。',13)
    text(65,174,'当前仲裁假设：无中间缓存、不可抢占的共同预约。',13,weight='bold')
    text(65,141,'它保守地持有 HBM 与参与 SRAM，直到最慢端点完成。',13)
    text(65,103,'初始延迟、带宽来自现有配置；连接方式由用户明确指定。',12,color=mute)
    box(1090,55,1070,380,fill='#f6f7f9')
    text(1115,399,'固定预算与部署',18,weight='bold')
    text(1115,356,f'每卡 SRAM：136 × {h["sram_bytes_per_core"]/1e6:g} MB = {136*h["sram_bytes_per_core"]/1e9:g} GB（{136*h["sram_bytes_per_core"]/(1024**3):.2f} GiB）',13)
    text(1115,324,f'每卡 15 个端口：7 × 56 GB/s 同 server；8 × 56 GB/s 出 server。',13)
    text(1115,292,'8 卡的外部流量另外共享 server 448 GB/s / 方向。',13)
    text(1115,260,'主干每卡每层 7 个物理专家槽位；draft 每卡每层 3 个。',13)
    text(1115,228,'主干槽位 G0–G6，shared expert 在 G7；draft 使用 G0–G2。',13)
    text(1115,196,'Attention 与专家复用相同计算核，64 heads 每组 8 个。',13)
    text(1115,155,'GB/TB 使用十进制；图中链路速率均为单方向原始线速。',12,color=mute)
    text(1115,123,f'NoC：{h["payload_flit_bytes"]} B payload → {h["wire_flit_bytes"]} B wire；HBM 直连按实际内存字节计。',12,color=mute)
    text(1115,91,'图展示配置与建模假设；不代表已验证的芯片实现。',12,color=mute)
    text(60,26,'配置来源：'+str(config),9,color=mute)
    for suffix in ('svg','png'):
        fig.savefig(output/f'hbm_direct_topology.{suffix}',facecolor=bg)
    plt.close(fig)
    manifest = {'config': str(config.resolve()), 'config_file_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
        'hbm_connection_model': h['hbm_connection_model'], 'hardware': h,
        'scope': 'configuration diagram; no simulated performance numbers',
        'outputs': {name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in ('hbm_direct_topology.svg','hbm_direct_topology.png')}}
    (output/'topology_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'outputs':list(manifest['outputs']), 'config_file_sha256':manifest['config_file_sha256']}))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'configs/fixed_ep64/hardware.json'))
    p.add_argument('--output',default='outputs/fixed_ep64_hbm_direct')
    a=p.parse_args();render(a.config,a.output)
