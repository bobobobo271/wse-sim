"""Fixed-policy analytical workload. No placement search and no numerical oracle.

M32/K128/N64 template counts are aggregated, with explicit M-tail padding,
per-core N tiles and Vec K-reduction. Routed weights are physically resident.
"""
import math
from collections import defaultdict
import numpy as np
from comparison.workload import Workload as PreviousWorkload
from comparison.scheduler import Scheduler,Done,split
from comparison.topology import resources,router
from .mapping import GROUPS,MAIN,AUX,align,columns,packed,physical,slot_table
from .network import hbm_router

class Workload(PreviousWorkload):
    def __init__(self,h,m,batch,capture=False,scheduling_policy="gap_backfill",pipeline_policy="serial"):
        assert batch in [512,1024,2048,4096,8192,16384]
        self.h=h;self.m=m;self.batch=batch;self.b=batch//64;self.ep=64;self.optimized=True
        self.s=Scheduler(h,capture,scheduling_policy);resources(self.s)
        self.ledger=defaultdict(lambda:{'FLOPs':0,'logical_bytes':0,'calls':0})
        self.state={};self.iteration=0;self.route_cursor=0
        self.current_cores=MAIN;self.weights={};self.allocations=[]
        self.routing=[];self.route_totals=[]
        rng=np.random.default_rng(h['seed'])
        for it in range(2):
            for layer in [40,41,42,*range(40)]:
                draft=layer>=40;ne,top,q=(128,3,self.b*3) if draft else (384,6,self.b*4)
                route={};totals=np.zeros((64,3 if draft else 7),dtype=np.int64)
                for owner in range(64):
                    # Uniform starting expert, fixed coprime spacing: distinct top-k.
                    ids=(rng.integers(0,ne,(q,1))+np.arange(top)*17)%ne
                    counts=defaultdict(int)
                    for qi,row in enumerate(ids):
                        for expert in row:
                            card,slot=physical(int(expert),owner,qi,layer,draft)
                            counts[card,slot]+=1;totals[card,slot]+=1
                    route[owner]=dict(counts)
                assert int(totals.sum())==64*q*top
                self.routing.append(route);self.route_totals.append(totals)
        self.memory=self.capacity()
        if pipeline_policy not in ('serial','expert_double_buffer','expert_streaming'):
            raise ValueError(pipeline_policy)
        self.pipeline_policy=pipeline_policy;self.expert_banks={}
        from .pipeline import bank_layout
        self.pipeline_layout=bank_layout(h['core_staging_bytes']) if pipeline_policy!='serial' else None
        self.pipeline_stats={'tiles':0,'reuses':0,'max_inflight_tiles':0,'overlapping_tile_starts':0,'lease_samples':[],'early_input_tiles':0,'early_return_buckets':0,'contribution_rows':0}
        self.phase=None

    def specs(self):
        """Actual matrix storage shapes and fixed output-column owners."""
        for layer in range(43):
            for name,k,n,dt,cores in [('q_a',5120,1280,'fp8',MAIN),('kv',5120,512,'fp8',GROUPS[0]),
                ('wo_b',8192,5120,'fp8',MAIN),('mhc_attn',20480,24,'fp32',GROUPS[0]),
                ('mhc_ffn',20480,24,'fp32',GROUPS[0]),('router',5120,128 if layer>=40 else 384,'fp32',GROUPS[0])]:
                yield f'{layer}.{name}',k,n,dt,cores
            for g in range(8):
                yield f'{layer}.q_b.{g}',1280,4096,'fp8',GROUPS[g]
                yield f'{layer}.wo_a.{g}',4096,1024,'bf16',GROUPS[g]
            for name,k,n in [('gate',5120,2304),('up',5120,2304),('down',2304,5120)]:
                yield f'{layer}.shared.{name}',k,n,'fp8',GROUPS[7]
            if layer in (2,8,14,20):
                ratio=self.m['compress_ratios'][layer]
                yield f'{layer}.compress',5120,512,'fp32' if ratio==2 else 'bf16',GROUPS[0]
                if ratio==2:yield f'{layer}.compress_gate',5120,512,'fp32',GROUPS[0]
                yield f'{layer}.index_k',512,128,'bf16',GROUPS[0]
            if layer in (2,8,14,20,24,28,32,36):
                yield f'{layer}.index_q',1280,4096,'fp8',MAIN
                yield f'{layer}.index_weight',5120,32,'bf16',GROUPS[0]
            if layer in (1,14):yield f'{layer}.engram',6144,25600,'fp8',MAIN
        yield 'lm_head',5120,129280,'bf16',MAIN
        yield 'dspark.feature',15360,5120,'fp8',MAIN
        yield 'dspark.main_kv',5120,1536,'fp8',MAIN
        yield 'dspark.markov',256,129280,'bf16',MAIN

    def capacity(self):
        usage=[0]*136;public=[0]*136;shared=[0]*136;routed=[0]*136
        def allocate(core,name,size,category):
            start=align(usage[core]);end=start+align(size)
            self.allocations.append({'core':core,'tensor':name,'category':category,'offset':start,'valid_bytes':size,'allocated_bytes':end-start})
            usage[core]=end;return end-start
        # Every physical expert has a unique persistent shard across all layers.
        for draft,layers,slots in [(False,range(40),range(7)),(True,range(40,43),range(3))]:
            for layer in layers:
                for slot in slots:
                    for name,k,n in [('gate',5120,2304),('up',5120,2304),('down',2304,5120)]:
                        spec=columns(n)
                        for i,c in enumerate(GROUPS[slot]):
                            size=sum(packed(k,pad,'fp4') for _,_,pad in spec[i])
                            routed[c]+=allocate(c,f'{layer}.slot{slot}.{name}',size,'routed_fp4_scales')
        reserve=sum(self.h[k] for k in ('core_code_bytes','core_stack_bytes','core_workspace_bytes','core_staging_bytes','core_comm_bytes'))
        for c in range(136):
            for label,key in [('code','core_code_bytes'),('stack','core_stack_bytes'),('workspace','core_workspace_bytes'),('double_buffer','core_staging_bytes'),('communication','core_comm_bytes')]:allocate(c,label,self.h[key],'reserved')
        # Immutable prefix index working set on auxiliary cores, owner HBM authoritative.
        index=(3*(126976//2)+126976)*68
        for i,c in enumerate(AUX):allocate(c,'shared_index_prefix',split(index,8,i),'index_cache')
        for name,k,n,dt,cores in self.specs():
            shards=columns(n,len(cores));entry=[]
            for i,c in enumerate(cores):
                size=sum(packed(k,pad,dt) for _,_,pad in shards[i])
                is_shared='.shared.' in name;budget=self.h['shared_weight_budget_per_core'] if is_shared else self.h['public_weight_budget_per_core']
                spent=shared[c] if is_shared else public[c]
                resident=bool(size and spent+align(size)<=budget and align(usage[c])+align(size)<=self.h['sram_bytes_per_core'])
                if resident:
                    delta=allocate(c,name,size,'shared_weight' if is_shared else 'public_weight')
                    if is_shared:shared[c]+=delta
                    else:public[c]+=delta
                entry.append({'core':c,'bytes':size,'resident':resident,'columns':shards[i]})
            self.weights[name]={'k':k,'n':n,'dtype':dt,'shards':entry}
        kv=356*(3*(126976//2)+126976+self.b*(3*((4096+8)//2)+4096+8))
        swa=self.b*43*136*528
        dense=9846748608+1340866560+114247680+7932874632-3*128*18800640
        routed_hbm=(40*7+3*3)*18800640
        # A full private index merge and MoE input/output spool. Same address
        # layout is reserved for b=256 at all six points; valid sizes vary only.
        spool=256*4*136*512*8+256*4*6*5120*4
        hbm=dense+routed_hbm+202758032400//64+kv+swa+spool
        assert max(usage)<=100000000 and hbm<=128000000000
        rows=[{'core':c,'group':next((g for g,cs in enumerate(GROUPS) if c in cs),None),'role':'matrix' if c in MAIN else 'auxiliary','routed_fp4_scales':routed[c],'public_weights':public[c],'shared_weights':shared[c],'total':usage[c]} for c in range(136)]
        return {'within_capacity':True,'per_card_hbm_bytes':hbm,'per_card_sram_bytes':sum(usage),'per_core':rows,
                'routed_fp4_scales_resident':sum(routed),'public_resident':sum(public),'shared_resident':sum(shared),
                'dense_backing':dense,'routed_physical_backing':routed_hbm,'engram_hbm':202758032400//64,
                'kv_bytes':kv,'swa_bytes':swa,'hb_workspace_spool':spool,'index_prefix_sram':index,
                'fixed_placement_across_batches':True,'init_minimum_seconds':sum(usage)/10e12,'initialization_measured':False}

    def stage(self,card,name,deps,flops,traffic,*,unit='Vec',dtype='bf16',shape=None,cores=None,per_core=None,output_bytes=None,outputs=None,**meta):
        cores=tuple(cores or self.current_cores);s=self.s;deps=tuple(deps)
        parts=per_core or [(split(int(flops),len(cores),i),split(int(traffic),len(cores),i)) for i in range(len(cores))]
        flops=sum(f for f,n in parts);traffic=sum(n for f,n in parts)
        self.ledger[name]['FLOPs']+=flops;self.ledger[name]['logical_bytes']+=traffic;self.ledger[name]['calls']+=1
        ready=max((d.end for d in deps),default=0);ends=[]
        for i,(c,(f,n)) in enumerate(zip(cores,parts)):
            if not f and not n:continue
            key=f'System/Cards/Card {card}/Die {c//34}/Core {c}'
            read_ticks=660+math.ceil(n*66e9/self.h['sram_Bps_per_core'])
            ct=640+math.ceil(f*66e9/(self.h['cube_flops_per_s_per_core'][dtype]*self.h['cube_efficiency'])) if unit=='Cube' else 320+math.ceil(max(n,f*4)*66e9/(256*self.h['core_hz']*self.h['vec_efficiency']))
            written=outputs[i] if outputs is not None else split(output_bytes,len(cores),i) if output_bytes is not None else math.ceil(n/8)
            wt=40+math.ceil(written*66e9/self.h['sram_Bps_per_core'])
            if not s.capture or s.context.get('iteration_id')!=1:
                t=ready
                for resource,duration,nb,ff in [(key+'/SRAM',read_ticks,n,0),(key+'/'+unit,ct,0,f),(key+'/MEM',wt,written,0)]:
                    start,end=s.allocate(resource,t,duration);st=s.stats[resource]
                    st['bytes']+=nb;st['flops']+=ff;st['busy_ticks']+=duration;st['queue_ticks']+=start-t;st['events']+=1;t=end
                s.count+=3;ends.append(Done(s.count-1,t))
            else:
                cm=dict(meta)
                if 'output_columns_by_lane' in cm:cm['output_columns']=cm.pop('output_columns_by_lane')[i]
                read=s.event(name+'.read',key+'/SRAM',deps,ticks=read_ticks,nbytes=n,**cm)
                task=s.event(name,key+'/'+unit,[read],ticks=ct,flops=f,dtype=dtype,tensor_tile_range={'core_partition':i,'cores':len(cores),'shape':shape},estimate_source='fixed template analytical per-core cost',**cm)
                ends.append(s.event(name+'.writeback',key+'/MEM',[task],ticks=wt,nbytes=written,**cm))
        return s.join(name+'.all_shards',ends or deps)

    def fetch_to(self,card,nbytes,deps,name,cores,**meta):
        nbytes=int(nbytes);read=self.s.memory(card,nbytes,deps,name,**meta)
        return self.s.tree([(card*160+c//34*40+37,router(card,c),split(nbytes,len(cores),i)) for i,c in enumerate(cores)],[read],name+'.noc_scatter')

    def fetch(self,card,nbytes,deps,name,**meta):return self.fetch_to(card,nbytes,deps,name,self.current_cores)

    def weight(self,card,nbytes,deps,name):
        # Fallback only for aggregated inherited DSpark/Engram operations.
        # These weights stay in HBM; explicit matrices use tensor placement.
        return self.fetch_to(card,math.ceil(nbytes),deps,name,MAIN)

    def collective(self,card,dep,nbytes,name,cores,broadcast=True):
        root=cores[0]
        gathered=self.s.tree([(router(card,c),router(card,root),split(nbytes,len(cores),i)) for i,c in enumerate(cores)],[dep],name+'.gather',collective=True)
        if not broadcast:return gathered
        return self.s.tree([(router(card,root),router(card,c),nbytes) for c in cores],[gathered],name+'.broadcast',broadcast=True,collective=True)

    def tp(self,card,dep,nbytes,name):return self.collective(card,dep,nbytes,name,self.current_cores)

    def gemm(self,card,name,key,m,deps,*,k=None,n=None,cores=None,storage=None):
        if key in self.weights:
            info=self.weights[key];k,n,storage=info['k'],info['n'],info['dtype'];shards=info['shards'];cores=tuple(x['core'] for x in shards)
        else:
            cores=tuple(cores);shards=[{'core':c,'bytes':sum(packed(k,pad,storage) for _,_,pad in tiles),'resident':True,'columns':tiles} for c,tiles in zip(cores,columns(n,len(cores)))]
        miss=sum(x['bytes'] for x in shards if not x['resident'])
        loaded=self.fetch_to(card,miss,deps,name+'.weight_refill',cores) if miss else self.s.join(name+'.resident',deps)
        mt=math.ceil(m/32);kp=math.ceil(k/128)*128
        parts=[];converted=[];reductions=[]
        for shard in shards:
            width=sum(pad for _,_,pad in shard['columns']);valid=sum(v for _,v,_ in shard['columns'])
            if not width:
                parts.append((0,0));converted.append((0,0));reductions.append((0,0));continue
            f=2*(mt*32)*kp*width
            # Fixed M tiles reuse resident backing but refill local tile operands.
            traffic=mt*(shard['bytes']+32*kp*2)+m*width*4
            parts.append((f,traffic));converted.append((mt*k*width*4,mt*(shard['bytes']+k*width*2)))
            reductions.append((max(0,math.ceil(k/128)-1)*mt*32*width,mt*32*width*8))
        if storage=='fp4':
            loaded=self.stage(card,name+'.fp4_unpack_scale',[loaded],0,0,cores=cores,per_core=converted,output_bytes=0,
                logical_dtype='fp4_packed+scale32',converted_dtype='bf16',scratch_max_bytes=2*128*64*2)
        compute_dtype=self.h['fp4_compute_dtype'] if storage=='fp4' else storage
        compute=self.stage(card,name,[loaded],0,0,unit='Cube',dtype=compute_dtype,cores=cores,per_core=parts,outputs=[m*sum(v for _,v,_ in x['columns'])*4 for x in shards],shape=[m,k,n],
                logical_FLOPs=2*m*k*n,padded_M=mt*32,padded_K=kp,tile=[32,128,64],weight_tensor=key,
                output_columns_by_lane=[x['columns'] for x in shards],group_id=next((g for g,v in enumerate(GROUPS) if tuple(cores)==v),-1))
        return self.stage(card,name+'.k_reduce',[compute],0,0,cores=cores,per_core=reductions,outputs=[m*sum(v for _,v,_ in x['columns'])*2 for x in shards],
                          reduction='FP32 partial sum across K128 tiles; no free allreduce')

    def mhc(self,card,dep,q,name):
        suffix='mhc_ffn' if 'ffn' in name else 'mhc_attn';layer=self.s.context['layer_id']
        coeff=self.gemm(card,name+'.coefficients',f'{layer}.{suffix}',q,[dep])
        coeff=self.s.tree([(router(card,GROUPS[0][0]),router(card,c),q*24*4) for c in AUX],[coeff],name+'.coefficient_delivery',broadcast=True)
        v=self.stage(card,name+'.sinkhorn_norm',[coeff],q*(20*16*12+5120*4*3),q*5120*8,cores=AUX)
        return self.stage(card,name+'.mix',[v],q*5120*4*20,q*5120*8,cores=MAIN)

    def attention(self,card,dep,layer,q,draft):
        # Fixed M32 stream keeps complete broadcasts and quantized working sets
        # below explicitly reserved per-core buffers, at every batch point.
        s=self.s;chunks=[];chain=dep
        for first in range(0,q,32):
            rows=min(32,q-first);s.context['query_tile']=first//32
            pre=self.mhc(card,chain,rows,'mHC.attn_pre')
            qa=self.gemm(card,'attention.q_a',f'{layer}.q_a',rows,[pre])
            qa=self.collective(card,qa,rows*1280*2,'attention.q_a_allgather',MAIN)
            kv=self.gemm(card,'attention.kv',f'{layer}.kv',rows,[pre])
            kv=self.stage(card,'attention.kv_norm_rope_quant',[kv],rows*512*14,rows*512*8,cores=GROUPS[0])
            ratio=self.m['compress_ratios'][layer] if not draft else 0
            if not draft and layer in (2,8,14,20):
                comp=self.gemm(card,'kv.compression',f'{layer}.compress',rows,[pre])
                if ratio==2:
                    gate=self.gemm(card,'kv.compression_gate',f'{layer}.compress_gate',rows,[pre])
                    comp=self.stage(card,'kv.pool_norm_quant',[comp,gate],rows*512*24,rows*512*12,cores=GROUPS[0])
                comp=self.gemm(card,'index.key_projection',f'{layer}.index_k',rows//ratio,[comp])
                self.state[card,layer]=s.memory(card,(rows//ratio)*356,[comp],'kv.packed_append',source_layer=layer,version=self.iteration+1,query_tile=first//32)
                kv=s.join('kv.append_visible',[kv,self.state[card,layer]])
            if not draft and layer in (2,8,14,20,24,28,32,36):
                src=max(x for x in (2,8,14,20) if x<=layer);length=131072//(2 if src<20 else 1)
                if layer>20:length=16384
                iq=self.gemm(card,'index.query_projection',f'{layer}.index_q',rows,[qa,kv])
                iw=self.gemm(card,'index.weight_projection',f'{layer}.index_weight',rows,[pre])
                prefix=min(length,126976//(2 if src<20 else 1)) if layer<=20 else 0
                ext=self.fetch_to(card,rows*(length-prefix)*68,[iq,iw],'index.private_or_candidate_read',MAIN)
                cache=s.tree([(router(card,AUX[i//16]),router(card,c),split(prefix*68,128,i)) for i,c in enumerate(MAIN)],[iq], 'index.prefix_cache_delivery')
                iq=self.stage(card,'index.query_key_dequant',[ext,cache],rows*length*128*2,rows*length*68,cores=MAIN)
                score=self.stage(card,'index.score',[iq],2*rows*32*128*length,rows*length*68,unit='Cube',dtype='bf16',cores=MAIN,shape=[rows,32,128,length])
                local=self.stage(card,'index.local_topk',[score],rows*length*12,rows*length*4,cores=MAIN)
                size=rows*128*min(512,math.ceil(length/128))*8
                gathered=s.tree([(router(card,c),hbm_router(card,c//34),split(size,128,i)) for i,c in enumerate(MAIN)],[local],'index.candidate_gather',collective=True)
                spool=s.memory(card,size,[gathered],'index.merge_workspace_write')
                merge=self.fetch_to(card,size,[spool],'index.merge_workspace_read',AUX)
                chosen=self.stage(card,'index.candidate_merge_topk',[merge],rows*128*512*12,size,cores=AUX)
                self.state[card,'index',first]=chosen
            selected=512 if ratio else 0
            selectdep=self.state.get((card,'index',first),kv)
            # Each group reads through its local die HBM interface. All eight
            # returned copies consume the SAME card-level HBM service budget.
            amount=rows*(selected*288+128*528)
            read_deps=[kv,selectdep]
            swa=s.memory(card,rows*528,[kv],'attention.swa_append',ring_size=128,query_tile=first//32)
            group_outputs=[]
            for g,cores in enumerate(GROUPS):
                query=self.gemm(card,'attention.q_b',f'{layer}.q_b.{g}',rows,[qa])
                query=self.stage(card,'attention.q_norm_rope',[query],rows*4096*14,rows*4096*4,cores=cores)
                query=self.collective(card,query,rows*4096*2,'attention.group_query_gather',cores)
                # Local-port stream fans out over this die mesh; no other SRAM
                # acts as an HBM relay. Long KV backing remains owner-local.
                read=s.memory(card,amount,read_deps,'attention.kv_working_set_read',target_die=cores[0]//34,group_id=g)
                delivery=s.tree([(hbm_router(card,cores[0]//34),router(card,c),amount) for c in cores],[read],f'attention.kv_delivery.G{g}',broadcast=True)
                dq=self.stage(card,'attention.kv_unpack_scale',[delivery],rows*(selected+128)*512*4,amount,cores=cores,converted_dtype='bf16')
                pos=128+selected+(3 if draft else 4)
                qk=self.stage(card,'attention.qk',[query,dq,swa],2*32*8*512*(math.ceil(pos/64)*64),rows*8*pos*4,unit='Cube',dtype='bf16',cores=cores,shape=[rows,8,pos,512],head_range=[g*8,(g+1)*8])
                soft=self.stage(card,'attention.softmax',[qk],rows*8*pos*12,rows*8*pos*4,cores=cores)
                av=self.stage(card,'attention.av',[soft],2*32*8*512*(math.ceil(pos/128)*128),rows*8*512*4,unit='Cube',dtype='bf16',cores=cores,head_range=[g*8,(g+1)*8])
                av=self.stage(card,'attention.av_k_reduce',[av],32*8*512*(math.ceil(pos/128)-1),32*8*512*8,cores=cores)
                av=self.collective(card,av,rows*4096*2,'attention.head_output_gather',cores)
                group_outputs.append(self.gemm(card,'attention.wo_a',f'{layer}.wo_a.{g}',rows,[av]))
            out=s.join('attention.eight_output_groups',group_outputs)
            out=self.collective(card,out,rows*8192*2,'attention.output_groups_allgather',MAIN)
            out=self.gemm(card,'attention.wo_b',f'{layer}.wo_b',rows,[out])
            out=self.collective(card,out,rows*5120*2,'attention.hidden_allgather',MAIN)
            chain=self.stage(card,'mHC.attn_post',[out],rows*5120*40,rows*5120*8,cores=MAIN)
            chunks.append(chain)
        s.context.pop('query_tile',None)
        return s.join('attention.query_tiles_complete',chunks)

    def engram(self,card,dep,q,layer):
        s=self.s;hashed=self.stage(card,'engram.hash',[dep],q*24*32,q*24*8,cores=AUX);responses=[]
        for dest in range(64):
            rows=split(q*24,64,dest)
            if not rows:continue
            port=hbm_router(dest,card%4)
            request=s.transfer(router(card,AUX[0]),port,rows*8,[hashed],'engram.lookup_request')
            read=s.memory(dest,rows*264,[request],'engram.table_rows')
            responses.append(s.transfer(port,router(card,AUX[0]),rows*264,[read],'engram.row_return'))
        x=self.gemm(card,'engram.key_value',f'{layer}.engram',q,responses)
        return self.stage(card,'engram.gate_norm_residual',[x],q*5120*24,q*5120*4,cores=MAIN)

    def expert(self,card,slot,count,deps,layer,shared=False,input_jobs=None,tile_outputs=None):
        s=self.s;cores=GROUPS[slot];completed=[];chain=s.join('expert.inputs_ready',deps)
        initial=chain
        pipelined=self.pipeline_policy!='serial'
        banks=self.expert_banks.setdefault((card,slot),[None,None]) if pipelined else None
        for first in range(0,count,32):
            m=min(32,count-first);s.context['expert_tile']=first//32
            # Two independent staging banks. Future tiles wait for that bank's
            # previous output commit, not the immediately preceding tile.
            if pipelined:
                bank=(first//32)%2;previous=banks[bank]
                tile_deps=[initial]+([previous] if previous is not None else [])
                if input_jobs is not None:tile_deps+=input_jobs[first//32]['deps']
                acquired=max(d.end for d in tile_deps)
                active=sum(d is not None and d.end>acquired for d in banks)
                assert active<=1
                ps=self.pipeline_stats;ps['tiles']+=1;ps['reuses']+=previous is not None
                ps['max_inflight_tiles']=max(ps['max_inflight_tiles'],active+1)
                ps['overlapping_tile_starts']+=active>0
                s.context.update(expert_buffer_bank=bank,expert_group=slot,
                                 expert_buffer_relative_offset=bank*self.pipeline_layout['bank_stride_bytes'])
            else:tile_deps=[chain]
            # Full queued activations remain in owner HBM; only M32 enters group.
            inp=self.fetch_to(card,m*5120*2,tile_deps,'shared.input' if shared else 'expert.input',cores,physical_slot=slot,input_row_offset=first,input_rows=m)
            inp=self.collective(card,inp,m*5120*2,'expert.input_broadcast',cores)
            def mat(which,k,n,deps):
                key=f'{layer}.shared.{which}' if shared else f'{layer}.slot{slot}.{which}'
                return self.gemm(card,'shared.'+which if shared else 'expert.'+which,key,m,deps,k=k,n=n,cores=cores,storage='fp8' if shared else 'fp4')
            gate=mat('gate',5120,2304,[inp]);up=mat('up',5120,2304,[inp])
            act=self.stage(card,'shared.swiglu' if shared else 'expert.swiglu',[gate,up],m*2304*18,m*2304*8,cores=cores)
            act=self.collective(card,act,m*2304*2,'expert.local_intermediate',cores)
            down=mat('down',2304,5120,[act])
            out=self.collective(card,down,m*5120*2,'expert.output_gather',cores,broadcast=False)
            drain=s.transfer(router(card,cores[0]),hbm_router(card,cores[0]//34),m*5120*2,[out],'expert.output_to_hbm')
            chain=s.memory(card,m*5120*2,[drain],'expert.output_spool_write',physical_slot=slot,output_row_offset=first);completed.append(chain)
            if tile_outputs is not None:tile_outputs.append(chain)
            if pipelined:
                assert previous is None or previous.end<=acquired
                banks[bank]=chain
                if len(ps['lease_samples'])<64:
                    ps['lease_samples'].append({'card':card,'group':slot,'layer':layer,
                        'iteration':self.iteration,'tile':first//32,'rows':m,'bank':bank,
                        'acquire_tick':acquired,'previous_release_tick':previous.end if previous else None,
                        'release_tick':chain.end,'release_event_id':chain.id})
        s.context.pop('expert_tile',None)
        for field in ('expert_buffer_bank','expert_group','expert_buffer_relative_offset'):s.context.pop(field,None)
        return s.join('shared.complete' if shared else 'expert.complete',completed or deps)

    def moe(self,inputs,q,draft):
        s=self.s;layer=s.context['layer_id'];top=3 if draft else 6;routes=[];shared=[];route=self.routing[self.route_cursor];totals=self.route_totals[self.route_cursor];self.route_cursor+=1
        # Attention has completed on the physical card before its MoE phase.
        for c,dep in enumerate(inputs):
            norm=self.mhc(c,dep,q,'mHC.ffn_pre')
            logits=self.gemm(c,'moe.router',f'{layer}.router',q,[norm])
            routes.append(self.stage(c,'moe.router_topk',[logits],q*(128 if draft else 384)*12,q*(128 if draft else 384)*4,cores=AUX))
            source=s.memory(c,q*5120*2,[norm],'shared.input_spool_write')
            shared.append(self.expert(c,7,q,[source],layer,True))
        inbox=defaultdict(list);buckets=defaultdict(list)
        # Static owner-major row layout, identical for serial and streaming.
        # It avoids introducing unmodeled compaction/gather traffic.
        row_offsets={};row_counts=defaultdict(int)
        for owner in sorted(route):
            for key,count in sorted(route[owner].items()):
                row_offsets[owner,*key]=row_counts[key];row_counts[key]+=count
        for owner,counts in route.items():
            for (dest,slot),count in sorted(counts.items()):
                size=count*(5120*2+8)
                assert size<=self.h['core_comm_bytes'],'one deterministic route bucket exceeds finite receive buffer'
                arrival=s.transfer(router(owner,AUX[0]),hbm_router(dest,slot//2),size,[routes[owner]],'moe.dispatch',physical_slot=slot,logical_expert=(dest+64*slot if slot<(2 if draft else 6) else (dest-32)%64))
                stored=s.memory(dest,count*5120*2,[arrival],'moe.dispatch_spool_write',physical_slot=slot,owner_card=owner,input_row_offset=row_offsets[owner,dest,slot],input_rows=count)
                inbox[dest,slot].append(stored);buckets[dest,slot].append((owner,count,stored))
        experts={};streamed={}
        for c in range(64):
            for slot in range(3 if draft else 7):
                if self.pipeline_policy=='expert_streaming':
                    from .pipeline import pack_arrivals
                    jobs,owners=pack_arrivals(buckets[c,slot]);outputs=[]
                    assert all(v['row_offset']==row_offsets[o,c,slot] for o,v in owners.items())
                    assert sum(j['rows'] for j in jobs)==int(totals[c,slot])
                    experts[c,slot]=self.expert(c,slot,int(totals[c,slot]),[inputs[c]],layer,input_jobs=jobs,tile_outputs=outputs)
                    streamed[c,slot]=(owners,outputs)
                    all_ready=max((d.end for d in inbox[c,slot]),default=0)
                    self.pipeline_stats['early_input_tiles']+=sum(max([inputs[c].end]+[d.end for d in j['deps']])<all_ready for j in jobs)
                    self.pipeline_stats['contribution_rows']+=sum(j['rows'] for j in jobs)
                else:
                    experts[c,slot]=self.expert(c,slot,int(totals[c,slot]),[inputs[c],*inbox[c,slot]],layer)
        result=[]
        for owner,counts in route.items():
            responses=[]
            for (dest,slot),count in sorted(counts.items()):
                if self.pipeline_policy=='expert_streaming':
                    owners,outputs=streamed[dest,slot];owner_rows=owners[owner]
                    ready=[outputs[i] for i in owner_rows['tiles']]
                    assert owner_rows['rows']==count
                    self.pipeline_stats['early_return_buckets']+=max(d.end for d in ready)<experts[dest,slot].end
                    read=s.memory(dest,count*5120*2,ready,'moe.return_spool_read',physical_slot=slot,
                                  output_row_offset=owner_rows['row_offset'],output_rows=count)
                else:read=s.memory(dest,count*5120*2,[experts[dest,slot]],'moe.return_spool_read')
                responses.append(s.transfer(hbm_router(dest,slot//2),router(owner,AUX[0]),count*5120*2,[read],'moe.combine_return',physical_slot=slot))
            combine=self.stage(owner,'moe.weighted_combine',[shared[owner],*responses],q*top*5120*2,q*(top+1)*5120*2,cores=MAIN)
            result.append(self.stage(owner,'mHC.ffn_post',[combine],q*5120*40,q*5120*8,cores=MAIN))
        return result

    def run(self):
        s=self.s;finished=[];ledgers=[];deps=[s.join('prefill.initial',[]) for _ in range(64)]
        for it in range(2):
            self.iteration=it;s.context={'iteration_id':it,'run_id':f'fixed-ep64-b{self.batch}'}
            for layer in [40,41,42,*range(40)]:
                s.advance_frontier(min(d.end for d in deps))
                s.context['layer_id']=layer;draft=layer>=40;q=self.b*(3 if draft else 4)
                if self.h.get('progress') and layer in (40,0,10,20,30):print(f'B={self.batch} iteration={it} layer={layer}',flush=True)
                if layer in (40,0):deps=[self.stage(c,'draft.embedding' if draft else 'target.embedding',[d],q*5120*2,q*5120*2,cores=AUX) for c,d in enumerate(deps)]
                if layer in (1,14):deps=[self.engram(c,d,q,layer) for c,d in enumerate(deps)]
                deps=[self.attention(c,d,layer,q,draft) for c,d in enumerate(deps)]
                deps=self.moe(deps,q,draft)
                if layer==42:
                    ds=[]
                    for c,d in enumerate(deps):
                        head=self.gemm(c,'dspark.lm_head','lm_head',q,[d])
                        markov=self.gemm(c,'dspark.markov','dspark.markov',q,[head])
                        ds.append(self.stage(c,'dspark.confidence_sample',[markov],q*(129280*12+5376*2),q*129280*4,cores=AUX))
                    deps=ds
            s.advance_frontier(min(d.end for d in deps))
            s.context['layer_id']=43;done=[];q=self.b*4
            for c,d in enumerate(deps):
                norm=self.stage(c,'target.output_norm',[d],q*5120*12,q*5120*4,cores=AUX)
                head=self.gemm(c,'target.lm_head','lm_head',q,[norm])
                sampled=self.stage(c,'target.verify_sample',[head],q*129280*14,q*129280*4,cores=AUX)
                feat=self.gemm(c,'dspark.features','dspark.feature',q,[sampled])
                main=self.gemm(c,'dspark.main_kv','dspark.main_kv',q,[feat])
                done.append(s.memory(c,q*3*528,[main],'dspark.main_kv_append'))
            end=s.join('iteration.complete',done);finished.append(end.end);deps=[end]*64
            assert max(s.free.values(),default=0)<=end.end, 'step finished with pending service'
            s.advance_frontier(end.end)
            ledgers.append({k:dict(v) for k,v in self.ledger.items()})
        return {'pipeline_policy':self.pipeline_policy,'pipeline_layout':self.pipeline_layout,'pipeline_stats':self.pipeline_stats,'scheduling_policy':s.scheduling_policy,'reservation_stats':s.reservations.summary() if s.reservations else {},'all_services_drained':max(s.free.values(),default=0)<=finished[-1],'model_ticks':finished[1]-finished[0],'iteration_end_ticks':finished,'batch_total':self.batch,'b_per_rank':self.b,'ep':64,'instances':1,'attention_dp_per_instance':64,'cp':1,'cross_card_tp':1,'pp':1,'enp':64,'tau':3.25,'optimized':True,'events':s.count,'memory':self.memory,'workload_ledger':dict(self.ledger),'measured_workload_ledger':{k:{f:v-ledgers[0].get(k,{}).get(f,0) for f,v in row.items()} for k,row in ledgers[1].items()},'estimate_mode':'fixed mapping analytical, synthetic balanced routing, BF16 Cube after explicit FP4 unpack','steady_state_policy':'one complete warm iteration then one measured iteration'}
