"""Full-shape fixed-nextn performance workload, not a numerical model.

Aggregated operations retain all 40 target layers and three DSpark layers.
Each physical core gets disjoint counted work, never a duplicate group duration.
"""
import math
from collections import defaultdict
import numpy as np

from .scheduler import Scheduler, split, Done
from .topology import resources, router


class Workload:
    def __init__(self, hardware, model, batch, ep, optimized, capture):
        assert batch % 64 == 0 and ep in (8,16,32,64)
        self.s=Scheduler(hardware,capture)
        resources(self.s)
        self.h=hardware; self.m=model; self.batch=batch; self.b=batch//64; self.ep=ep
        self.optimized=optimized
        self.g=np.random.default_rng(hardware['seed'])
        self.ledger=defaultdict(lambda: {'FLOPs':0,'logical_bytes':0,'calls':0})
        self.state={}
        self.iteration=0
        self.delivery_sequence=0
        # Freeze routing counts before placement, so buffer sizing uses the
        # exact peak of this scenario, not an average expert load.
        self.route_sets=[];self.route_cursor=0;self.max_expert_tokens=0
        for iteration in range(2):
            for layer in [40,41,42,*range(40)]:
                ne,top,q=(128,3,self.b*3) if layer>=40 else (384,6,self.b*4)
                rows=[]
                for card in range(64):
                    ids=(self.g.integers(0,ne,(q,1))+np.arange(top)*17)%ne
                    rows.append(np.bincount(ids.ravel(),minlength=ne))
                self.route_sets.append(rows)
                for base in range(0,64,self.ep):
                    all_counts=np.sum(rows[base:base+self.ep],axis=0)
                    for local in range(self.ep):self.max_expert_tokens=max(self.max_expert_tokens,int(all_counts[local::self.ep].sum()))
        self.memory=self.capacity()

    def capacity(self):
        # Audited checkpoint categories (snapshot/source-manifest and original
        # tensor-header audit). Draft routed weights split, dense remainder copied.
        draft_expert=3*128*18800640
        dense=9846748608+1340866560+114247680+7932874632-draft_expert
        expert=(288777830400+draft_expert)//self.ep
        engram=202758032400//self.ep
        # Replicated redundant experts store duplicate tensors, not extra top-k work.
        redundant=(40+3)*64*18800640//self.ep
        shared=126976; private=4096+8
        kv=356*(3*(shared//2)+shared + self.b*(3*(private//2)+private))
        swa=self.b*43*136*528
        # Broadcast is modeled as complete-message visibility. Budget two
        # complete input buffers per core, rather than promising unmodeled
        # consumer-side streaming. Resident weights shrink at large batches.
        broadcast=max(self.b*4*8192*2,self.max_expert_tokens*2304*2)
        staging=max(self.h['core_staging_bytes'],2*broadcast)
        reserve=sum(self.h[k] for k in ('core_code_bytes','core_stack_bytes','core_workspace_bytes','core_comm_bytes'))+staging
        index_prefix=(3*(shared//2)+shared)*68 if self.optimized else 0
        available=(self.h['sram_bytes_per_core']-reserve)*136-index_prefix
        assert available>=0,'complete broadcast double buffers exceed physical SRAM'
        resident_dense=min(dense,self.h['dense_resident_bytes_per_card'],available)
        cached_experts=min(expert,self.h['expert_cache_bytes_per_card'],available-resident_dense) if self.optimized else 0
        sram=resident_dense+cached_experts+index_prefix+reserve*136
        merge_workspace=self.b*4*136*512*8
        hbm=dense+expert+engram+redundant+kv+swa+self.b*4*5120*4*2+merge_workspace
        rows=[{'core':c,'weights':split(resident_dense+cached_experts,136,c),
               'index_prefix':split(index_prefix,136,c),'reserved':reserve,
               'total':split(resident_dense+cached_experts+index_prefix,136,c)+reserve} for c in range(136)]
        assert all(r['total']<=self.h['sram_bytes_per_core'] for r in rows)
        assert hbm<=self.h['hbm_bytes_per_card']
        return {'per_card_hbm_bytes':hbm,'per_card_sram_bytes':sram,'per_core':rows,
                'max_expert_tokens':self.max_expert_tokens,'max_broadcast_bytes_per_core':broadcast,'double_buffer_staging_bytes_per_core':staging,'dense_total':dense,'dense_resident':resident_dense,'expert_total':expert,
                'expert_resident':cached_experts,'engram_hbm':engram,'redundant_experts_hbm':redundant,
                'index_merge_workspace_hbm':merge_workspace,'kv_bytes':kv,'swa_bytes':swa,'index_prefix_sram':index_prefix,
                'prefix_policy':'one shared prefix per Attention DP rank; independent 4096-token suffix per request',
                'placement':'dense output-row shards, expert tiles and index prefix evenly striped over 136 cores; all other storage in owner HBM',
                'init_minimum_seconds':(resident_dense+cached_experts+index_prefix)/self.h['hbm_Bps_per_card'],
                'initialization_measured':False,'within_capacity':True}

    def fetch(self,card,nbytes,deps,name,**meta):
        """Four HBM interfaces, one shared card budget; deliver shards over NoC.

        16 KB streaming staging per destination fits the reserved 8 MB/core.
        Full-message transfer reservations represent streams, not resident tiles.
        """
        nbytes=math.ceil(nbytes)
        read=self.s.memory(card,nbytes,deps,name,**meta)
        if not nbytes:return read
        messages=[(card*160+(core//34)*40+37,router(card,core),split(nbytes,136,core)) for core in range(136)]
        return self.s.tree(messages,[read],name+'.noc_scatter')

    def weight(self,card,nbytes,deps,name):
        fraction=1-self.memory['dense_resident']/self.memory['dense_total']
        return self.fetch(card,nbytes*fraction,deps,name)

    def mhc(self,card,dep,q,name):
        projected=self.stage(card,name+'.coefficients',[dep],2*q*20480*24,20480*24*4+q*20480*2,unit='Cube',dtype='fp32')
        return self.stage(card,name+'.sinkhorn_norm_mix',[projected],q*(5120*4*24+20*16*12),q*5120*8)

    def stage(self,card,name,deps,flops,traffic,*,unit='Vec',dtype='bf16',shape=None):
        s=self.s; rows=[]
        self.ledger[name]['FLOPs']+=flops
        self.ledger[name]['logical_bytes']+=traffic
        self.ledger[name]['calls']+=1
        if not s.capture or s.context.get('iteration_id') != 1:
            ready=max((d.end for d in deps),default=0);ends=[]
            for core in range(136):
                f,n=split(flops,136,core),split(traffic,136,core)
                if f==n==0:continue
                key=f'System/Cards/Card {card}/Die {core//34}/Core {core}'
                port=key+'/SRAM';compute=key+'/'+unit;write=key+'/MEM'
                read_start=max(ready,s.free[port]);read_ticks=self.h['sram_first_ticks']+math.ceil(n*66e9/self.h['sram_Bps_per_core'])
                read_end=read_start+read_ticks
                if unit=='Cube':ct=640+math.ceil(f*66e9/(self.h['cube_flops_per_s_per_core'][dtype]*self.h['cube_efficiency']))
                else:ct=320+math.ceil(max(n,f*4)*66e9/(self.h['vec_bytes_per_cycle']*self.h['core_hz']*self.h['vec_efficiency']))
                cs=max(read_end,s.free[compute]);ce=cs+ct
                ws=max(ce,s.free[write]);wt=40+math.ceil(n/8*66e9/self.h['sram_Bps_per_core']);we=ws+wt
                for resource,start,end,rdy,nb,ff in ((port,read_start,read_end,ready,n,0),(compute,cs,ce,read_end,0,f),(write,ws,we,ce,math.ceil(n/8),0)):
                    s.free[resource]=end;st=s.stats[resource]
                    st['bytes']+=nb;st['flops']+=ff;st['busy_ticks']+=end-start;st['queue_ticks']+=start-rdy;st['events']+=1
                ends.append(we);s.count+=3
            s.count+=1
            return Done(s.count-1,max(ends,default=ready))
        # Output/work indices are quotient/remainder disjoint partitions.
        for core in range(136):
            f,n=split(flops,136,core),split(traffic,136,core)
            if f==n==0: continue
            key=f'System/Cards/Card {card}/Die {core//34}/Core {core}'
            read=s.memory(card,n,deps,name+'.read',hbm=False,core=core,tensor_id=name)
            if unit=='Cube':
                rate=self.h['cube_flops_per_s_per_core'][dtype]*self.h['cube_efficiency']
                ticks=40*16+math.ceil(f*66e9/rate)
            else:
                rate=self.h['vec_bytes_per_cycle']*self.h['core_hz']*self.h['vec_efficiency']
                ticks=40*8+math.ceil(max(n,f*4)*66e9/rate)
            task=s.event(name,key+'/'+unit,[read],ticks=ticks,flops=f,
                         tensor_tile_range={'partition':core,'partitions':136,'shape':shape},dtype=dtype,
                         estimate_source='whitepaper aggregate core throughput times assumed efficiency; uncalibrated for this batch')
            # Explicit local transfer domain: one modeled MEM port per core.
            done=s.event(name+'.writeback',key+'/MEM',[task],ticks=40+math.ceil(n/8*66e9/self.h['sram_Bps_per_core']),
                         nbytes=math.ceil(n/8),estimate_source='modeled local MEM service',tensor_id=name)
            rows.append(done)
        return s.join(name+'.all_shards',rows)

    def tp(self,card,dep,nbytes,name):
        s=self.s
        gathered=s.tree([(router(card,c),router(card,0),split(nbytes,136,c)) for c in range(136)],
                        [dep],name+'.gather',collective=True)
        return s.tree([(router(card,0),router(card,c),nbytes) for c in range(136)],
                      [gathered],name+'.broadcast',broadcast=True,collective=True)

    def attention(self,card,dep,layer,q,draft):
        s=self.s; h=5120
        pre=self.mhc(card,dep,q,'mHC.attn_pre')
        matrices=[(h,1280),(1280,64*512),(h,512)]
        weight=sum(k*n for k,n in matrices)*1.03125
        resident=self.memory['dense_resident']/self.memory['dense_total']
        fetch=self.weight(card,weight,[pre],'attention.weight_refill')
        qa=self.stage(card,'attention.q_a_kv_projection',[pre,fetch],2*q*h*(1280+512),math.ceil((h*1280+h*512)*1.03125)+q*(h+1280+512)*2,unit='Cube',dtype='fp8',shape=[q,h,1280+512])
        qa=self.tp(card,qa,q*1280*2,'attention.q_tp')
        proj=self.stage(card,'attention.q_b_projection',[qa],2*q*1280*64*512,math.ceil(1280*64*512*1.03125)+q*64*512*2,unit='Cube',dtype='fp8',shape=[q,1280,64*512])
        kv=self.stage(card,'attention.norm_rope_quant',[proj],q*(64*512+512)*14,q*(64*512+512)*4)
        ratio=self.m['compress_ratios'][layer] if not draft else 0
        if layer in self.m['kv_source_layers'] and not draft:
            compw=self.weight(card,h*512*(8 if ratio==2 else 2),[kv],'kv.compression_weights')
            projected=self.stage(card,'kv.compression',[compw],(4 if ratio==2 else 2)*q*h*512,q*512*8,unit='Cube',dtype=('fp32' if ratio==2 else 'bf16'))
            count=self.b*((4+self.iteration*4)//ratio-(self.iteration*4)//ratio)
            append=s.memory(card,count*356,[projected],'kv.packed_append',source_layer=layer,version=self.iteration+1,valid_history=131072+self.iteration*4)
            self.state[card,layer]=append
            kv=s.join('kv.append_visible',[kv,append])
        if not draft and layer in self.m['index_source_layers']:
            src=max(x for x in self.m['kv_source_layers'] if x<=layer)
            length=131072//(2 if src<20 else 1)
            if layer>20:length=min(length,2048*8)
            iw=self.weight(card,(1280*32*128+5120*32+512*128)*2,[kv],'index.weights')
            index_q=self.stage(card,'index.query_key_weight_projection',[iw],2*q*(1280*32*128+5120*32+512*128),q*(1280+32*128)*2,unit='Cube',dtype='bf16')
            # No numerical key equality is assumed. Only immutable prefix backing
            # is shared; score FLOPs still include every distinct query.
            # Immutable prefix reuse changes HBM traffic, not score work.
            prefix=min(length,126976//(2 if src<20 else 1))
            if layer>20: prefix=0  # query-specific candidate list: no unproved dedup
            index_bytes=q*length*68
            external=q*(length-prefix)*68 if self.optimized else index_bytes
            chunks=max(1,math.ceil(external/(136*self.h['core_staging_bytes'])))
            chunks_done=[]
            chain=[index_q,self.state.get((card,src),kv)]
            for tile in range(chunks):
                tile_bytes=split(external,chunks,tile)
                index_read=self.fetch(card,tile_bytes,chain,'index.full_scan_or_candidate_gather')
                score=self.stage(card,'index.score',[index_read],split(2*q*32*128*length,chunks,tile),split(index_bytes,chunks,tile),unit='Cube',dtype='fp4',shape=[q,32,128,length,chunks,tile])
                chunks_done.append(score);chain=[score]
            score=s.join('index.all_query_tiles',chunks_done)
            local_top=self.stage(card,'index.local_topk',[score],q*length*12,q*length*4)
            candidates=q*min(512,math.ceil(length/136))*136*8
            gather=s.tree([(router(card,c),card*160+37,split(candidates,136,c)) for c in range(136)],[local_top],'index.candidate_merge_gather',collective=True)
            stored=s.memory(card,candidates,[gather],'index.merge_workspace_write')
            scatter=self.fetch(card,candidates,[stored],'index.merge_query_shards')
            selected=self.stage(card,'index.topk_candidate_merge',[scatter],q*136*512*12,candidates)
            selected=self.tp(card,selected,q*512*4,'index.selected_positions')
            self.state[card,'index']=selected
            kv=s.join('index.selection_ready',[kv,selected])
        selected=0 if draft or ratio==0 else 512
        if selected:
            selected_ready=self.fetch(card,q*selected*288,[kv,self.state[card,'index']],'attention.selected_kv_gather')
        else:selected_ready=kv
        positions=128+selected+(3 if draft else 4)
        swa=s.memory(card,q*528,[kv],'attention.swa_append',ring_size=128,version=self.iteration+1)
        att=self.stage(card,'attention.sparse_qk',[selected_ready,swa],q*64*512*positions*2,q*positions*528,unit='Cube',dtype='bf16',shape=[q,64,positions,512])
        soft=self.stage(card,'attention.softmax',[att],q*64*positions*12,q*64*positions*4)
        soft=self.stage(card,'attention.sparse_av',[soft],q*64*512*positions*2,q*positions*528,unit='Cube',dtype='bf16')
        outmat=[(4096,1024,8),(8192,5120,1)]
        weight=sum(k*n*g*(2 if g==8 else 1.03125) for k,n,g in outmat)
        outw=self.weight(card,weight,[soft],'attention.output_weight_refill')
        out=self.stage(card,'attention.wo_a',[soft,outw],2*q*4096*1024*8,4096*1024*8*2+q*8192*2,unit='Cube',dtype='bf16')
        out=self.tp(card,out,q*8192*2,'attention.wo_a_tp')
        out=self.stage(card,'attention.wo_b',[out],2*q*8192*5120,8192*5120*33//32+q*5120*2,unit='Cube',dtype='fp8')
        out=self.tp(card,out,q*h*2,'attention.output_tp')
        return self.stage(card,'mHC.attn_post',[out],q*5120*4*10,q*5120*8)

    def engram(self,card,dep,q,layer):
        s=self.s; start=card//self.ep*self.ep
        hashed=self.stage(card,'engram.hash',[dep],q*24*32,q*24*8)
        results=[]
        for dest in range(start,start+self.ep):
            rows=split(q*24,self.ep,dest-start)
            if not rows:continue
            request=s.transfer(router(card,0),router(dest,0),rows*8,[hashed],'engram.lookup_request',tensor_id=f'engram.{layer}')
            read=s.memory(dest,rows*264,[request],'engram.row_read')
            results.append(s.transfer(router(dest,0),router(card,0),rows*264,[read],'engram.row_return',tensor_id=f'engram.{layer}'))
        ew=self.weight(card,6144*5120*5*33/32,results,'engram.projection_weights')
        project=self.stage(card,'engram.key_value_projection',[ew],q*2*6144*5120*5,q*(6144+5120)*4,unit='Cube',dtype='fp8')
        return self.stage(card,'engram.gate_norm_residual',[project],q*5120*24,q*5120*4)

    def moe(self,inputs,q,draft):
        s=self.s; ne,top=(128,3) if draft else (384,6)
        routes=[]; shared=[]; maps={}; expert_rows=defaultdict(lambda:np.zeros(ne,dtype=np.int64))
        for c,dep in enumerate(inputs):
            norm=self.mhc(c,dep,q,'mHC.ffn_pre')
            rw=self.weight(c,5120*ne*4,[norm],'moe.router_weights')
            norm=self.stage(c,'moe.router_projection',[rw],2*q*5120*ne,q*5120*2+5120*ne*4,unit='Cube',dtype='bf16')
            route=self.stage(c,'moe.router_topk',[norm],q*ne*12,q*ne*4)
            routes.append(route)
            # A declared deterministic synthetic balanced routing scenario; each
            # query has distinct top-k IDs. Counts, dispatch and return use it once.
            counts=self.route_sets[self.route_cursor][c]
            maps[c]=counts
            base=c//self.ep*self.ep
            expert_rows[base]+=counts
            sw=self.weight(c,3*5120*2304*33/32,[norm],'moe.shared_weights')
            sh=self.stage(c,'moe.shared_gate_up',[sw],4*q*5120*2304,2*5120*2304*33//32+q*2304*8,unit='Cube',dtype='fp8')
            sh=self.stage(c,'moe.shared_swiglu',[sh],q*2304*18,q*2304*8)
            sh=self.tp(c,sh,q*2304*2,'moe.shared_tp')
            shared.append(self.stage(c,'moe.shared_down',[sh],2*q*5120*2304,5120*2304*33//32+q*5120*2,unit='Cube',dtype='fp8'))
        self.route_cursor+=1
        inbox=defaultdict(list); moved={}
        for c,counts in maps.items():
            base=c//self.ep*self.ep
            for local in range(self.ep):
                tokens=int(counts[local::self.ep].sum())
                if not tokens: continue
                dest=base+local; moved[c,dest]=tokens
                inbox[dest].append(s.transfer(router(c,0),router(dest,0),tokens*(5120*2+8),[routes[c]],'moe.dispatch',tensor_id='routed_activations'))
        expert=[]
        for c in range(64):
            counts=expert_rows[c//self.ep*self.ep][c%self.ep::self.ep]
            active=int(np.count_nonzero(counts)); tokens=int(counts.sum())
            weights=active*18800640
            resident=self.memory['expert_resident']/self.memory['expert_total'] if self.optimized else 0
            # Weights fetched once per activated expert per iteration; all assigned
            # request tokens reuse those tiles. No full expert Local Tile exists.
            read=self.fetch(c,math.ceil(weights*(1-resident)),inbox[c],'moe.expert_prefetch')
            # Gate/up outputs must pass SwiGLU and TP gather before down GEMM.
            compute=self.stage(c,'moe.expert_gate_up',[read],4*tokens*5120*2304,weights*2//3+tokens*2304*8,unit='Cube',dtype='fp4',shape=[tokens,5120,2304,active])
            gate=self.stage(c,'moe.expert_swiglu_quant',[compute],tokens*2304*20,tokens*2304*8)
            gate=self.tp(c,gate,tokens*2304*2,'moe.expert_tp')
            expert.append(self.stage(c,'moe.expert_down',[gate],2*tokens*5120*2304,weights//3+tokens*5120*2,unit='Cube',dtype='fp4'))
        returned=defaultdict(list)
        for (owner,dest),tokens in moved.items():
            returned[owner].append(s.transfer(router(dest,0),router(owner,0),tokens*5120*2,[expert[dest]],'moe.combine_return',tensor_id='expert_results'))
        result=[]
        for c in range(64):
            combine=self.stage(c,'moe.weighted_combine',[shared[c],*returned[c]],q*top*5120*2,q*(top+1)*5120*2)
            result.append(self.stage(c,'mHC.ffn_post',[combine],q*5120*4*10,q*5120*8))
        return result

    def run(self):
        s=self.s; finished=[]; deps=[s.join('prefill.initial_state',[]) for _ in range(64)]
        for iteration in range(2):
            self.iteration=iteration;s.context={'iteration_id':iteration,'run_id':f'ep{self.ep}-b{self.batch}-opt{int(self.optimized)}'}
            # Previous iteration supplies target features and main KV to DSpark.
            q=self.b*3
            for layer in range(40,43):
                s.context['layer_id']=layer
                if self.h.get('progress'):print(f'iteration {iteration} draft layer {layer}',flush=True)
                if layer==40:
                    deps=[self.stage(c,'dspark.embedding_noise',[d],q*5120*2,q*5120*2) for c,d in enumerate(deps)]
                deps=[self.attention(c,d,layer,q,True) for c,d in enumerate(deps)]
                deps=self.moe(deps,q,True)
            draft=[]
            for c,d in enumerate(deps):
                lw=self.weight(c,5120*129280*2,[d],'dspark.lm_weights')
                logits=self.stage(c,'dspark.lm_head',[lw],2*q*5120*129280,5120*129280*2+q*129280*4,unit='Cube',dtype='bf16')
                markov=self.stage(c,'dspark.markov_head',[logits],2*q*256*129280,q*129280*4+256*129280*2,unit='Cube',dtype='bf16')
                draft.append(self.stage(c,'dspark.confidence_sample',[markov],q*(129280*12+5376*2),q*129280*4))
            deps=draft;q=self.b*4
            deps=[self.stage(c,'target.embedding',[d],q*5120*2,q*5120*2) for c,d in enumerate(deps)]
            for layer in range(40):
                s.context['layer_id']=layer
                if self.h.get('progress') and layer%10==0:print(f'iteration {iteration} target layer {layer}',flush=True)
                if layer in (1,14):deps=[self.engram(c,d,q,layer) for c,d in enumerate(deps)]
                deps=[self.attention(c,d,layer,q,False) for c,d in enumerate(deps)]
                deps=self.moe(deps,q,False)
            s.context['layer_id']=43
            final=[]
            for c,d in enumerate(deps):
                norm=self.stage(c,'target.output_norm',[d],q*5120*12,q*5120*4)
                lw=self.weight(c,5120*129280*2,[norm],'target.lm_weights')
                head=self.stage(c,'target.lm_head',[lw],2*q*5120*129280,5120*129280*2+q*129280*4,unit='Cube',dtype='bf16')
                sample=self.stage(c,'target.verify_sample',[head],q*129280*14,q*129280*4)
                # Update the three draft-layer main-key caches for the next step.
                main=self.stage(c,'dspark.main_kv_update',[sample],2*q*(15360*5120+5120*512*3),q*15360*2,unit='Cube',dtype='fp8')
                final.append(s.memory(c,q*3*528,[main],'dspark.main_kv_append'))
            end=s.join('iteration.complete',final);finished.append(end.end);deps=[end]*64
        return {'model_ticks':finished[-1]-finished[-2],'iteration_end_ticks':finished,
                'steady_state_policy':'one warm iteration, one measured; no cross-iteration overlap; fixed 128K score workload',
                'batch_total':self.batch,'ep':self.ep,'instances':64//self.ep,'attention_dp_per_instance':self.ep,'cp':1,
                'b_per_rank':self.b,'optimized':self.optimized,'tau':3.25,'events':s.count,
                'memory':self.memory,'workload_ledger':dict(self.ledger),
                'estimate_mode':'synthetic routing, full shapes, analytical aggregate costs; not SSM-calibrated at these batch shapes'}
