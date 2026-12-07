"""Opt-in finite dataflow optimization; hardware and service coefficients unchanged."""
import math
from collections import Counter
from .workload import Workload as BaseWorkload
from .weight_cache import WeightCacheMixin
from .gemm_pipeline import GemmPipelineMixin, optimized_bank_layout
from .attention_dataflow import (row_partitions, projection_exchange, attention_bank_layout,
                                 full_scan_index_layout, swa_verification_layout)
from .mapping import GROUPS, MAIN, AUX
from .attention_reductions import INDEX_TOP_K, hierarchical_index_merge, sharded_output_projection, wo_b_spool_layout
from .index_score import tiled_index_scores
from comparison.topology import router
from comparison.scheduler import split


class OptimizedWorkload(WeightCacheMixin, GemmPipelineMixin, BaseWorkload):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.pipeline_policy != 'expert_streaming':
            raise ValueError('optimized dataflow requires expert_streaming')
        self.init_weight_cache()
        self.pipeline_layout=optimized_bank_layout(self.h['core_staging_bytes'])
        self.attention_layout=attention_bank_layout(self.pipeline_layout['bank_stride_bytes'])
        self.attention_layout['workspace_policy']='index layers one wave uses 4MB; other layers two 2MB mHC workspaces (1.31MB residual each)'
        self.full_scan_layouts={}
        if self.h.get('index_full_scan_two_banks',False):
            if not self.h.get('index_prefix_merge',False):
                raise ValueError('two index waves require shared-prefix placement')
            self.attention_layout['workspace_policy']='two indexed waves at full-scan sources, layer-local shared prefix'
        self.hierarchical_index = self.h.get('index_hierarchical_topk', False)
        self.index_score_bytes = Counter()
        if self.h.get('index_score_keys') and (not self.hierarchical_index or 'ssm_vector' not in self.h):
            raise ValueError('tiled index score requires banked hierarchical index and calibrated Vec casts')
        self.swa_reuse = bool(self.h.get('swa_verify_reuse'))
        self.swa_reuse_stats = Counter()
        if self.swa_reuse and (self.h.get('hbm_connection_model') != 'direct_per_core_sram' or 'ssm_vector' not in self.h):
            raise ValueError('SWA verification reuse requires direct HBM and Vector calibration')
        self.wo_b_layout = None
        if self.hierarchical_index and not self.h.get('index_full_scan_two_banks', False):
            raise ValueError('hierarchical index requires the banked full-scan dataflow')
        if self.h.get('index_implicit_positions') and not self.hierarchical_index:
            raise ValueError('implicit index positions require hierarchical top-k')
        if self.hierarchical_index or self.h.get('attention_wo_b_split_k', False):
            if self.h.get('hbm_connection_model') != 'direct_per_core_sram':
                raise ValueError('attention reductions require direct HBM to core SRAM')
        if self.h.get('attention_owner_projection', False) and not self.h.get('attention_wo_b_split_k', False):
            raise ValueError('owner projection requires split-K output projection')
        if self.h.get('attention_wo_b_split_k', False):
            self.wo_b_layout = wo_b_spool_layout()
            self.memory['attention_wo_b_spool_bytes'] = self.wo_b_layout['allocated_bytes']
            self.memory['hb_workspace_spool'] += self.wo_b_layout['allocated_bytes']
            self.memory['per_card_hbm_bytes'] += self.wo_b_layout['allocated_bytes']
            if self.memory['per_card_hbm_bytes'] > self.h['hbm_bytes_per_card']:
                raise ValueError('split-K output projection exceeds card HBM capacity')
        self.phase_events=[]

    def record_phase(self,card,name,deps,done):
        self.phase_events.append(dict(card=card,name=name,layer=self.s.context.get('layer_id'),iteration=self.iteration,
                                      ready_tick=max((d.end for d in deps),default=0),complete_tick=done.end))

    def moe(self,inputs,q,draft):
        done=super().moe(inputs,q,draft)
        for c,d in enumerate(done):self.record_phase(c,'MoE ready-to-complete',[inputs[c]],d)
        return done

    def gemm(self,card,name,key,m,deps,**kwargs):
        deps=tuple(deps)
        done=super().gemm(card,name,key,m,deps,**kwargs)
        if 'lm_head' in name:self.record_phase(card,name+' ready-to-complete',deps,done)
        return done

    def run(self, **layer_hooks):
        result = super().run(**layer_hooks)
        result['dataflow_policy']='local_pipeline'
        result['attention_layout']=self.attention_layout
        if self.full_scan_layouts:
            result['index_full_scan_layouts']=self.full_scan_layouts
        if self.index_score_bytes:
            result['index_score_bytes']=dict(self.index_score_bytes)
        result['weight_cache_stats']=self.weight_cache_stats
        result['gemm_pipeline_stats']=getattr(self,'gemm_pipeline_stats',{})
        result['network_schedule']='original_shared_tree_calendar'
        result['optimization_scope']='row-owned independent M8 attention, two attention banks, finite weight cache, N64 FP4 pipeline'
        result['phase_events']=self.phase_events
        if self.wo_b_layout:
            result['attention_wo_b_layout'] = self.wo_b_layout
        return result

    def release_attention_bank(self,card,layer,draft,first,rows,visible):
        return visible

    def attention(self,card,dep,layer,q,draft):
        # Fixed M32 stream keeps complete broadcasts and quantized working sets
        # below explicitly reserved per-core buffers, at every batch point.
        s=self.s;chunks=[]
        reuse_index=self.h.get('index_prefix_merge',False)
        two_index_banks=(self.h.get('index_full_scan_two_banks',False)
                         and not draft and layer in (2,8,14,20))
        if two_index_banks and q>32 and q%4:
            raise ValueError('index waves must keep the four verification positions of each request together')
        prefix_ready=None
        # Attention and MoE reuse the SAME two staging banks on each core.
        prior=[d for (c,g),bank in self.expert_banks.items() if c==card for d in bank if d is not None]
        initial=s.join('attention.phase_acquire',[dep,*prior])
        banks=[initial,initial]
        for first in range(0,q,32):
            rows=min(32,q-first);s.context['query_tile']=first//32
            serial_index=(not draft and layer in (2,8,14,20,24,28,32,36) and not two_index_banks)
            bank=0 if serial_index else (first//32)%2
            s.context['attention_buffer_bank']=bank
            pre=self.mhc(card,banks[bank],rows,'mHC.attn_pre')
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
                self.state[card,layer]=self.hbm_store(card,(rows//ratio)*356,[comp],'kv.packed_append',self.packed_kv_sources(rows//ratio),source_layer=layer,version=self.iteration+1,query_tile=first//32)
                kv=s.join('kv.append_visible',[kv,self.state[card,layer]])
            if not draft and layer in (2,8,14,20,24,28,32,36):
                src=max(x for x in (2,8,14,20) if x<=layer);length=131072//(2 if src<20 else 1)
                if layer>20:length=16384
                iq=self.gemm(card,'index.query_projection',f'{layer}.index_q',rows,[qa,kv])
                iw=self.gemm(card,'index.weight_projection',f'{layer}.index_weight',rows,[pre])
                tiled_score = bool(self.h.get('index_score_keys')) and two_index_banks and ratio==2
                query = iq
                prefix=min(length,126976//(2 if src<20 else 1)) if layer<=20 else 0
                ext=self.fetch_to(card,rows*(length-prefix)*68,[iq,iw],'index.private_or_candidate_read',MAIN)
                if two_index_banks and layer not in self.full_scan_layouts:
                    self.full_scan_layouts[layer]=full_scan_index_layout(
                        self.attention_layout,self.h['core_workspace_bytes'],length,prefix,tiled_score=tiled_score)
                if two_index_banks and prefix_ready is not None:
                    cache=prefix_ready
                else:
                    cache=s.tree([(router(card,AUX[i//16]),router(card,c),split(prefix*68,128,i)) for i,c in enumerate(MAIN)],[iq], 'index.prefix_cache_delivery')
                if reuse_index:
                    private=rows*(length-prefix)
                    unique=private+(prefix if prefix_ready is None else 0)
                    key_deps=[ext,cache]
                    if prefix_ready is not None and cache is not prefix_ready:
                        key_deps.append(prefix_ready)
                    iq=self.stage(card,'index.query_key_dequant',key_deps,
                                  unique*128*2,unique*68,cores=MAIN,output_bytes=unique*256)
                    if prefix and prefix_ready is None:
                        prefix_ready=iq
                else:
                    iq=self.stage(card,'index.query_key_dequant',[ext,cache],rows*length*128*2,rows*length*68,cores=MAIN)
                if tiled_score:
                    score = tiled_index_scores(self,card,layer,rows,length,prefix,query,iw,iq)
                else:
                    score_bytes=rows*length*(256 if reuse_index else 68)
                    score=self.stage(card,'index.score',[iq],2*rows*32*128*length,score_bytes,unit='Cube',dtype='bf16',cores=MAIN,shape=[rows,32,128,length],
                                     output_bytes=rows*length*4 if two_index_banks else None)
                implicit_positions = (self.h.get('index_implicit_positions', False) and two_index_banks
                                      and length == len(MAIN)*INDEX_TOP_K)
                if implicit_positions:
                    size = rows*length*4
                    local = score
                else:
                    size=rows*128*min(512,math.ceil(length/128))*8
                    local=self.stage(card,'index.local_topk',[score],rows*length*12,rows*length*4,cores=MAIN,
                                     output_bytes=size if two_index_banks else None)
                merge_cores=AUX
                if reuse_index:
                    # Conservatively retain row-major candidates, widened keys
                    # and the full mHC residual in the existing index workspace.
                    merge_cores=tuple(GROUPS[i%8][i//8] for i in range(rows))
                    scratch=math.ceil((prefix+private)*256/len(MAIN))+size//rows+rows*5120*8
                    if not two_index_banks and scratch>self.h['core_workspace_bytes']:
                        raise ValueError('index keys and merge buffers exceed local workspace')
                if self.hierarchical_index and two_index_banks:
                    chosen=hierarchical_index_merge(self,card,rows,local,size,merge_cores,
                                                    implicit_positions=implicit_positions)
                else:
                    merge=(self.candidate_spool(card,size,[local],merge_cores) if reuse_index
                           else self.candidate_spool(card,size,[local]))
                    chosen=self.stage(card,'index.candidate_merge_topk',[merge],rows*128*512*12,size,cores=merge_cores)
                self.state[card,'index',first]=chosen
            selected=512 if ratio else 0
            selectdep=self.state.get((card,'index',first),kv)
            # All eight head groups consume the SAME card-level HBM budget.
            # The selected connection policy supplies each row-owner SRAM.
            amount=rows*(selected*288+128*528)
            read_deps=[kv,selectdep]
            parts=row_partitions(rows)
            reuse_swa = self.swa_reuse and not draft and q%4==0
            if reuse_swa:
                reuse_layout = {p['lane']:swa_verification_layout(p,first) for p in parts}
                old_rows = {lane:sum(r[2] for r in origins) for lane,origins in reuse_layout.items()}
                fresh_rows = {lane:4*len(origins) for lane,origins in reuse_layout.items()}
                deliveries = [s.direct_read(card,[(cores[p['lane']],p['rows']*selected*288+old_rows[p['lane']]*528)
                                                   for p in parts],read_deps,'attention.kv_working_set_read',
                                                   target_die=cores[0]//34,group_id=g,placement='request_local_swa_snapshot')
                              for g,cores in enumerate(GROUPS)]
                self.swa_reuse_stats['history_rows'] += len(GROUPS)*sum(old_rows.values())
                self.swa_reuse_stats['current_rows'] += len(GROUPS)*sum(fresh_rows.values())
                self.swa_reuse_stats['unshared_history_rows'] += len(GROUPS)*rows*128
                self.swa_reuse_stats['unshared_current_rows'] += len(GROUPS)*rows*4
            else:
                deliveries = None
            # The old ring must be consumed before appending the verification
            # positions. Current projected KV also flows directly to the lanes.
            swa=self.hbm_store(card,rows*528,[kv,*(deliveries or [])],'attention.swa_append',
                               self.swa_sources(rows),ring_size=128,query_tile=first//32)
            group_outputs=[]
            for g,cores in enumerate(GROUPS):
                query=self.gemm(card,'attention.q_b',f'{layer}.q_b.{g}',rows,[qa])
                query=self.stage(card,'attention.q_norm_rope',[query],rows*4096*14,rows*4096*4,cores=cores)
                query=s.tree([(router(card,cores[a]),router(card,cores[b]),n) for a,b,n in projection_exchange(rows)],
                             [query],'attention.query_column_to_row',collective=True)
                delivery=deliveries[g] if reuse_swa else self.attention_working_set(card,amount,read_deps,cores,g,parts=parts)
                local_rows={p['lane']:p['rows'] for p in parts}
                pos=128+selected+(3 if draft else 4)
                current_rows = fresh_rows if reuse_swa else {i:n*(3 if draft else 4) for i,n in local_rows.items()}
                swa_rows = {i:old_rows[i]+current_rows[i] for i in local_rows} if reuse_swa else {
                    i:128*n+current_rows[i] for i,n in local_rows.items()}
                dqparts=[((local_rows.get(i,0)*selected+swa_rows.get(i,0))*512*4,
                          local_rows.get(i,0)*selected*288+swa_rows.get(i,0)*528) for i in range(16)]
                current=s.tree([(router(card,GROUPS[0][a]),router(card,cores[p['lane']]),current_rows[p['lane']]*66)
                                for p in parts for a in range(8)],[kv],'attention.current_kv_rows')
                dq=self.stage(card,'attention.kv_unpack_scale',[delivery,current],0,0,cores=cores,per_core=dqparts,
                              outputs=[(local_rows.get(i,0)*selected+swa_rows.get(i,0))*512*2 for i in range(16)],
                              kv_formats=[(local_rows.get(i,0)*selected*512,
                                           swa_rows.get(i,0)*512) for i in range(16)]
                              if 'ssm_vector' in self.h else None,converted_dtype='bf16')
                outputs=[]
                # Each query has distinct KV: issue independent M8 (heads)
                # kernels, not a flattened M16/M32 matmul sharing one K matrix.
                for local_query in range(max(local_rows.values())):
                    active=[local_rows.get(i,0)>local_query for i in range(16)]
                    s.context['attention_local_query']=local_query
                    qkparts=[(2*8*512*(math.ceil(pos/64)*64),pos*512*2+8*512*2+8*pos*4) if yes else (0,0) for yes in active]
                    qk=self.stage(card,'attention.qk',[query,dq,swa],0,0,unit='Cube',dtype='bf16',cores=cores,per_core=qkparts,
                                  outputs=[8*pos*4 if yes else 0 for yes in active],shape=[8,pos,512])
                    soft=self.stage(card,'attention.softmax',[qk],0,0,cores=cores,
                                    per_core=[(8*pos*12,8*pos*4) if yes else (0,0) for yes in active],outputs=[8*pos*2 if yes else 0 for yes in active])
                    av=self.stage(card,'attention.av',[soft],0,0,unit='Cube',dtype='bf16',cores=cores,
                                  per_core=[(2*8*512*(math.ceil(pos/128)*128),pos*512*2+8*pos*2+8*512*4) if yes else (0,0) for yes in active],
                                  outputs=[8*512*4 if yes else 0 for yes in active],shape=[8,512,pos])
                    av=self.stage(card,'attention.av_k_reduce',[av],0,0,cores=cores,
                                  per_core=[(8*512*(math.ceil(pos/128)-1),8*512*8) if yes else (0,0) for yes in active],
                                  outputs=[8*512*2 if yes else 0 for yes in active])
                    outputs.append(av)
                s.context.pop('attention_local_query',None)
                av=s.join('attention.row_outputs',outputs)
                gathered=s.tree([(router(card,cores[p['lane']]),router(card,cores[0]),p['rows']*4096*2) for p in parts],
                                [av],'attention.row_output_gather',collective=True)
                av=s.tree([(router(card,cores[0]),router(card,c),rows*4096*2) for c in cores],
                          [gathered],'attention.row_output_broadcast',broadcast=True,collective=True)
                group_outputs.append(self.gemm(card,'attention.wo_a',f'{layer}.wo_a.{g}',rows,[av]))
            if self.wo_b_layout:
                out=sharded_output_projection(self,card,layer,rows,group_outputs)
            else:
                out=s.join('attention.eight_output_groups',group_outputs)
                out=self.collective(card,out,rows*8192*2,'attention.output_groups_allgather',MAIN)
                out=self.gemm(card,'attention.wo_b',f'{layer}.wo_b',rows,[out])
                out=self.collective(card,out,rows*5120*2,'attention.hidden_allgather',MAIN)
            chain=self.stage(card,'mHC.attn_post',[out],rows*5120*40,rows*5120*8,cores=MAIN)
            banks[bank]=self.release_attention_bank(card,layer,draft,first,rows,chain)
            chunks.append(chain)
        s.context.pop('query_tile',None)
        s.context.pop('attention_buffer_bank',None)
        done=s.join('attention.query_tiles_complete',chunks)
        self.record_phase(card,'Attention ready-to-complete',[dep],done)
        return done

