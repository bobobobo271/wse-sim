"""HBM-to-every-SRAM topology with finite SRAM communication staging.

HBM accesses use the existing shared card port and actual core SRAM ports.
SRAM-to-SRAM messages retain mesh, cross-die and SU routing. One finite
communication buffer per endpoint is conservatively leased until its consumer
has drained it; large buckets are split at whole-row boundaries.
"""
from heapq import heappop, heappush

from .direct_hbm import install_direct_hbm
from .mapping import GROUPS, MAIN, AUX, align, columns
from .network import CARDS_PER_SERVER
from .panel_gemm import compact_panel_fields
from comparison.topology import router
from comparison.scheduler import split

BF16_HIDDEN_ROW = 5120*2
MXFP8_HIDDEN_ROW = 5120+5120//32


class HBMDirectMixin:
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.h.get('no_hbm'):
            from .nohbm import SramBacking
            self.direct_hbm = SramBacking(self.s)
            self.s.direct_read = self.direct_hbm.read
            self.s.direct_write = self.direct_hbm.write
        else:
            self.direct_hbm=install_direct_hbm(self.s)
        self.fp8_spools = None
        if self.h.get('fp8_dispatch', False):
            if 'ssm_vector' not in self.h or self.pipeline_policy != 'expert_streaming':
                raise ValueError('MXFP8 dispatch requires the calibrated streaming expert path')
            # Reserve the same maximum 1024-token layout at all batch points.
            packed_bytes = align(1024*MXFP8_HIDDEN_ROW)
            self.memory['fp8_dispatch_spool_bytes'] = packed_bytes
            self.memory['hb_workspace_spool'] += packed_bytes
            self.memory['per_card_hbm_bytes'] += packed_bytes
            if not self.h.get('no_hbm') and self.memory['per_card_hbm_bytes'] > self.h['hbm_bytes_per_card']:
                raise ValueError('FP8 dispatch spool exceeds card HBM capacity')
        from .comm_slots import CommSlots
        self.comm_release=CommSlots(self.h.get('comm_slots',1),self.h['core_comm_bytes'])
        self.direct_staging_stats=dict(network_payload_bytes=0,scatter_bytes=0,
                                      broadcast_bytes=0,buffer_reuses=0,max_buffer_bytes=0)
        if self.h.get('direct_combine_receive', False):
            # Fixed space for all routed values through the largest batch.
            # Owned by the combine phase after local attention has released it.
            combine_bytes = align(1024 * 6 * (5120 * 2 // len(MAIN)))
            if combine_bytes > self.h['core_workspace_bytes']:
                raise ValueError('direct combine receive exceeds the MAIN core workspace')
            self.direct_staging_stats.update(direct_combine_bytes=0,
                                             combine_receive_bytes_per_core=combine_bytes)
        legacy_memory=self.s.memory
        def checked_memory(card,nbytes,deps,name,*,hbm=True,core=0,**meta):
            if hbm:
                raise AssertionError('direct HBM workload requires explicit SRAM endpoints: '+name)
            return legacy_memory(card,nbytes,deps,name,hbm=False,core=core,**meta)
        # The scheduler already rejects HBM in no-HBM mode.
        if self.s.native is None:
            self.s.memory=checked_memory

    def run(self, **layer_hooks):
        result = super().run(**layer_hooks)
        result['hbm_connectivity']='direct_to_every_core_sram'
        result['direct_hbm_stats']=dict(self.direct_hbm.stats)
        result['direct_staging_stats']=dict(self.direct_staging_stats)
        result['hbm_service_policy']='shared card HBM and endpoint SRAM joint nonpreemptive lease'
        result['communication_buffer_policy']='finite per-core slots, whole-row chunks, release after consumer drain'
        result['communication_slots']=self.comm_release.summary()
        return result

    def fetch_to(self,card,nbytes,deps,name,cores,**meta):
        cores=tuple(cores);nbytes=int(nbytes)
        return self.s.direct_read(card,[(c,split(nbytes,len(cores),i)) for i,c in enumerate(cores)],deps,name,**meta)

    def weight_refill(self,card,shards,deps,name,key):
        return self.s.direct_read(card,[(x['core'],x['bytes']) for x in shards if not x['resident']],deps,name,tensor_id=key)

    def hbm_store(self,card,nbytes,deps,name,sources,**meta):
        sources=tuple(sources);assert sum(n for _,n in sources)==nbytes
        return self.s.direct_write(card,sources,deps,name,**meta)

    def cache_refill(self,card,fills,waits,name,key):
        ready=self.s.direct_read(card,[(shard['core'],shard['bytes']) for shard,_ in fills],waits,
                                 name+'.cache_refill',tensor_id=key)
        for _,entry in fills:entry['ready']=ready

    def candidate_spool(self,card,size,deps,cores=AUX):
        spool=self.hbm_store(card,size,deps,'index.merge_workspace_write',
                             [(c,split(size,len(MAIN),i)) for i,c in enumerate(MAIN)])
        return self.fetch_to(card,size,[spool],'index.merge_workspace_read',cores)

    def attention_working_set(self,card,amount,deps,cores,group,parts=None):
        if parts is None:
            # The legacy attention mapping consumes a full copy on every core.
            # Direct connectivity does not make these independent copies free.
            endpoints=[(c,amount) for c in cores]
        else:
            rows=sum(p['rows'] for p in parts);assert amount%rows==0
            endpoints=[(cores[p['lane']],p['rows']*(amount//rows)) for p in parts]
        return self.s.direct_read(card,endpoints,deps,'attention.kv_working_set_read',
                                  target_die=cores[0]//34,group_id=group,
                                  placement='full_per_core_copy' if parts is None else 'query_row_owned')

    def expert_input(self,card,slot,rows,deps,shared,*,input_ranges=None,retain_mxfp8=False,**meta):
        # Output-column sharding needs the complete activation on every core.
        if retain_mxfp8 and (self.fp8_spools is None or shared):
            raise ValueError('packed expert tile requires live MXFP8 dispatch storage')
        if self.fp8_spools is not None and not shared:
            cores = GROUPS[slot]
            packed = rows*MXFP8_HIDDEN_ROW
            # MX gate/up keep packed A in the down scratch until after up.
            region = self.pipeline_layout['fields']['down_accumulator_fp32' if retain_mxfp8 else 'gate_fp32']
            packed_base = 0
            if retain_mxfp8 and self.h.get('no_hbm'):
                fields,stride = compact_panel_fields(self.pipeline_layout,packed_rhs=True)
                region = fields['down_accumulator_fp32']
                bank = meta['expert_buffer_bank']
                assert bank in (0,1) and 2*stride <= self.pipeline_layout['reserved_bytes']
                assert region['offset']+region['bytes'] <= fields['output_bf16']['offset']
                packed_base = bank*stride
            if (32*MXFP8_HIDDEN_ROW if retain_mxfp8 else packed) > region['bytes']:
                raise ValueError('packed expert input exceeds reserved staging')
            if retain_mxfp8:
                meta['packed_a_buffer_offset'] = packed_base+region['offset']
            keep_fp8 = self.h.get('routed_expert_fp8')
            if keep_fp8:
                # The ordinary gate scratch is reclaimed after gate. Hold A
                # through up in the input bank. Early banks have dedicated A.
                src = 'packed_input_offset' if self.s.context.get('expert_early_tile') else 'bf16_input_offset'
                meta['packed_a_buffer_offset'] = meta[src]
            if input_ranges is None:
                received = [self.s.direct_read(card,[(c,packed) for c in cores],deps,
                                              'expert.mxfp8_input',physical_slot=slot,**meta)]
            else:
                received = []
                output_row = 0
                for source_row, count in input_ranges:
                    transfer = count * MXFP8_HIDDEN_ROW
                    # Charge HBM startup and arbitration for each contiguous run.
                    received.append(self.s.direct_read(
                        card, [(c,transfer) for c in cores], deps, 'expert.mxfp8_input_gather',
                        **dict(meta, input_rows=count, physical_slot=slot, source_row_offset=source_row,
                               destination_buffer_row_offset=output_row),
                    ))
                    output_row += count
                if output_row != rows:
                    raise AssertionError('expert input gather does not match its tile row count')
            if keep_fp8:
                visible = self.s.join('expert.mxfp8_tile_visible',received)
                return self._pad_mxfp8(card,cores,rows,5120,visible,meta['expert_buffer_bank'],
                    dict.fromkeys(cores,meta['packed_a_buffer_offset']),'expert')
            if retain_mxfp8 and rows < 32:
                tail = (32-rows)*MXFP8_HIDDEN_ROW
                if self.h.get('no_hbm'):
                    meta['staging_offset_bytes'] = meta['packed_a_buffer_offset']+rows*MXFP8_HIDDEN_ROW
                received = [self._panel_event(card,core,'expert.mxfp8_zero_pad','MEM',received,
                                               40+self._memory_ticks(tail),nbytes=tail,**meta) for core in cores]
            if retain_mxfp8 and self.h.get('expert_mx_ops')=='gate-up':
                return self.s.join('expert.mxfp8_tile_visible',received)
            chunk = meta.get('unpack_rows',0)
            if chunk and chunk < rows:
                # One inbox multicast, then independent row ranges on each
                # core. Every range keeps its original scale group boundaries.
                chunks = []
                for start in range(0,rows,chunk):
                    count = min(rows-start,chunk)
                    elems = count*5120
                    info = dict(meta,input_rows=count,input_row_offset=meta['input_row_offset']+start,
                                packed_input_offset=meta['packed_input_offset']+start*MXFP8_HIDDEN_ROW,
                                bf16_input_offset=meta['bf16_input_offset']+start*BF16_HIDDEN_ROW)
                    chunks.append(self.stage(card,'expert.mxfp8_unpack',received,0,0,cores=cores,
                        per_core=[(3*elems,count*MXFP8_HIDDEN_ROW)]*len(cores),
                        outputs=[count*BF16_HIDDEN_ROW]*len(cores),
                        kv_formats=[(0,elems)]*len(cores),converted_dtype='bf16',**info))
                return self.s.join('expert.input_ranges_visible',chunks)
            elements = rows*5120
            return self.stage(card,'expert.mxfp8_unpack',received,0,0,cores=cores,
                              per_core=[(3*elements,packed)]*len(cores),
                              outputs=[rows*BF16_HIDDEN_ROW]*len(cores),
                              kv_formats=[(0,elements)]*len(cores),converted_dtype='bf16',**meta)
        if input_ranges is not None:
            raise ValueError('expert input gather requires routed MXFP8 dispatch')
        if self.h.get('routed_expert_fp8') and not shared:
            assert self.s.context['layer_id']>=40
            cores = GROUPS[slot]
            raw = rows*BF16_HIDDEN_ROW
            token = self.s.direct_read(card,[(c,raw) for c in cores],deps,'expert.input',
                physical_slot=slot,placement='full_per_core_copy',
                destination_offset_bytes=meta['bf16_input_offset'],**meta)
            ops = self.h['routed_expert_fp8']['quant_ops_per_element']
            visible = self.stage(card,'expert.draft_mxfp8_pack',[token],0,0,cores=cores,
                per_core=[(rows*5120*ops,raw)]*len(cores),outputs=[rows*MXFP8_HIDDEN_ROW]*len(cores),
                staging_input_offset_bytes=meta['bf16_input_offset'],
                staging_output_offset_bytes=meta['packed_input_offset'],
                storage_dtype='e4m3+e8m0',scale_block_elements=32,**meta)
            return self._pad_mxfp8(card,cores,rows,5120,visible,meta['expert_buffer_bank'],
                dict.fromkeys(cores,meta['packed_input_offset']),'expert')
        return self.s.direct_read(card,[(c,rows*5120*2) for c in GROUPS[slot]],deps,
                                  'shared.input' if shared else 'expert.input',physical_slot=slot,
                                  placement='full_per_core_copy',**meta)

    def expert_output(self,card,slot,rows,dep,**meta):
        shards=columns(5120,len(GROUPS[slot]))
        sources=[(c,rows*sum(valid for _,valid,_ in lane)*2) for c,lane in zip(GROUPS[slot],shards)]
        return self.hbm_store(card,rows*5120*2,[dep],'expert.output_spool_write',sources,
                              physical_slot=slot,placement='N64_column_shards',**meta)

    def expert_output_store(self,card,slot,nbytes,deps,**meta):
        return self.s.direct_write(card,[(GROUPS[slot][0],nbytes)],deps,'expert.output_spool_write',physical_slot=slot,**meta)

    def _acquire(self,card,core,deps,nbytes,*,comm_pool=None):
        pool = self.comm_release if comm_pool is None else comm_pool
        pool.check(nbytes)
        self.direct_staging_stats['max_buffer_bytes']=max(self.direct_staging_stats['max_buffer_bytes'],nbytes)
        old=pool.get((card,core))
        if old is not None:self.direct_staging_stats['buffer_reuses']+=1
        return [*deps,*([old] if old is not None else [])]

    def _network(self,src,src_core,dst,dst_core,nbytes,deps,name,*,burst_payload_bytes=0,
                 launch_deps=(),comm_pool=None,**meta):
        """Real SRAM read, routed transfer, real destination SRAM write."""
        s=self.s
        source=s.memory(src,nbytes,deps,name+'.source_sram_read',hbm=False,core=src_core,**meta)
        buffered_return = (name=='moe.peer_return_transfer' and self.h.get('moe_buffered_return_switch')
                           and src//CARDS_PER_SERVER!=dst//CARDS_PER_SERVER)
        if (name=='moe.peer_return_transfer' and self.h.get('moe_return_head_gate')
                and src//CARDS_PER_SERVER!=dst//CARDS_PER_SERVER):
            buffered_return = True
        launch = [source] if buffered_return else [source,*launch_deps]
        destination_deps = launch_deps if buffered_return else ()
        origin,destination=router(src,src_core),router(dst,dst_core)
        return_retirement = name=='moe.peer_return_transfer' and self.h.get('moe_return_source_retirement')
        dispatch_retirement = name in ('moe.dispatch','moe.relay_uplink') and self.h.get('moe_dispatch_source_retirement')
        early_retirement = return_retirement or dispatch_retirement
        if burst_payload_bytes and nbytes > burst_payload_bytes:
            bursts,retirements = [],[]
            for offset in range(0,nbytes,burst_payload_bytes):
                size = min(burst_payload_bytes,nbytes-offset)
                done = s.transfer(origin,destination,size,launch,name,
                                  source_retirement=early_retirement,
                                  destination_deps=destination_deps,
                                  return_burst_offset=offset,return_burst_bytes=size,**meta)
                if early_retirement:
                    done,retired = done
                    retirements.append(retired)
                bursts.append(done)
            wire = s.join(name+'.all_bursts_visible',bursts)
            source_done = s.join(name+'.all_source_bursts_retired',retirements) if early_retirement else wire
            self.direct_staging_stats['network_segmented_bursts'] = (
                self.direct_staging_stats.get('network_segmented_bursts',0)+len(bursts))
        else:
            done=s.transfer(origin,destination,nbytes,launch,name,source_retirement=early_retirement,
                            destination_deps=destination_deps,**meta)
            wire,source_done = done if early_retirement else (done,done)
        received=s.memory(dst,nbytes,[wire],name+'.destination_sram_write',hbm=False,core=dst_core,**meta)
        self.direct_staging_stats['network_payload_bytes']+=nbytes
        pool = self.comm_release if comm_pool is None else comm_pool
        pool[src,src_core]=source_done
        if early_retirement:
            key = 'dispatch_source_retirement_lead_ticks' if dispatch_retirement else 'source_retirement_lead_ticks'
            self.direct_staging_stats[key] = self.direct_staging_stats.get(key,0)+wire.end-source_done.end
        return received

    def _distribute(self,card,source,nbytes,deps,name,broadcast=False):
        """Drain AUX receive buffer into reserved MAIN workspaces."""
        s=self.s
        read=s.memory(card,nbytes,deps,name+'.source_sram_read',hbm=False,core=source)
        amounts=[nbytes if broadcast else split(nbytes,len(MAIN),i) for i in range(len(MAIN))]
        delivery=s.tree([(router(card,source),router(card,c),n) for c,n in zip(MAIN,amounts) if n],
                        [read],name,broadcast=broadcast,collective=True)
        written=[s.memory(card,n,[delivery],name+'.destination_sram_write',hbm=False,core=c)
                 for c,n in zip(MAIN,amounts) if n]
        done=s.join(name+'.ready',written)
        self.direct_staging_stats['broadcast_bytes' if broadcast else 'scatter_bytes']+=sum(amounts)
        self.comm_release[card,source]=done
        return done

    def _moe_aux_endpoint(self, dest, slot):
        if self.h.get('moe_stripe_endpoints', False):
            return AUX[2*((dest+slot)%4)]
        return AUX[0]

    def dispatch_buckets(self, route, routes, source_spools):
        if not self.h.get('dispatch_source_ready', False):
            yield from super().dispatch_buckets(route, routes, source_spools)
            return
        source_ready = {owner: max(routes[owner].end, source_spools[owner].end)
                        for owner, counts in route.items() if counts}
        buckets = {owner: sorted(route[owner].items()) for owner in source_ready}
        pending = []
        for owner, ready in source_ready.items():
            core = self._moe_aux_endpoint(*buckets[owner][0][0])
            endpoint = self.comm_release.next_release_tick((owner,core))
            heappush(pending, (max(ready,endpoint), 0, owner))
        while pending:
            _, index, owner = heappop(pending)
            key, count = buckets[owner][index]
            yield owner, key, count
            if index + 1 < len(route[owner]):
                # The submitted bucket has committed its source slot, including
                # any fabric wait. Update only that owner's next eligible issue.
                core = self._moe_aux_endpoint(*buckets[owner][index+1][0])
                endpoint = self.comm_release.next_release_tick((owner,core))
                heappush(pending,(max(source_ready[owner],endpoint),index+1,owner))

    def moe(self, inputs, q, draft):
        if draft or not self.h.get('fp8_dispatch', False):
            return super().moe(inputs,q,draft)
        self.fp8_spools = {}
        self.fp8_spool_rows = q
        try:
            return super().moe(inputs,q,draft)
        finally:
            self.fp8_spools = None

    def _mxfp8_dispatch_source(self, owner, source_spool):
        if owner not in self.fp8_spools:
            rows = self.fp8_spool_rows
            cores = MAIN[::4]  # Five contiguous 32-element scale blocks per worker.
            read = self.fetch_to(owner,rows*BF16_HIDDEN_ROW,[source_spool],'moe.dispatch_bf16_read',cores)
            cast = self.stage(owner,'moe.dispatch_mxfp8_cast',[read],rows*5120*6,
                              rows*BF16_HIDDEN_ROW,cores=cores,output_bytes=rows*MXFP8_HIDDEN_ROW,
                              storage_dtype='e4m3+e8m0',scale_block_elements=32)
            total = rows*MXFP8_HIDDEN_ROW
            sources = [(c,split(total,len(cores),i)) for i,c in enumerate(cores)]
            self.fp8_spools[owner] = self.hbm_store(owner,total,[cast],'moe.dispatch_mxfp8_spool',sources)
        return self.fp8_spools[owner]

    def moe_dispatch(self,owner,dest,slot,count,deps,source_spool,*,packed_source=False,**meta):
        s=self.s;root=GROUPS[slot][0];out=[]
        send_core=self._moe_aux_endpoint(dest,slot)
        row_bytes = BF16_HIDDEN_ROW
        tensor = 'owner_hidden_spool'
        if self.fp8_spools is not None:
            if not packed_source:
                source_spool = self._mxfp8_dispatch_source(owner,source_spool)
            row_bytes = MXFP8_HIDDEN_ROW
            tensor = 'owner_mxfp8_spool'
        elif packed_source:
            raise ValueError('a packed dispatch source requires MXFP8 dispatch')
        append = packed_source and self.h.get('moe_receiver_append',False)
        claim = None
        rows_per_chunk=self.comm_release.stride//(row_bytes+8)
        assert rows_per_chunk>0
        for offset in range(0,count,rows_per_chunk):
            rows=min(rows_per_chunk,count-offset);data=rows*row_bytes;wire=rows*(row_bytes+8)
            info=dict(meta,physical_slot=slot,owner_card=owner,input_rows=rows,
                      bucket_row_offset=offset,source_tensor=tensor,source_card=owner,
                      source_core=send_core,destination_core=root)
            if append:
                info.pop('input_row_offset')
            else:
                info['input_row_offset']=meta['input_row_offset']+offset
            wait=self._acquire(owner,send_core,[*deps,source_spool],wire)
            wait=self._acquire(dest,root,wait,wire)
            staged=s.direct_read(owner,[(send_core,data)],wait,'moe.dispatch_source_read',**info)
            stored,claim = self._dispatch_chunk_store(dest,count,data,wire,staged,append,claim,info)
            out.append(stored)
        return s.join('moe.dispatch_bucket_visible',out or deps)

    def _dispatch_chunk_store(self,dest,count,data,wire,staged,append,claim,info):
        s = self.s
        deps,claim = self._dispatch_chunk_receive(dest,count,wire,staged,append,claim,info)
        root = info['destination_core']
        stored = s.direct_write(dest,[(root,data)],deps,'moe.dispatch_spool_write',**info)
        self.comm_release[dest,root] = stored
        return stored,claim

    def _dispatch_chunk_receive(self,dest,count,wire,staged,append,claim,info):
        owner,send_core,root,slot = (info[k] for k in
            ('owner_card','source_core','destination_core','physical_slot'))
        arrival = self._network(owner,send_core,dest,root,wire,[staged],'moe.dispatch',**info)
        deps = [arrival]
        if append:
            if claim is None:
                claim = self.reserve_expert_inbox(owner,dest,slot,root,count,arrival,
                                                  window=info.get('dispatch_window'))
            deps.append(claim)
            info['append_claim_id'] = claim.id
        return deps,claim

    def moe_dispatch_source_batch(self,owner,packets):
        """Use one HBM read for complete MXFP8 buckets on distinct sender SRAM ports."""
        assert self.fp8_spools is not None and 2<=len(packets)<=4
        s = self.s
        append = self.h.get('moe_receiver_append',False)
        chunks,reads,wait,ranges = [],[],[],[]
        for dest,slot,count,routed,packed,meta in packets:
            root,send_core = GROUPS[slot][0],self._moe_aux_endpoint(dest,slot)
            data,wire = count*MXFP8_HIDDEN_ROW,count*(MXFP8_HIDDEN_ROW+8)
            info = dict(meta,physical_slot=slot,owner_card=owner,input_rows=count,
                        bucket_row_offset=0,source_tensor='owner_mxfp8_spool',source_card=owner,
                        source_core=send_core,destination_core=root)
            if append:
                info.pop('input_row_offset')
            wait.extend(self._acquire(owner,send_core,[routed,packed],wire))
            wait.extend(self._acquire(dest,root,[],wire))
            chunks.append((dest,count,data,wire,info))
            reads.append((send_core,data))
            ranges.append((dest,slot,send_core,count,info['source_wave_mask'],info.get('dispatch_window')))
        assert len({core for core,_ in reads})==len(reads)
        staged = s.direct_read(owner,reads,wait,'moe.dispatch_source_read',
                               owner_card=owner,dispatch_read_ranges=tuple(ranges))
        if self.h.get('moe_dispatch_pair_store_hbm') and len(chunks)==2 and chunks[0][0]==chunks[1][0]:
            return self._dispatch_pair_store(chunks,staged,append)
        visible = []
        for dest,count,data,wire,info in chunks:
            stored,_ = self._dispatch_chunk_store(dest,count,data,wire,staged,append,None,info)
            visible.append(s.join('moe.dispatch_bucket_visible',[stored]))
        return visible

    def _dispatch_pair_store(self,chunks,staged,append):
        """Keep both receive slots leased while looking for a joint commit."""
        s = self.s
        dest = chunks[0][0]
        pending = []
        for _,count,data,wire,info in chunks:
            deps,_ = self._dispatch_chunk_receive(dest,count,wire,staged,append,None,info)
            pending.append(((info['destination_core'],data),deps,info))
        sources = [src for src,_,_ in pending]
        assert sources[0][0]!=sources[1][0]
        deps = tuple(dict.fromkeys(d for _,wait,_ in pending for d in wait))
        single = [self.direct_hbm.service_window(dest,[src],max(d.end for d in wait))[1]
                  for src,wait,_ in pending]
        _,joint_end = self.direct_hbm.service_window(dest,sources,max(d.end for d in deps))
        guard = self.h['hbm_first_ticks']+self.h['sram_first_ticks']
        extra = joint_end-min(single)
        if extra<=guard:
            ranges = tuple((core,info['physical_slot'],info.get('dispatch_window'),
                            info.get('append_claim_id'),info.get('input_row_offset'),size)
                           for (core,size),_,info in pending)
            stored = s.direct_write(dest,sources,deps,'moe.dispatch_spool_write',
                owner_card=pending[0][2]['owner_card'],dispatch_store_ranges=ranges)
            commits = (stored,stored)
            self.pipeline_stats['dispatch_hbm_store_pairs'] += 1
            self.pipeline_stats['dispatch_hbm_store_max_extra_ticks'] = max(
                self.pipeline_stats['dispatch_hbm_store_max_extra_ticks'],extra)
        else:
            commits = tuple(s.direct_write(dest,[src],wait,'moe.dispatch_spool_write',**info)
                            for src,wait,info in pending)
        for (core,_),stored in zip(sources,commits,strict=True):
            self.comm_release[dest,core] = stored
        return [s.join('moe.dispatch_bucket_visible',[stored]) for stored in commits]

    def moe_return(self,dest,slot,owner,count,deps,**meta):
        s=self.s;root=GROUPS[slot][0];out=[]
        receive_core=self._moe_aux_endpoint(dest,slot)
        rows_per_chunk=self.comm_release.stride//(5120*2);assert rows_per_chunk>0
        for offset in range(0,count,rows_per_chunk):
            rows=min(rows_per_chunk,count-offset);size=rows*5120*2
            info=dict(meta,physical_slot=slot,owner_card=owner,output_rows=rows,bucket_row_offset=offset,
                      output_row_offset=meta.get('output_row_offset',0)+offset,
                      source_tensor='expert_output_spool',source_card=dest,destination_core=receive_core)
            wait=self._acquire(dest,root,deps,size)
            if self.h.get('direct_combine_receive', False):
                read=s.direct_read(dest,[(root,size)],wait,'moe.return_spool_read',
                                   **{**info, 'destination_core': None})
                out.append(self._combine_to_consumers(dest,root,owner,size,read,info))
                continue
            wait=self._acquire(owner,receive_core,wait,size)
            read=s.direct_read(dest,[(root,size)],wait,'moe.return_spool_read',**info)
            arrived=self._network(dest,root,owner,receive_core,size,[read],'moe.combine_return',**info)
            out.append(self._distribute(owner,receive_core,size,[arrived],'moe.combine_to_main'))
        return s.join('moe.return_bucket_ready',out or deps)

    def _combine_to_consumers(self, dest, root, owner, size, staged, meta):
        """Route disjoint output columns over the shared network to MAIN SRAM."""
        s = self.s
        info = {**meta, 'destination_core': None,
                'destination_tensor': 'routed_combine_contributions'}
        read = s.memory(dest, size, [staged], 'moe.combine_direct.source_sram_read',
                        hbm=False, core=root, **info)
        source = router(dest, root)
        core_bytes, tail = divmod(size, len(MAIN))
        assert core_bytes > 0 and not tail
        # Each edge carries only the column shards routed over that edge.
        # Shared upstream edges carry the sum. The endpoint stores own their
        # disjoint expert buckets in the existing SRAM workspace until combine.
        delivered = s.tree([(source, router(owner,c), core_bytes) for c in MAIN],
                           [read], 'moe.combine_direct')
        self.comm_release[dest,root] = delivered
        writes = [s.memory(owner, core_bytes, [delivered],
                           'moe.combine_direct.destination_sram_write',
                           hbm=False, core=c, **{**info, 'destination_core': c}) for c in MAIN]
        self.direct_staging_stats['network_payload_bytes'] += size
        self.direct_staging_stats['direct_combine_bytes'] += size
        return s.join('moe.combine_direct.visible',writes)

    def shared_return(self,card,q,dep):
        return self.fetch_to(card,q*5120*2,[dep],'shared.combine_input_read',MAIN)

    def engram_lookup(self,card,dest,rows,deps,*,spool_offset=None):
        s = self.s
        request_core = AUX[2*(dest%4)+1] if spool_offset is not None else AUX[0]
        service = AUX[2*(card%4)+(spool_offset is not None)]
        out = []
        dedicated = getattr(self,'engram_comm_release',None) if spool_offset is not None else None
        pool = self.comm_release if dedicated is None else dedicated
        rows_per_chunk=pool.stride//264;assert rows_per_chunk>0
        for offset in range(0,rows,rows_per_chunk):
            count=min(rows_per_chunk,rows-offset);size=count*264
            info=dict(owner_card=card,table_owner_card=dest,table_row_offset=offset,table_rows=count,
                      source_core=request_core,service_core=service)
            wait=self._acquire(card,request_core,deps,size,comm_pool=pool)
            wait=self._acquire(dest,service,wait,size,comm_pool=pool)
            if dedicated is not None:
                base = self.memory['engram_lookup_sram']['base_by_core']
                info['engram_request_slot_offset_bytes'] = base[request_core]+pool.stride*pool.selected[card,request_core]
                info['engram_service_slot_offset_bytes'] = base[service]+pool.stride*pool.selected[dest,service]
            request=self._network(card,request_core,dest,service,count*8,wait,'engram.lookup_request',
                                  comm_pool=pool,**info)
            read=s.direct_read(dest,[(service,size)],[request],'engram.table_rows',**info)
            returned=self._network(dest,service,card,request_core,size,[read],'engram.row_return',
                                   comm_pool=pool,**info)
            if spool_offset is None:
                stored = self._distribute(card,request_core,size,[returned],'engram.input_to_main',broadcast=True)
            else:
                stored = s.direct_write(card,[(request_core,size)],[returned],'engram.prefetch_packed_commit',
                                        **info,spool_offset_bytes=spool_offset+offset*264,
                                        logical_row_first=dest+offset*64,logical_row_stride=64)
                pool[card,request_core] = stored
            out.append(stored)
        return s.join('engram.lookup_rows_ready',out or deps)

    def engram_delivery(self,card,q,responses):return responses


from .workload import Workload as BaseWorkload
from .optimized_workload import OptimizedWorkload
from .panel_gemm import PanelGemmMixin


class DirectBaselineWorkload(HBMDirectMixin,BaseWorkload):
    """Legacy operator scheduling with direct HBM physical connectivity."""


class DirectHBMWorkload(HBMDirectMixin,PanelGemmMixin,OptimizedWorkload):
    """Direct HBM, original attention, and panel GEMM for routed target experts."""
