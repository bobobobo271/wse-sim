"""FP4 expert matmul with resident FP32 sums and a two-panel B buffer."""
import math

from .mapping import GROUPS, align, columns, packed
from .vector_cost import vector_workers


K_PANEL = 512
M_TILE = 32
N_TILE = 64
K_TILE = 128


def panel_sizes(k_panel=K_PANEL):
    return dict(a_tile=M_TILE*k_panel*2, b_pingpong=2*k_panel*N_TILE*2,
                fp32_chains=2*M_TILE*N_TILE*4)

def decoded_panel_layout(layout):
    """Alias unused whole-K scratch in the existing two-bank reservation."""
    fields = {key: field['bytes'] for key,field in layout['fields'].items()}
    fields['gate_up_weight_unpack_pingpong_bf16'] = panel_sizes()['b_pingpong']
    fields['gate_up_partial_and_accumulator_fp32'] = panel_sizes()['fp32_chains']
    bank_bytes = sum(align(size) for size in fields.values())
    cache_start = 2*bank_bytes
    offsets = []
    for gate,down in zip(columns(2304),columns(5120)):
        gate_bytes = align(5120*2*sum(width for _,_,width in gate))
        down_bytes = align(2304*2*sum(width for _,_,width in down))
        offsets.append({'expert.gate':cache_start,'expert.down':cache_start+gate_bytes,
                        'end':cache_start+gate_bytes+down_bytes})
    peak = max(x['end'] for x in offsets)
    if peak > layout['reserved_bytes']:
        raise ValueError('decoded expert panels exceed per-core staging reservation')
    return dict(bank_bytes=bank_bytes,cache_start=cache_start,peak_bytes=peak,offsets=offsets)


class PanelGemmMixin:
    """Reuse a converted B panel across up to two independently ready M tiles."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        mode = self.h.get('expert_matmul','panel')
        if mode not in ('legacy','acc','panel'):
            raise ValueError('expert_matmul must be legacy, acc or panel')
        self.reuse_expert_weights = mode=='panel'
        self.panel_stats = dict(m_tiles=0,pairs=0,packed_weight_bytes_saved=0,
                                unpack_work_saved=0,partial_write_avoided_bytes=0)
        self.panel_b_leases = {}
        self.panel_cache_layout = None
        self.up_panel_cache = {}
        self.expert_mx = self.h.get('expert_mx_profile')
        if self.expert_mx:
            if mode!='panel' or not self.h.get('fp8_dispatch') or self.h['core_hz']!=self.expert_mx['clock_hz']:
                raise ValueError('expert MX requires panel GEMM, MXFP8 dispatch, and the native core clock')
            self.panel_stats.update(mx_cube_calls=0,mx_cast_tiles=0,mx_partial_write_bytes=0)
        if self.h.get('expert_decoded_panels', False):
            if mode != 'panel' or self.pipeline_policy != 'expert_streaming':
                raise ValueError('decoded panels require the streaming expert matmul')
            self.panel_cache_layout = decoded_panel_layout(self.pipeline_layout)
            self.panel_stats.update(cache_hits=0,cache_fills=0,cache_read_bytes=0,
                                    cache_write_bytes=0,cache_unpack_work_saved=0)
        if self.h.get('expert_up_panel_cache'):
            if self.panel_cache_layout is None:
                raise ValueError('up panel cache requires decoded expert panels')
            self.allocate_up_panel_cache()

    def allocate_up_panel_cache(self):
        panel_bytes = K_PANEL*N_TILE*2
        for row in self.memory['per_core']:
            group = row['group']
            if group is None or group == 7:
                continue
            core = row['core']
            lane = GROUPS[group].index(core)
            full_bytes = 5120 * 2 * sum(width for _,_,width in columns(2304)[lane])
            start = align(row['total'])
            capacity = min(full_bytes, (self.h['sram_bytes_per_core']-start)//panel_bytes*panel_bytes)
            if capacity <= 0:
                continue
            self.up_panel_cache[core] = dict(base=start,bytes=capacity)
            self.allocations.append(dict(core=core,tensor='expert_up_decoded_panel_cache',category='cache',
                                         offset=start,valid_bytes=capacity,allocated_bytes=capacity))
            self.memory['per_card_sram_bytes'] += start+capacity-row['total']
            row['total'] = start+capacity
        self.memory['up_decoded_panel_cache'] = self.up_panel_cache
        self.memory['init_minimum_seconds'] = self.memory['per_card_sram_bytes']/self.h['hbm_Bps_per_card']

    def run(self, **layer_hooks):
        result = super().run(**layer_hooks)
        result['expert_matmul'] = self.h.get('expert_matmul','panel')
        result['expert_panel_stats'] = dict(self.panel_stats)
        if self.panel_cache_layout is not None:
            result['expert_decoded_panel_layout'] = self.panel_cache_layout
        return result

    def _panel_event(self, card, core, op, unit, deps, ticks, *, nbytes=0, flops=0, **meta):
        s = self.s
        key = f'System/Cards/Card {card}/Die {core//34}/Core {core}/{unit}'
        row = self.ledger[op]
        row['FLOPs'] += flops
        row['logical_bytes'] += nbytes
        row['calls'] += 1
        return s.event(op, key, deps, ticks=ticks, nbytes=nbytes, flops=flops, **meta)

    def _memory_ticks(self, size):
        return (size*66_000_000_000 + self.h['sram_Bps_per_core']-1)//self.h['sram_Bps_per_core']

    def _vec_ticks(self, elements, traffic=0):
        rate = self.h['vec_bytes_per_cycle']*self.h['core_hz']*self.h['vec_efficiency']
        return 320 + math.ceil(max(elements*4, traffic)*66e9/rate)

    def _cube_ticks(self, work, instructions=1):
        rate = self.h['cube_flops_per_s_per_core']['bf16'] * self.h['cube_efficiency']
        return 640*instructions + math.ceil(work*66e9/rate)

    def _panel_gemm(self, card, op, key, tiles, decoded=None):
        s = self.s
        k,n = (2304,5120) if op=='expert.down' else (5120,2304)
        group = GROUPS[s.context['expert_group']]
        assert k % K_TILE == 0
        assert 1 <= len(tiles) <= 2
        weights = panel_sizes()
        assert weights['b_pingpong'] <= self.pipeline_layout['fields']['gate_up_weight_unpack_pingpong_bf16']['bytes']
        assert weights['fp32_chains'] <= 32*1024
        result = [[] for _ in tiles]
        if not hasattr(self,'panel_acc_leases'):
            self.panel_acc_leases = {}
        mx = self.expert_mx if (op=='expert.up' or op=='expert.gate' and self.h.get('expert_mx_ops')=='gate-up') else None
        if mx:
            partial = M_TILE*32*4
            # The two activation banks are separate allocations. Each has one
            # partial and two FP32 accumulator slots for its current N32 tile.
            assert 3*partial <= weights['fp32_chains']
        self.panel_stats['m_tiles'] += len(tiles)
        self.panel_stats['pairs'] += len(tiles) == 2
        for lane,(core,n_tiles) in enumerate(zip(group,columns(n,len(group)))):
            if not n_tiles:
                continue
            if mx:
                assert all(valid==width==64 for _,valid,width in n_tiles)
                n_tiles = [(col+half,32,32) for col,_,_ in n_tiles for half in (0,32)]
            prefix = (card, core, tiles[0][0])
            b_free = self.panel_b_leases.setdefault(prefix, [None, None])
            # A staging slot and one internal FP32 output chain per live M tile.
            chain = []
            for bank,_,dep in tiles:
                last = self.panel_acc_leases.get((card,core,bank))
                chain.append(s.join(op+'.acc_acquire',[dep,last]) if last is not None else dep)
            for local_index,(col, valid, width) in enumerate(n_tiles):
                assert width <= N_TILE
                for step, start in enumerate(range(0, k, K_PANEL)):
                    span = min(K_PANEL,k-start)
                    b_slot = step % 2
                    waits = [tiles[0][2]]
                    if b_free[b_slot] is not None:
                        waits.append(b_free[b_slot])
                    bp = packed(span,width,'fp4')
                    meta = dict(weight_tensor=key, n_offset=col, k_offset=start,
                                k_size=span, panel_buffer=b_slot, shared_m_tiles=len(tiles))
                    unpack_work = (1 if mx else 4)*span*width
                    b_bytes = span*width*33//32 if mx else span*width*2
                    cache_key = (op,core,col,start)
                    cache_offset = b_bytes*(local_index*k+start)//span
                    if mx:
                        assert span==K_PANEL and (M_TILE,width,span)==tuple(mx['tile_shape'])
                        meta.update(rhs_dtype='e4m3+e8m0',lhs_dtype='e4m3+e8m0',accumulator_dtype='fp32')
                    if op=='expert.up':
                        layout = self.up_panel_cache.get(core)
                        if layout and decoded is not None and cache_offset+b_bytes<=layout['bytes']:
                            meta['decoded_panel_sram_address'] = layout['base']+cache_offset
                    elif decoded is not None:
                        layout = self.panel_cache_layout['offsets'][lane]
                        offset = layout[op]+cache_offset
                        assert offset+b_bytes <= layout['end']
                        meta['decoded_panel_offset'] = offset
                    cacheable = 'decoded_panel_offset' in meta or 'decoded_panel_sram_address' in meta
                    cached = decoded.get(cache_key) if cacheable else None
                    if cached is None:
                        br = self._panel_event(card,core,op+'.panel_packed_read','SRAM',waits,
                                               self.h['sram_first_ticks']+self._memory_ticks(bp),nbytes=bp,**meta)
                        if mx:
                            groups,tail=divmod(span*width,mx['convert_elements'])
                            assert not tail
                            pes=self.h['ssm_vector']['pes']
                            workers=tuple(((groups+pes-1-pe)//pes)*mx['convert_fp4_fp8_cycles']*40 for pe in range(pes))
                            conv = self._panel_event(card,core,op+'.fp4_to_fp8','Vec',[br],max(workers),
                                                     flops=span*width,vec_worker_ticks=workers,**meta)
                            self.panel_stats['mx_cast_tiles'] += groups
                        else:
                            workers = vector_workers(self.h,'expert',span*width) if 'ssm_vector' in self.h else ()
                            conv = self._panel_event(card,core,op+'.fp4_unpack_scale','Vec',[br],
                                                     max(workers) if workers else self._vec_ticks(unpack_work,bp),
                                                     flops=unpack_work,vec_worker_ticks=workers,**meta)
                    else:
                        conv = self._panel_event(card,core,op+'.cached_panel_read','SRAM',
                                                 [*waits,cached],self.h['sram_first_ticks']+self._memory_ticks(b_bytes),
                                                 nbytes=b_bytes,**meta)
                        self.panel_stats['cache_hits'] += 1
                        self.panel_stats['cache_read_bytes'] += b_bytes
                        self.panel_stats['cache_unpack_work_saved'] += unpack_work
                    b = conv if mx and cached is not None else self._panel_event(
                        card,core,op+'.panel_b_ready','MEM',[conv],40+self._memory_ticks(b_bytes),nbytes=b_bytes,**meta)
                    self.panel_stats['packed_weight_bytes_saved'] += bp*(len(tiles)-1)
                    self.panel_stats['unpack_work_saved'] += unpack_work*(len(tiles)-1)
                    used = []
                    if cacheable and cached is None:
                        copy_out = self._panel_event(card,core,op+'.panel_cache_copy','MEM',[b],
                                                     40+self._memory_ticks(b_bytes),nbytes=b_bytes,**meta)
                        written = self._panel_event(card,core,op+'.panel_cache_write','SRAM',[copy_out],
                                                    self.h['sram_first_ticks']+self._memory_ticks(b_bytes),
                                                    nbytes=b_bytes,**meta)
                        self.panel_stats['cache_fills'] += 1
                        self.panel_stats['cache_write_bytes'] += b_bytes
                        decoded[cache_key] = written
                        used.append(written)
                        result[0].append(written)
                    if mx and cached is None:
                        b = self._panel_event(card,core,op+'.mx_panel_b_load','SRAM',[b],
                                              self.h['sram_first_ticks']+self._memory_ticks(b_bytes),nbytes=b_bytes,**meta)
                    for i,(bank,rows,_) in enumerate(tiles):
                        a_bytes = M_TILE*span*33//32 if mx else M_TILE*span*2
                        ar = self._panel_event(card,core,op+'.panel_a_read','SRAM',[chain[i]],
                                               self.h['sram_first_ticks']+self._memory_ticks(a_bytes),
                                               nbytes=a_bytes,expert_buffer_bank=bank,**meta)
                        work = 2*M_TILE*span*width
                        cube = self._panel_event(card,core,op+'.panel_accumulate','Cube',[ar,b],
                                                 mx['mx_cube_cycles']*40 if mx else self._cube_ticks(work,span//K_TILE),flops=work,
                                                 expert_buffer_bank=bank,**meta)
                        chain[i] = cube
                        used.append(cube)
                        if mx:
                            self.panel_stats['mx_cube_calls'] += 1
                            chain[i] = self._mx_sum_panel(card,core,op,bank,cube,step,partial,meta)
                    b_free[b_slot] = max(used,key=lambda d:d.end)
                if not mx:
                    self.panel_stats['partial_write_avoided_bytes'] += (k//K_TILE)*M_TILE*width*4*len(tiles)
                for i,(bank,rows,_) in enumerate(tiles):
                    elems = rows*valid
                    if mx:
                        chain[i] = self._panel_event(card,core,op+'.mx_final_read','SRAM',[chain[i]],
                                                     self.h['sram_first_ticks']+self._memory_ticks(partial),
                                                     nbytes=partial,expert_buffer_bank=bank,n_offset=col)
                    workers = vector_workers(self.h,'cast',elems) if 'ssm_vector' in self.h else ()
                    clear = self._panel_event(card,core,op+'.output_cast','Vec',[chain[i]],
                                              max(workers) if workers else self._vec_ticks(elems),
                                              flops=elems,vec_worker_ticks=workers,
                                              expert_buffer_bank=bank,n_offset=col)
                    chain[i] = self._panel_event(card,core,op+'.output_write','MEM',[clear],
                                                 40+self._memory_ticks(elems*2),nbytes=elems*2,
                                                 expert_buffer_bank=bank,n_offset=col)
            for i,done in enumerate(chain):
                self.panel_acc_leases[card,core,tiles[i][0]] = done
                result[i].append(done)
        return [s.join(op+'.resident_acc_complete',done) for done in result]

    def _mx_sum_panel(self, card, core, op, bank, cube, panel, size, meta):
        info=dict(meta,expert_buffer_bank=bank)
        partial = self._panel_event(card,core,op+'.mx_partial_write','MEM',[cube],
                                    40+self._memory_ticks(size),nbytes=size,**info)
        self.panel_stats['mx_partial_write_bytes'] += size
        if panel==0:
            return partial
        operands = self._panel_event(card,core,op+'.mx_acc_read','SRAM',[partial],
                                     self.h['sram_first_ticks']+self._memory_ticks(2*size),nbytes=2*size,**info)
        add = self._panel_event(card,core,op+'.mx_acc_add','Vec',[operands],
                                40*self.expert_mx['vec_add_fp32_cycles'],flops=size//4,**info)
        self.panel_stats['mx_partial_write_bytes'] += size
        return self._panel_event(card,core,op+'.mx_acc_write','MEM',[add],
                                 40+self._memory_ticks(size),nbytes=size,**info)

    def expert(self, card, slot, count, deps, layer, shared=False, input_jobs=None, tile_outputs=None,
               *, yield_waves=False):
        if shared or layer>=40 or input_jobs is None or self.h.get('expert_matmul','panel')=='legacy':
            if yield_waves:
                raise ValueError('expert wave scheduling requires routed target panels')
            return super().expert(card,slot,count,deps,layer,shared,input_jobs,tile_outputs)
        waves = self._expert_panel_waves(card,slot,deps,layer,input_jobs,tile_outputs)
        if yield_waves:
            return waves
        try:
            while True:
                next(waves)
        except StopIteration as stop:
            return stop.value

    def _expert_panel_waves(self, card, slot, deps, layer, input_jobs, tile_outputs):
        s = self.s
        cores = GROUPS[slot]
        initial = s.join('expert.inputs_ready',deps)
        banks = self.expert_banks.setdefault((card,slot),[None,None])
        done = []
        tile = 0
        reuse = self.reuse_expert_weights
        # Immutable for this expert's invocation only. The next layer can
        # reuse the same address range after the existing bank release.
        decoded = {} if self.panel_cache_layout is not None and len(input_jobs)>2 else None
        def input_deps(index):
            old = banks[index%2]
            return [initial,*input_jobs[index]['deps'],*([old] if old is not None else [])]

        while tile < len(input_jobs):
            yield max(d.end for d in input_deps(tile))
            s.context['expert_group'] = slot
            wave = []
            for index in (tile,tile+1):
                if index >= len(input_jobs):
                    break
                waits = input_deps(index)
                ready = max(d.end for d in waits)
                if wave and (not reuse or ready > wave[0][2].end):
                    break
                bank = index%2
                rows = input_jobs[index]['rows']
                active = sum(x is not None and x.end>ready for x in banks)
                assert banks[bank] is None or banks[bank].end<=ready
                self.pipeline_stats['tiles'] += 1
                self.pipeline_stats['reuses'] += banks[bank] is not None
                self.pipeline_stats['max_inflight_tiles'] = max(self.pipeline_stats['max_inflight_tiles'], 2 if active or wave else 1)
                self.pipeline_stats['overlapping_tile_starts'] += bool(active or wave)
                placement = dict(input_row_offset=index*M_TILE,input_rows=rows)
                if self.expert_mx:
                    placement['retain_mxfp8'] = True
                if 'physical_input_ranges' in input_jobs[index]:
                    placement['input_ranges'] = input_jobs[index]['physical_input_ranges']
                token = self.expert_input(card,slot,rows,waits,False,**placement)
                wave.append((bank,rows,token))
            gate = self._panel_gemm(card,'expert.gate',f'{layer}.slot{slot}.gate',wave,decoded)
            up = self._panel_gemm(card,'expert.up',f'{layer}.slot{slot}.up',wave,
                                  decoded if self.up_panel_cache else None)
            inputs = []
            for (bank,rows,_),g,u in zip(wave,gate,up):
                act = self.stage(card,'expert.swiglu',[g,u],rows*2304*18,rows*2304*8,cores=cores)
                act = self.collective(card,act,rows*2304*2,'expert.local_intermediate',cores)
                inputs.append((bank,rows,act))
            down = self._panel_gemm(card,'expert.down',f'{layer}.slot{slot}.down',inputs,decoded)
            for i,((bank,rows,_),token) in enumerate(zip(wave,down)):
                out = self.expert_output(card,slot,rows,token,output_row_offset=(tile+i)*M_TILE)
                banks[bank] = out
                done.append(out)
                if tile_outputs is not None:
                    tile_outputs.append(out)
            tile += len(wave)
            s.context.pop('expert_group')
        return s.join('expert.complete',done or deps)
