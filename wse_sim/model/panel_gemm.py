"""FP4 expert matmul with resident FP32 sums and a two-panel B buffer."""
import math

from .mapping import GROUPS, align, columns, expert_columns, packed
from .vector_cost import vector_workers


K_PANEL = 512
M_TILE = 32
N_TILE = 64
K_TILE = 128
BF16_CELLREG_BYTES = 256*1024


def panel_sizes(k_panel=K_PANEL, *, packed_rhs=False):
    return dict(a_tile=M_TILE*k_panel*2, b_pingpong=2*k_panel*N_TILE*2,
                fp32_chains=(3 if packed_rhs else 2)*M_TILE*N_TILE*4)

def compact_panel_fields(layout, *, packed_rhs=False):
    sizes = {key: field['bytes'] for key,field in layout['fields'].items()}
    panel = panel_sizes(packed_rhs=packed_rhs)
    sizes['gate_up_weight_unpack_pingpong_bf16'] = panel['b_pingpong']
    sizes['gate_up_partial_and_accumulator_fp32'] = panel['fp32_chains']
    fields,bank_bytes = {},0
    for key,size in sizes.items():
        fields[key] = dict(offset=bank_bytes,bytes=size)
        bank_bytes += align(size)
    return fields,bank_bytes

def decoded_panel_layout(layout, *, balanced=False, packed_rhs=False):
    """Alias unused whole-K scratch in the existing two-bank reservation."""
    _,bank_bytes = compact_panel_fields(layout,packed_rhs=packed_rhs)
    cache_start = 2*bank_bytes
    offsets = []
    for gate,down in zip(expert_columns(2304,balanced=balanced),columns(5120)):
        gate_bytes = align(5120*2*sum(width for _,_,width in gate))
        down_bytes = align(2304*2*sum(width for _,_,width in down))
        offsets.append({'expert.gate':cache_start,'expert.down':cache_start+gate_bytes,
                        'end':cache_start+gate_bytes+down_bytes})
    peak = max(x['end'] for x in offsets)
    if peak > layout['reserved_bytes']:
        raise ValueError('decoded expert panels exceed per-core staging reservation')
    return dict(bank_bytes=bank_bytes,cache_start=cache_start,peak_bytes=peak,offsets=offsets)


def early_panel_layout(attention, packed_row_bytes, *, balanced=False):
    """One M32 tile in the unused tail of Attention bank 0 on its expert cores."""
    width = max(sum(valid for _,valid,_ in lane) for lane in expert_columns(2304,balanced=balanced))
    output_width = max(sum(valid for _,valid,_ in lane) for lane in columns(5120))
    sizes = {
        'input_mxfp8': M_TILE * packed_row_bytes,
        'input_bf16': M_TILE * 5120 * 2,
        'gate_bf16': M_TILE * width * 2,
        'up_bf16': M_TILE * width * 2,
        'activation_bf16': M_TILE * 2304 * 2,
        'output_bf16': M_TILE * output_width * 2,
        **panel_sizes(),
    }
    base = attention['bank_required_bytes']
    fields, end = {}, base
    for name, size in sizes.items():
        fields[name] = dict(offset=end, bytes=size)
        end += align(size)
    if end > attention['bank_stride_bytes']:
        raise ValueError('early expert tile exceeds free Attention bank tail')
    return dict(base=base, end=end, fields=fields, bank_id=2, groups=list(range(1,7)))


class PanelGemmMixin:
    """Reuse a converted B panel across up to two independently ready M tiles."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        mode = self.h.get('expert_matmul','panel')
        if mode not in ('legacy','acc','panel'):
            raise ValueError('expert_matmul must be legacy, acc or panel')
        if self.routed_fp8 and (mode!='panel' or self.h.get('expert_mx_profile')):
            raise ValueError('expanded FP8 panels require the analytical panel path')
        self.reuse_expert_weights = mode=='panel'
        self.panel_stats = dict(m_tiles=0,pairs=0,packed_weight_bytes_saved=0,
                                unpack_work_saved=0,partial_write_avoided_bytes=0)
        self.panel_b_leases = {}
        self.panel_plans = {}
        self.panel_cache_layout = None
        self.draft_panel_layout = None
        if self.h.get('draft_panels'):
            # Draft stays on the original N64 shards. It uses these banks
            # before the first target return and never retains draft outputs
            # in the target return tail.
            if (self.h.get('warmup_iterations',1) or self.h.get('expert_mx_profile')
                    or mode!='panel' or not self.h.get('expert_decoded_panels')):
                raise ValueError('draft panels require a cold analytical panel run with decoded panels')
            self.draft_panel_layout = decoded_panel_layout(self.pipeline_layout)
        self.early_panel_layout = None
        self.early_index_panel_layout = None
        self.up_panel_cache = {}
        self.balance_expert_columns = self.h.get('expert_balanced_columns',False)
        self.expert_mx = self.h.get('expert_mx_profile')
        self.packed_expert_rhs = bool(self.expert_mx and self.expert_mx.get('operand_format')=='packed_e2m1_n8')
        if self.expert_mx:
            if self.balance_expert_columns and not self.packed_expert_rhs:
                raise ValueError('the native MX profile does not cover the balanced N16 tail')
            if mode!='panel' or not self.h.get('fp8_dispatch') or self.h['core_hz']!=self.expert_mx['clock_hz']:
                raise ValueError('expert MX requires panel GEMM, MXFP8 dispatch, and the native core clock')
            self.panel_stats.update(mx_cube_calls=0,mx_cast_tiles=0,mx_partial_write_bytes=0)
        if self.h.get('expert_decoded_panels', False):
            if mode != 'panel' or self.pipeline_policy != 'expert_streaming':
                raise ValueError('decoded panels require the streaming expert matmul')
            self.panel_cache_layout = decoded_panel_layout(
                self.pipeline_layout,balanced=self.balance_expert_columns,packed_rhs=self.packed_expert_rhs)
            self.panel_stats.update(cache_hits=0,cache_fills=0,cache_read_bytes=0,
                                    cache_write_bytes=0,cache_unpack_work_saved=0)
        if self.h.get('expert_up_panel_cache'):
            if self.panel_cache_layout is None:
                raise ValueError('up panel cache requires decoded expert panels')
            if not (self.h.get('moe_early_expert_index') or self.h.get('attention_selected_kv_cache')
                    or self.h.get('no_hbm')):
                self.allocate_up_panel_cache()

    def allocate_up_panel_cache(self):
        panel_bytes = K_PANEL*N_TILE*2
        partition = expert_columns(2304,balanced=self.balance_expert_columns)
        for row in self.memory['per_core']:
            group = row['group']
            if group is None or group == 7:
                continue
            core = row['core']
            lane = GROUPS[group].index(core)
            full_bytes = 5120 * 2 * sum(width for _,_,width in partition[lane])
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
        if not self.h.get('no_hbm'):
            self.memory['init_minimum_seconds'] = self.memory['per_card_sram_bytes']/self.h['hbm_Bps_per_card']

    def run(self, **layer_hooks):
        result = super().run(**layer_hooks)
        if self.draft_panel_layout is not None:
            result['draft_decoded_panel_layout'] = self.draft_panel_layout
        if self.routed_fp8:
            result['estimate_mode'] = ('fixed mapping analytical, synthetic balanced routing, '
                'routed experts MXFP4 to MXFP8, MXFP8 Cube with FP32 accumulation')
        result['expert_matmul'] = self.h.get('expert_matmul','panel')
        result['expert_panel_stats'] = dict(self.panel_stats)
        if self.panel_cache_layout is not None:
            result['expert_decoded_panel_layout'] = self.panel_cache_layout
        return result

    def _panel_event(self, card, core, op, unit, deps, ticks, *, nbytes=0, flops=0, **meta):
        s = self.s
        key = f'System/Cards/Card {card}/Die {core//34}/Core {core}/{unit}'
        if s.context.get('expert_early_tile'):
            meta['expert_buffer_bank'] = s.context['expert_early_bank']
            meta['expert_buffer_relative_offset'] = s.context['expert_buffer_relative_offset']
            if s.context.get('expert_buffer_region') == 'moe_early_index_expert_tile':
                meta['expert_buffer_region_base'] = self.early_index_panel_layout['region_by_core'][core]
        if s.context.get('routed_expert_region'):
            base = self.routed_expert_region['base_by_core'][core]
            meta['expert_buffer_region_base'] = base
            if 'decoded_panel_offset' in meta:
                meta['decoded_panel_sram_address'] = base+meta['decoded_panel_offset']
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

    def _cube_ticks(self, work, instructions=1, m=None, width=None):
        if self.h.get('pe_model')=='ssm' and m:
            from .core import panel_ticks
            return panel_ticks(m,width,instructions)
        dtype = 'fp8' if self.routed_fp8 else 'bf16'
        rate = self.h['cube_flops_per_s_per_core'][dtype] * self.h['cube_efficiency']
        return 640*instructions + math.ceil(work*66e9/rate)

    @property
    def routed_fp8(self):
        return self.h.get('routed_expert_fp8')

    def _operand_bytes(self, elements):
        if self.routed_fp8:
            assert elements%32 == 0
            return elements*33//32
        return elements*2

    def _partial_add_ticks(self,width):
        if self.h.get('ssm_vector_templates'):
            from .ssm_ops import execution_cycles
            return 40*execution_cycles('add',width//2)
        return 40*(19 if width==16 else 43)

    def _fp8_cast_workers(self, elements):
        cfg = self.routed_fp8
        tiles,tail = divmod(elements,cfg['convert_elements'])
        assert not tail
        pes = self.h['ssm_vector']['pes']
        ticks = cfg['convert_cycles']*66_000_000_000//self.h['core_hz']
        if self.h.get('ssm_vector_templates'):
            from .ssm_ops import execution_cycles
            ticks=40*execution_cycles('fp4_fp8',cfg['convert_elements']//32)
        return tuple(((tiles+pes-1-pe)//pes)*ticks for pe in range(pes))

    def _panel_gemm(self, card, op, key, tiles, decoded=None, *, weights_ready=None):
        s = self.s
        k,n = (2304,5120) if op=='expert.down' else (5120,2304)
        group = GROUPS[s.context['expert_group']]
        assert k % K_TILE == 0
        assert 1 <= len(tiles) <= 2
        result = [[] for _ in tiles]
        if not hasattr(self,'panel_acc_leases'):
            self.panel_acc_leases = {}
        mx = self.expert_mx if (op=='expert.up' or op=='expert.gate' and self.h.get('expert_mx_ops')=='gate-up') else None
        if self.packed_expert_rhs and s.context.get('expert_early_tile'):
            # The early bank keeps its existing BF16 activation layout.
            mx = None
        packed_rhs = bool(mx and self.packed_expert_rhs)
        short_projection = (self.h.get('nohbm_expert_down_m16_tail') if op=='expert.down'
                            else self.h.get('expert_bf16_m16_tail'))
        compact_m = tuple(16 if short_projection and not mx
                          and not s.context.get('expert_early_tile') and rows<=16 else M_TILE
                          for _,rows,_ in tiles)
        short = compact_m.count(16)
        if short:
            dtype = 'fp8' if self.routed_fp8 else 'bf16'
            self.panel_stats[dtype+'_m16_tail_tiles'] = self.panel_stats.get(dtype+'_m16_tail_tiles',0)+short
            self.panel_stats[dtype+'_tail_padded_flops_saved'] = (
                self.panel_stats.get(dtype+'_tail_padded_flops_saved',0)+short*2*16*k*n)
        cell_acc = packed_rhs and mx['accumulator']=='cube_cell_fp32'
        weights = panel_sizes(packed_rhs=packed_rhs)
        read_ahead = (self.h.get('nohbm_expert_a_prefetch')
                      or self.h.get('target_expert_a_prefetch') and s.context.get('layer_id',0)<40)
        a_prefetch = (read_ahead and not mx and not short
                      and len(tiles)==1 and not s.context.get('expert_early_tile'))
        # A single M32 tile owns both existing FP32 chains. Alternate
        # columns so the next Cube can start while Vec drains its predecessor.
        overlap = bool(a_prefetch and self.routed_fp8 and self.h.get('expert_overlap_cast'))
        # Odd K-panel counts (Down has five) must carry the ping-pong
        # phase across N columns. Never reuse a live operand slot.
        rotate = bool(self.routed_fp8 and self.h.get('expert_rotate_panels'))
        if overlap:
            assert 2*M_TILE*N_TILE*4 <= weights['fp32_chains']
        if a_prefetch:
            # Two A panels, the existing two B panels and FP32 scratch.
            assert 2*weights['a_tile']+weights['b_pingpong']+weights['fp32_chains'] <= BF16_CELLREG_BYTES
        fields = self.pipeline_layout['fields']
        assert weights['b_pingpong'] <= fields['gate_up_weight_unpack_pingpong_bf16']['bytes']
        assert weights['fp32_chains'] <= fields['gate_up_partial_and_accumulator_fp32']['bytes']
        if short:
            if getattr(self,'routed_expert_region',None):
                fields = self.routed_expert_region['fields']
            elif self.panel_cache_layout is not None:
                fields,_ = compact_panel_fields(self.pipeline_layout)
            scratch = fields['gate_up_partial_and_accumulator_fp32']
        self.panel_stats['m_tiles'] += len(tiles)
        self.panel_stats['pairs'] += len(tiles) == 2
        draft = self.draft_panel_layout is not None and s.context.get('layer_id',0)>=40
        cache_layout = self.draft_panel_layout if draft else self.panel_cache_layout
        partition = expert_columns(n,len(group),balanced=self.balance_expert_columns and not draft)
        if s.native is not None and not mx and not s.tracing_card(card):
            from .panel_costs import panel_plan
            rows = tuple(row for _,row,_ in tiles)
            plan_key = (op,group,rows,compact_m,draft)
            plan = self.panel_plans.get(plan_key)
            if plan is None:
                plan = panel_plan(self,op,group,partition,k,rows,compact_m,scratch if short else None,cache_layout)
                self.panel_plans[plan_key] = plan
            return s.native.panels(self,card,group,op,tiles,decoded,weights_ready,plan,bool(a_prefetch),overlap,rotate)
        for lane,(core,n_tiles) in enumerate(zip(group,partition)):
            if not n_tiles:
                continue
            if mx and not packed_rhs:
                assert all(valid==width==64 for _,valid,width in n_tiles)
                n_tiles = [(col+half,32,32) for col,_,_ in n_tiles for half in (0,32)]
            prefix = (card, core, tiles[0][0])
            b_free = self.panel_b_leases.setdefault(prefix, [None, None])
            # A staging slot and one internal FP32 output chain per live M tile.
            chain = []
            for bank,_,dep in tiles:
                last = self.panel_acc_leases.get((card,core,bank))
                chain.append(s.join(op+'.acc_acquire',[dep,last]) if last is not None else dep)
            a_ready = chain[0]
            a_free = [None,None] if a_prefetch else None
            local_width = 0
            pending_write = None
            phase = 0
            for col, valid, width in n_tiles:
                assert width <= N_TILE
                partial = M_TILE*width*4
                if mx and not cell_acc:
                    # One partial and two accumulator slots per activation bank.
                    assert 3*partial <= weights['fp32_chains']
                timing = mx['widths'][str(width)] if packed_rhs else None
                if packed_rhs:
                    mx_cube_ticks = 40*timing['cube_cycles']
                    if cell_acc:
                        # One A tile per active M, two packed B slots, and two
                        # FP32 C tiles per active M. All fit on one PE.
                        footprint = (len(tiles)*(M_TILE*K_PANEL*33//32+2*partial)
                                     +2*packed(K_PANEL,width,'fp4'))
                        assert footprint<=mx['cellreg_bytes_per_pe']
                        self.panel_stats['mx_cellreg_peak_bytes'] = max(
                            self.panel_stats.get('mx_cellreg_peak_bytes',0),footprint)
                    else:
                        vec_cycles = timing['vec_add_cycles']
                elif mx:
                    mx_cube_ticks = 40*mx['mx_cube_cycles']
                    vec_cycles = mx['vec_add_fp32_cycles']
                for step, start in enumerate(range(0, k, K_PANEL)):
                    span = min(K_PANEL,k-start)
                    b_slot = (phase + step) % 2
                    waits = [tiles[0][2] if weights_ready is None else weights_ready]
                    if b_free[b_slot] is not None:
                        waits.append(b_free[b_slot])
                    bp = packed(span,width,'fp4')
                    meta = dict(weight_tensor=key, n_offset=col, n_valid=valid, n_size=width, k_offset=start,
                                k_size=span, panel_buffer=b_slot, shared_m_tiles=len(tiles))
                    unpack_work = 0 if packed_rhs else (1 if mx or self.routed_fp8 else 4)*span*width
                    b_bytes = bp if packed_rhs else (span*width*33//32 if mx else self._operand_bytes(span*width))
                    cache_key = (op,core,col,start)
                    element_offset = local_width*k+start*width
                    cache_offset = element_offset*33//32 if mx else self._operand_bytes(element_offset)
                    if self.routed_fp8:
                        meta.update(lhs_dtype='e4m3+e8m0',rhs_dtype='e4m3+e8m0',
                                    accumulator_dtype='fp32',scale_block_elements=32)
                    if packed_rhs:
                        assert (M_TILE,width,span)==tuple(timing['shape'])
                        assert 2*bp <= weights['b_pingpong']
                        meta.update(rhs_dtype='e2m1+e8m0',rhs_layout='packed_n8',
                                    lhs_dtype='e4m3+e8m0',accumulator_dtype='fp32')
                    elif mx:
                        assert span==K_PANEL and (M_TILE,width,span)==tuple(mx['tile_shape'])
                        meta.update(rhs_dtype='e4m3+e8m0',lhs_dtype='e4m3+e8m0',accumulator_dtype='fp32')
                    if not packed_rhs and op=='expert.up':
                        layout = self.up_panel_cache.get(core)
                        if layout and decoded is not None and cache_offset+b_bytes<=layout['bytes']:
                            meta['decoded_panel_sram_address'] = layout['base']+cache_offset
                    elif not packed_rhs and decoded is not None:
                        layout = cache_layout['offsets'][lane]
                        offset = layout[op]+cache_offset
                        assert offset+b_bytes <= layout['end']
                        meta['decoded_panel_offset'] = offset
                    cacheable = 'decoded_panel_offset' in meta or 'decoded_panel_sram_address' in meta
                    cached = decoded.get(cache_key) if cacheable else None
                    if cached is None:
                        br = self._panel_event(card,core,op+'.panel_packed_read','SRAM',waits,
                                               self.h['sram_first_ticks']+self._memory_ticks(bp),nbytes=bp,**meta)
                        if packed_rhs:
                            conv = br
                        elif self.routed_fp8:
                            workers = self._fp8_cast_workers(unpack_work)
                            conv = self._panel_event(card,core,op+'.fp4_to_fp8','Vec',[br],max(workers),
                                                     flops=unpack_work,vec_worker_ticks=workers,**meta)
                        elif mx:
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
                    if packed_rhs:
                        # Post-response fill. The SRAM service was charged by br.
                        b = self._panel_event(card,core,op+'.packed_b_fill','MEM',[conv],
                                              40*timing['b_fill_cycles'],nbytes=bp,**meta)
                    else:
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
                    if mx and cached is None and not packed_rhs:
                        b = self._panel_event(card,core,op+'.mx_panel_b_load','SRAM',[b],
                                              self.h['sram_first_ticks']+self._memory_ticks(b_bytes),nbytes=b_bytes,**meta)
                    for i,(bank,rows,_) in enumerate(tiles):
                        m = compact_m[i]
                        tile_meta = dict(meta,physical_m_rows=m) if m!=M_TILE else meta
                        a_bytes = m*span*33//32 if mx else self._operand_bytes(m*span)
                        a_waits = [chain[i]]
                        if a_free is not None:
                            a_waits = [a_ready,a_free[b_slot]]
                            tile_meta = dict(tile_meta,activation_panel_slot=b_slot)
                        ar = self._panel_event(card,core,op+'.panel_a_read','SRAM',a_waits,
                                               self.h['sram_first_ticks']+self._memory_ticks(a_bytes),
                                               nbytes=a_bytes,expert_buffer_bank=bank,**tile_meta)
                        if packed_rhs:
                            ar = self._panel_event(card,core,op+'.packed_a_fill','MEM',[ar],
                                                   40*timing['a_fill_cycles'],nbytes=a_bytes,
                                                   expert_buffer_bank=bank,**meta)
                        work = 2*m*span*width
                        ticks = mx_cube_ticks if mx else self._cube_ticks(work,span//K_TILE,m,width)
                        if cell_acc and step:
                            ticks = 40*timing['cube_accumulate_cycles']
                        # Only the operand read may bypass the last accumulate
                        # or column writeback. Gap filling can reorder Cube events.
                        cube_waits = [ar,b,chain[i]] if a_free is not None else [ar,b]
                        cube = self._panel_event(card,core,op+'.panel_accumulate','Cube',cube_waits,
                                                 ticks,flops=work,
                                                 expert_buffer_bank=bank,**tile_meta)
                        if a_free is not None:
                            a_free[b_slot] = cube
                        chain[i] = cube
                        used.append(cube)
                        if mx:
                            self.panel_stats['mx_cube_calls'] += 1
                        if mx and not cell_acc:
                            chain[i] = self._mx_sum_panel(card,core,op,bank,cube,step,partial,vec_cycles,meta)
                        elif m==16:
                            assert width in (16,64) and 3*m*width*4<=scratch['bytes']
                            chain[i] = self._short_tail_sum(
                                card,core,op,bank,cube,step,width,scratch['offset'],tile_meta)
                    b_free[b_slot] = max(used,key=lambda d:d.end)
                if not mx:
                    self.panel_stats['partial_write_avoided_bytes'] += (k//K_TILE)*M_TILE*width*4*(len(tiles)-short)
                if rotate:
                    phase ^= (step + 1) % 2
                local_width += width
                for i,(bank,rows,_) in enumerate(tiles):
                    elems = rows*valid
                    if cell_acc:
                        # The final FP32 tile crosses the local writeback path once.
                        chain[i] = self._panel_event(card,core,op+'.mx_final_read','MEM',[chain[i]],
                                                     40+self._memory_ticks(partial),
                                                     nbytes=partial,expert_buffer_bank=bank,n_offset=col)
                    elif mx:
                        chain[i] = self._panel_event(card,core,op+'.mx_final_read','SRAM',[chain[i]],
                                                     self.h['sram_first_ticks']+self._memory_ticks(partial),
                                                     nbytes=partial,expert_buffer_bank=bank,n_offset=col)
                    elif compact_m[i]==16:
                        final_bytes = 16*width*4
                        chain[i] = self._panel_event(card,core,op+'.m16_final_read','SRAM',[chain[i]],
                                                     self.h['sram_first_ticks']+self._memory_ticks(final_bytes),
                                                     nbytes=final_bytes,expert_buffer_bank=bank,n_offset=col,
                                                     accumulator_offset_in_bank=(scratch['offset']
                                                         +((k-1)//K_PANEL%2)*final_bytes))
                    workers = vector_workers(self.h,'cast',elems) if 'ssm_vector' in self.h else ()
                    clear = self._panel_event(card,core,op+'.output_cast','Vec',[chain[i]],
                                              max(workers) if workers else self._vec_ticks(elems),
                                              flops=elems,vec_worker_ticks=workers,
                                              expert_buffer_bank=bank,n_offset=col)
                    write = self._panel_event(card,core,op+'.output_write','MEM',[clear],
                                                 40+self._memory_ticks(elems*2),nbytes=elems*2,
                                                 expert_buffer_bank=bank,n_offset=col)
                    if overlap:
                        # Retain the entire write lease until its slot is reused
                        # two columns later. Always preserve Cube issue order.
                        if pending_write is not None and pending_write.end > chain[i].end:
                            chain[i] = pending_write
                        pending_write = write
                    else:
                        chain[i] = write
            if overlap and pending_write.end > chain[0].end:
                chain[0] = pending_write
            for i,done in enumerate(chain):
                self.panel_acc_leases[card,core,tiles[i][0]] = done
                result[i].append(done)
        return [s.join(op+'.resident_acc_complete',done) for done in result]

    def _short_tail_sum(self, card, core, op, bank, cube, step, width, offset, meta):
        # The M16 path uses an explicit FP32 TADD between K panels.
        # Two alternating sums and one partial fit in each bank.
        size = 16*width*4
        fields = dict(meta,expert_buffer_bank=bank)
        target = offset+(step%2)*size
        prior = offset+((step-1)%2)*size
        temporary = offset+2*size if step else target
        emit = self._panel_event(card,core,op+'.m16_partial_writeback','MEM',[cube],40,**fields)
        partial = self._panel_event(card,core,op+'.m16_partial_write','SRAM',[emit],
                                    self.h['sram_first_ticks']+self._memory_ticks(size),
                                    nbytes=size,accumulator_offset_in_bank=temporary,**fields)
        if not step:
            return partial
        read = self._panel_event(card,core,op+'.m16_acc_read','SRAM',[partial],
                                 self.h['sram_first_ticks']+self._memory_ticks(2*size),
                                 nbytes=2*size,accumulator_input_offsets_in_bank=(prior,temporary),**fields)
        update = self._panel_event(card,core,op+'.m16_acc_add','Vec',[read],self._partial_add_ticks(width),
                                   flops=size//4,**fields)
        emit = self._panel_event(card,core,op+'.m16_acc_writeback','MEM',[update],40,**fields)
        return self._panel_event(card,core,op+'.m16_acc_write','SRAM',[emit],
                                 self.h['sram_first_ticks']+self._memory_ticks(size),
                                 nbytes=size,accumulator_offset_in_bank=target,**fields)

    def _mx_sum_panel(self, card, core, op, bank, cube, panel, size, vec_cycles, meta):
        info=dict(meta,expert_buffer_bank=bank)
        partial = self._panel_event(card,core,op+'.mx_partial_write','MEM',[cube],
                                    40+self._memory_ticks(size),nbytes=size,**info)
        self.panel_stats['mx_partial_write_bytes'] += size
        if panel==0:
            return partial
        operands = self._panel_event(card,core,op+'.mx_acc_read','SRAM',[partial],
                                     self.h['sram_first_ticks']+self._memory_ticks(2*size),nbytes=2*size,**info)
        add = self._panel_event(card,core,op+'.mx_acc_add','Vec',[operands],
                                40*vec_cycles,flops=size//4,**info)
        self.panel_stats['mx_partial_write_bytes'] += size
        return self._panel_event(card,core,op+'.mx_acc_write','MEM',[add],
                                 40+self._memory_ticks(size),nbytes=size,**info)

    def expert(self, card, slot, count, deps, layer, shared=False, input_jobs=None, tile_outputs=None,
               *, yield_waves=False):
        legacy_draft = layer>=40 and not self.h.get('draft_panels')
        if shared or legacy_draft or input_jobs is None or self.h.get('expert_matmul','panel')=='legacy':
            if yield_waves:
                raise ValueError('expert wave scheduling requires routed target panels')
            return super().expert(card,slot,count,deps,layer,shared,input_jobs,tile_outputs)
        if layer>=40:
            # Draft receives owner-ordered BF16 rows. The two normal banks and
            # decoded panels are leased only after all Attention banks drain.
            assert self.fp8_spools is None and not self.expert_mx
            assert sum(job['rows'] for job in input_jobs)==count
            self.panel_stats['draft_rows'] = self.panel_stats.get('draft_rows',0)+count
        waves = self._expert_panel_waves(card,slot,deps,layer,input_jobs,tile_outputs)
        if yield_waves:
            return waves
        try:
            while True:
                next(waves)
        except StopIteration as stop:
            return stop.value

    def _expert_panel_compute(self, card, slot, layer, wave, decoded, *, weights_ready=None, input_free=None):
        key = f'{layer}.slot{slot}'
        # Only the separately allocated up cache is free while Attention
        # owns both banks. Gate and down still use the temporary early tile.
        early_up = self.s.context.get('expert_early_tile') and self.h.get('early_up_reuse')
        if (self.packed_expert_rhs and self.expert_mx.get('gate_up_shared_a')
                and not self.s.context.get('expert_early_tile')):
            gate, up = self._shared_a_gate_up(card,slot,key,wave,weights_ready)
        else:
            gate = self._panel_gemm(card,'expert.gate',key+'.gate',wave,None if early_up else decoded,weights_ready=weights_ready)
            up = self._panel_gemm(card,'expert.up',key+'.up',wave,
                                  decoded if self.up_panel_cache else None,weights_ready=weights_ready)
        inputs = []
        cores = GROUPS[slot]
        for (bank,rows,_),g,u in zip(wave,gate,up):
            if self.h.get('nohbm_expert_activation_multicast'):
                act = self.multicast_expert_activation(card,slot,bank,rows,[g,u])
            else:
                act = self.stage(card,'expert.swiglu',[g,u],rows*2304*18,rows*2304*8,cores=cores)
                act = self.collective(card,act,rows*2304*2,'expert.local_intermediate',cores)
            if input_free is not None:
                # SwiGLU and the activation exchange have finished reading the
                # gate/up fields. Down reads a disjoint activation field.
                input_free[bank] = act
            inputs.append((bank,rows,act))
        return self._panel_gemm(card,'expert.down',key+'.down',inputs,None if early_up else decoded,weights_ready=weights_ready)

    def multicast_expert_activation(self, card, slot, bank, rows, deps):
        """Distribute the real column ownership of each gated activation."""
        cores = GROUPS[slot]
        draft = self.draft_panel_layout is not None and self.s.context.get('layer_id',0)>=40
        columns_by_core = expert_columns(2304,balanced=self.balance_expert_columns and not draft)
        widths = [sum(valid for _,valid,_ in spans) for spans in columns_by_core]
        payloads = [rows*width*2 for width in widths]
        s = self.s
        if s.context.get('expert_early_tile'):
            layout = (self.early_index_panel_layout
                      if s.context.get('expert_buffer_region')=='moe_early_index_expert_tile'
                      else self.early_panel_layout)
            relative = s.context['expert_buffer_relative_offset']-layout['base']
            bases = layout.get('region_by_core',{})
            result = layout['fields']['activation_bf16']
        elif s.context.get('routed_expert_region'):
            layout = self.routed_expert_region
            relative = bank*layout['bank_stride_bytes']
            bases = layout['base_by_core']
            result = layout['fields']['activation_bf16']
        else:
            fields,_ = compact_panel_fields(self.pipeline_layout)
            relative = bank*self.panel_cache_layout['bank_bytes']
            bases = {}
            result = fields['activation_bf16']
        assert rows*2304*2 <= result['bytes']
        offsets = {core:bases.get(core,0)+relative+result['offset'] for core in cores}
        # Each core writes its compact shard at the start of the input field.
        # The copy reads all shards before writing any full replica.
        meta = dict(expert_buffer_bank=bank,physical_slot=slot,
                    staging_output_offsets=offsets,output_columns_by_lane=columns_by_core)
        act = self.stage(card,'expert.swiglu',deps,0,0,cores=cores,
                         per_core=[(rows*width*18,rows*width*8) for width in widths],
                         outputs=payloads,**meta)
        if self.routed_fp8:
            # Balanced lanes own 144 consecutive columns. Each even lane sends
            # its last 16 BF16 values to the next lane for a complete MX block.
            # The original N64 draft shards already own whole blocks.
            if not draft and self.balance_expert_columns:
                assert widths == [144]*16
                moves = [(cores[i],cores[i+1],rows*16*2) for i in range(0,16,2)]
                act = self.backing.copy(card,moves,[act],'expert.swiglu_boundary',
                    'expert_boundary',expert_buffer_bank=bank,physical_slot=slot,
                    source_offsets={c:offsets[c]+rows*128*2 for c in cores[::2]},
                    destination_offsets={c:offsets[c]+rows*144*2 for c in cores[1::2]})
                widths = [128,160]*8
                columns_by_core = [[(i//2*288+(128 if i%2 else 0),width,width)]
                                   for i,width in enumerate(widths)]
            assert all(width%32==0 for width in widths) and sum(widths)==2304
            payloads = [self._operand_bytes(rows*width) for width in widths]
            # Read the compact BF16 shards before reusing their storage.
            ops = self.routed_fp8['quant_ops_per_element']
            act = self.stage(card,'expert.swiglu_mxfp8_pack',[act],0,0,cores=cores,
                per_core=[(rows*width*ops,rows*width*2) for width in widths],
                outputs=payloads,staging_input_offsets=offsets,staging_output_offsets=offsets,
                output_columns_by_lane=columns_by_core,expert_buffer_bank=bank,
                storage_dtype='e4m3+e8m0',scale_block_elements=32)
        moves = [(src,dst,size) for src,size in zip(cores,payloads,strict=True) for dst in cores]
        row_columns = tuple(zip(cores,columns_by_core,strict=True))
        visible = self.backing.copy(
            card,moves,[act],'expert.local_intermediate_multicast','expert_activation',
            multicast=True,copy_local=True,expert_buffer_bank=bank,physical_slot=slot,
            source_offsets=offsets,destination_offsets=offsets,
            output_columns_by_source=row_columns)
        if self.routed_fp8 and rows<M_TILE:
            return self._pad_mxfp8(card,cores,rows,2304,visible,bank,offsets,'expert.down')
        return visible

    def _pad_mxfp8(self,card,cores,rows,width,visible,bank,offsets,op):
        physical = 16 if rows<=16 and self.h.get(
            'nohbm_expert_down_m16_tail' if width==2304 else 'expert_bf16_m16_tail') else M_TILE
        if physical==rows:
            return visible
        tail = self._operand_bytes((physical-rows)*width)
        return self.s.join(op+'.padded',[
            self._panel_event(card,core,op+'.mxfp8_zero_pad','MEM',[visible],
                40+self._memory_ticks(tail),nbytes=tail,expert_buffer_bank=bank,
                staging_offset_bytes=offsets[core]+self._operand_bytes(rows*width))
            for core in cores])

    def _shared_a_gate_up(self, card, slot, key, wave, weights_ready):
        """Two independent FP32 chains consume one activation tile per K panel."""
        s = self.s
        ops = ('expert.gate','expert.up')
        result = {op:[[] for _ in wave] for op in ops}
        assert 1<=len(wave)<=2
        if not hasattr(self,'panel_acc_leases'):
            self.panel_acc_leases = {}
        self.panel_stats['m_tiles'] += 2*len(wave)
        self.panel_stats['pairs'] += 2*(len(wave)==2)
        for core, slices in zip(GROUPS[slot],expert_columns(2304,balanced=self.balance_expert_columns)):
            previous = [s.join('expert.gate_up.acquire',[dep,self.panel_acc_leases.get((card,core,bank))])
                        for bank,_,dep in wave]
            buffers = self.panel_b_leases.setdefault((card,core,wave[0][0]),[None,None])
            for col,valid,width in slices:
                timing = self.expert_mx['widths'][str(width)]
                assert (M_TILE,width,K_PANEL)==tuple(timing['shape'])
                ab, bb, cb = packed(M_TILE,K_PANEL,'fp8'), packed(K_PANEL,width,'fp4'), M_TILE*width*4
                # Two B slots per projection and two C tiles per M/projection.
                footprint = len(wave)*(ab+4*cb)+4*bb
                assert footprint<=self.expert_mx['cellreg_bytes_per_pe']
                assert 4*bb<=panel_sizes()['b_pingpong']
                self.panel_stats['mx_cellreg_peak_bytes'] = max(self.panel_stats.get('mx_cellreg_peak_bytes',0),footprint)
                chain = {op:previous.copy() for op in ops}
                for step,start in enumerate(range(0,5120,K_PANEL)):
                    b_slot = step % len(buffers)
                    b_deps = [weights_ready or wave[0][2],buffers[b_slot]]
                    meta = dict(n_offset=col,n_valid=valid,n_size=width,k_offset=start,k_size=K_PANEL,
                                panel_buffer=b_slot,shared_m_tiles=len(wave),shared_gate_up_a=True,
                                lhs_dtype='e4m3+e8m0',rhs_dtype='e2m1+e8m0',
                                rhs_layout='packed_n8',accumulator_dtype='fp32')
                    operands = {}
                    for op in ops:
                        info = dict(meta,weight_tensor=f'{key}.{op.split(".")[-1]}')
                        read = self._panel_event(card,core,op+'.panel_packed_read','SRAM',b_deps,
                                                 self.h['sram_first_ticks']+self._memory_ticks(bb),
                                                 nbytes=bb,**info)
                        operands[op] = self._panel_event(card,core,op+'.packed_b_fill','MEM',[read],
                                                         40*timing['b_fill_cycles'],nbytes=bb,**info)
                    ticks = 40*timing['cube_accumulate_cycles' if step else 'cube_cycles']
                    for index,(bank,_,_) in enumerate(wave):
                        a_deps = [chain[op][index] for op in ops]
                        read = self._panel_event(card,core,'expert.gate_up.panel_a_read','SRAM',a_deps,
                                                 self.h['sram_first_ticks']+self._memory_ticks(ab),
                                                 nbytes=ab,expert_buffer_bank=bank,**meta)
                        a = self._panel_event(card,core,'expert.gate_up.packed_a_fill','MEM',[read],
                                              40*timing['a_fill_cycles'],nbytes=ab,expert_buffer_bank=bank,**meta)
                        for op in ops:
                            chain[op][index] = self._panel_event(
                                card,core,op+'.panel_accumulate','Cube',[a,operands[op],chain[op][index]],
                                ticks,flops=2*M_TILE*K_PANEL*width,expert_buffer_bank=bank,**meta)
                    buffers[b_slot] = max((done for part in chain.values() for done in part),key=lambda d:d.end)
                    self.panel_stats['mx_cube_calls'] += 2*len(wave)
                    self.panel_stats['packed_weight_bytes_saved'] += 2*bb*(len(wave)-1)
                    self.panel_stats['mx_shared_a_bytes_saved'] = self.panel_stats.get('mx_shared_a_bytes_saved',0)+ab*len(wave)
                for index,(bank,rows,_) in enumerate(wave):
                    ends = []
                    for op in ops:
                        info = dict(expert_buffer_bank=bank,n_offset=col,shared_gate_up_a=True)
                        read = self._panel_event(card,core,op+'.mx_final_read','MEM',[chain[op][index]],
                                                 40+self._memory_ticks(cb),nbytes=cb,**info)
                        elems = rows*valid
                        workers = vector_workers(self.h,'cast',elems)
                        cast = self._panel_event(card,core,op+'.output_cast','Vec',[read],max(workers),
                                                 flops=elems,vec_worker_ticks=workers,**info)
                        done = self._panel_event(card,core,op+'.output_write','MEM',[cast],
                                                 40+self._memory_ticks(elems*2),nbytes=elems*2,**info)
                        result[op][index].append(done)
                        ends.append(done)
                    previous[index] = s.join('expert.gate_up.next_columns',ends)
            for (bank,_,_),done in zip(wave,previous):
                self.panel_acc_leases[card,core,bank] = done
        return tuple([s.join(op+'.resident_acc_complete',done) for done in result[op]] for op in ops)

    def _expert_panel_waves(self, card, slot, deps, layer, input_jobs, tile_outputs):
        s = self.s
        cores = GROUPS[slot]
        initial = s.join('expert.inputs_ready',deps)
        banks = self.expert_banks.setdefault((card,slot),[None,None])
        done = []
        tile = 0
        separate = getattr(self,'routed_expert_region',None) if layer<40 else None
        prefetch_weights = self.h.get('expert_prefetch_panel_weights',False)
        # Immutable for this expert's invocation only. The next layer can
        # reuse the same address range after the existing bank release.
        decoded = {} if self.panel_cache_layout is not None and len(input_jobs)>2 else None
        isolated = self.early_index_panel_layout
        double = isolated is not None and 'bank_stride_bytes' in isolated and slot in isolated['groups']
        early = isolated if double or layer in self.m['index_source_layers'] else self.early_panel_layout
        if layer<40 and not separate and early and slot in early['groups'] and input_jobs and input_jobs[0]['rows']==M_TILE:
            # The shallow slot can alias scratch from the previous layer.
            # Also wait for every receive covering this M32 tile.
            acquire = self.early_panel_ready[card]
            release = self.wave_bank_release[card]
            previous_owners = [d for d in (*banks,acquire) if d is not None]
            for index,job in enumerate(input_jobs[:1+double]):
                incoming = [*job['deps'],*previous_owners]
                ready = max(d.end for d in incoming)
                if acquire is None or release is None or ready>=release.end or job['rows']!=M_TILE:
                    break
                yield ready
                bank = early['bank_id']+index
                shift = index*early.get('bank_stride_bytes',0)
                offset = early['base']+shift
                s.context.update(expert_group=slot,expert_early_tile=True,expert_early_bank=bank,
                                 expert_buffer_relative_offset=offset)
                if early is isolated:
                    s.context['expert_buffer_region'] = 'moe_early_index_expert_tile'
                placement = dict(input_row_offset=index*M_TILE,input_rows=M_TILE,expert_buffer_bank=bank,
                                 expert_buffer_relative_offset=offset,
                                 packed_input_offset=shift+early['fields']['input_mxfp8']['offset'],
                                 bf16_input_offset=shift+early['fields']['input_bf16']['offset'])
                token = self.expert_input(card,slot,M_TILE,incoming,False,**placement)
                weights_ready = s.join('expert.weight_buffers_ready',incoming) if prefetch_weights else None
                warm = decoded if self.h.get('early_up_reuse') else None
                output, = self._expert_panel_compute(card,slot,layer,[(bank,M_TILE,token)],warm,
                                                     weights_ready=weights_ready)
                if warm is not None:
                    assert all(key[0]=='expert.up' for key in warm)
                    self.panel_stats['early_up_tiles'] = self.panel_stats.get('early_up_tiles',0)+1
                done.append(self.expert_output(card,slot,M_TILE,output,output_row_offset=index*M_TILE))
                banks[index] = done[-1]
                if tile_outputs is not None:
                    tile_outputs.append(done[-1])
                initial = s.join('expert.early_tail_release',[initial,done[-1]])
                stats = self.pipeline_stats
                stats['tiles'] += 1
                stats['max_inflight_tiles'] = max(stats['max_inflight_tiles'],1)
                stats['early_tail_tiles'] += 1
                stats['early_tail_inputs_before_attention_release'] += token.end < release.end
                stats['early_tail_outputs_before_attention_release'] += done[-1].end < release.end
                if index:
                    stats['second_early_expert_tiles'] += 1
                if early is isolated and layer in self.m['index_source_layers']:
                    stats['early_index_tiles'] += 1
                    stats['early_index_inputs_before_release'] += token.end < release.end
                s.context.pop('expert_early_tile')
                s.context.pop('expert_early_bank')
                s.context.pop('expert_buffer_relative_offset')
                s.context.pop('expert_buffer_region',None)
                s.context.pop('expert_group')
                tile = index+1
        reuse = self.reuse_expert_weights
        pair_wait = self.h.get('expert_pair_wait_ticks',0)
        stream_inputs = self.h.get('stream_expert_inputs') and layer<40
        input_free = [None,None] if stream_inputs else None
        if stream_inputs:
            if not (self.h.get('no_hbm') and self.fp8_spools is not None and self.panel_cache_layout
                    and self.h.get('moe_receiver_append') and not self.expert_mx and not separate):
                raise ValueError('input streaming requires fixed activation banks and ordered FP8 inboxes')
            from .dataflow import BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW
            fields,stride = compact_panel_fields(self.pipeline_layout)
            assert stride==self.panel_cache_layout['bank_bytes']
            assert fields['gate_fp32']['bytes'] >= M_TILE*MXFP8_HIDDEN_ROW
            assert fields['input_bf16']['bytes'] >= M_TILE*BF16_HIDDEN_ROW
        elif separate:
            fields,stride = separate['fields'],separate['bank_stride_bytes']

        def input_deps(index):
            old = banks[index%2]
            return [initial,*input_jobs[index]['deps'],*([old] if old is not None else [])]

        while tile < len(input_jobs):
            yield max(d.end for d in input_deps(tile))
            s.context['expert_group'] = slot
            if separate:
                s.context['routed_expert_region'] = True
            # Weight tiles already reside on these cores. Start their two B
            # buffers after the bank/dispatch claim while A is loaded/decoded.
            # Cube still waits for both operands and each B slot's last reader.
            weights_ready = s.join('expert.weight_buffers_ready',input_deps(tile)) if prefetch_weights else None
            wave = []
            for index in (tile,tile+1):
                if index >= len(input_jobs):
                    break
                waits = input_deps(index)
                ready = max(d.end for d in waits)
                if wave:
                    delay = max(0,ready-wave[0][2].end)
                    # Keep the first result on its normal path. The bounded
                    # wait only trades latency for a repeat weight stream on
                    # subsequent full-size pairs.
                    limit = pair_wait if tile and wave[0][1]==input_jobs[index]['rows']==M_TILE else 0
                    if not reuse or delay > limit:
                        break
                    if delay:
                        stats = self.panel_stats
                        stats['waited_full_pairs'] = stats.get('waited_full_pairs',0)+1
                        stats['pair_wait_ticks'] = stats.get('pair_wait_ticks',0)+delay
                        stats['max_pair_wait_ticks'] = max(stats.get('max_pair_wait_ticks',0),delay)
                bank = index%2
                rows = input_jobs[index]['rows']
                active = sum(x is not None and x.end>ready for x in banks)
                assert banks[bank] is None or banks[bank].end<=ready
                self.pipeline_stats['tiles'] += 1
                self.pipeline_stats['reuses'] += banks[bank] is not None
                self.pipeline_stats['max_inflight_tiles'] = max(self.pipeline_stats['max_inflight_tiles'], 2 if active or wave else 1)
                self.pipeline_stats['overlapping_tile_starts'] += bool(active or wave)
                placement = dict(input_row_offset=index*M_TILE,input_rows=rows)
                if separate or stream_inputs:
                    base = bank*stride
                    placement.update(expert_buffer_bank=bank,
                                     packed_input_offset=base+fields['gate_fp32']['offset'],
                                     bf16_input_offset=base+fields['input_bf16']['offset'])
                if self.routed_fp8 and layer>=40:
                    # Receive draft BF16 into the idle down scratch. Use
                    # the input field for packed A until up completes.
                    draft_fields,draft_stride = compact_panel_fields(self.pipeline_layout)
                    placement.update(expert_buffer_bank=bank,
                        packed_input_offset=bank*draft_stride+draft_fields['input_bf16']['offset'],
                        bf16_input_offset=bank*draft_stride+draft_fields['down_accumulator_fp32']['offset'])
                if self.expert_mx:
                    placement.update(retain_mxfp8=True,expert_buffer_bank=bank)
                if 'physical_input_ranges' in input_jobs[index]:
                    placement['input_ranges'] = input_jobs[index]['physical_input_ranges']
                if stream_inputs and input_free[bank] is not None:
                    # Only the inbox copy and conversion may start early.
                    # Hold all compute and its weight buffers until bank drain.
                    prior = input_free[bank]
                    assert prior.end <= banks[bank].end
                    incoming = [initial,prior,*input_jobs[index]['deps']]
                    if self.h.get('expert_unpack_rows'):
                        placement['unpack_rows'] = self.h['expert_unpack_rows']
                    data = self.expert_input(card,slot,rows,incoming,False,**placement)
                    stats = self.panel_stats
                    stats['input_lookaheads'] = stats.get('input_lookaheads',0)+1
                    stats['inputs_before_output'] = stats.get('inputs_before_output',0)+(data.end<banks[bank].end)
                    token = s.join('expert.input_and_output_ready',[data,banks[bank]])
                else:
                    token = self.expert_input(card,slot,rows,waits,False,**placement)
                if separate:
                    self.pipeline_stats['separate_expert_early_inputs'] += token.end<self.wave_bank_release[card].end
                wave.append((bank,rows,token))
            down = self._expert_panel_compute(card,slot,layer,wave,decoded,weights_ready=weights_ready,
                                              input_free=input_free)
            for i,((bank,rows,_),token) in enumerate(zip(wave,down)):
                out = self.expert_output(card,slot,rows,token,output_row_offset=(tile+i)*M_TILE)
                banks[bank] = out
                done.append(out)
                if separate:
                    self.pipeline_stats['separate_expert_early_outputs'] += out.end<self.wave_bank_release[card].end
                if tile_outputs is not None:
                    tile_outputs.append(out)
            tile += len(wave)
            s.context.pop('expert_group')
            if separate:
                s.context.pop('routed_expert_region')
        return s.join('expert.complete',done or deps)
