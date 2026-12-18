"""Static costs for the untraced routed expert panel loop; no start/end times are cached."""
from collections import defaultdict
from .mapping import packed
from .vector_cost import vector_workers


def panel_plan(w, op, group, partition, k, rows, padded, scratch, cache_layout):
    from .panel_gemm import K_PANEL, K_TILE, M_TILE
    ledger = defaultdict(lambda: [0, 0, 0])
    def charge(suffix, size=0, work=0):
        row = ledger[suffix]
        row[0] += 1
        row[1] += size
        row[2] += work

    def vector(recipe, elements, work, traffic=0):
        if 'ssm_vector' in w.h:
            return max(vector_workers(w.h,recipe,elements))
        return w._vec_ticks(work,traffic)

    mem = w._memory_ticks
    first = w.h['sram_first_ticks']
    reads = total_packed = avoided = 0
    columns = []
    fp8 = w.routed_fp8
    for lane,(core,tiles) in enumerate(zip(group,partition)):
        local = 0
        cols = []
        for col,valid,width in tiles:
            panels = []
            for step,start in enumerate(range(0,k,K_PANEL)):
                span = min(K_PANEL,k-start)
                bp = packed(span,width,'fp4')
                bb = w._operand_bytes(span*width)
                assert bp*(33 if fp8 else 64) == bb*17
                reads += 1
                total_packed += bp
                offset = w._operand_bytes(local*k+start*width)
                if op == 'expert.up':
                    eligible = offset+bb <= w.up_panel_cache.get(core,{}).get('bytes',0)
                else:
                    eligible = cache_layout is not None
                    if eligible:
                        layout = cache_layout['offsets'][lane]
                        assert layout[op]+offset+bb <= layout['end']
                charge('.panel_b_ready',bb)
                activations = []
                for m in padded:
                    ab = w._operand_bytes(m*span)
                    work = 2*m*span*width
                    charge('.panel_a_read',ab)
                    charge('.panel_accumulate',work=work)
                    tail = []
                    if m == 16:
                        size = 16*width*4
                        assert width in (16,64) and 3*size <= scratch['bytes']
                        def add(suffix, unit, ticks, size=0, work=0):
                            charge(suffix,size,work)
                            tail.append((unit,ticks,size,work))
                        add('.m16_partial_writeback',0,40)
                        add('.m16_partial_write',0,first+mem(size),size)
                        if step:
                            add('.m16_acc_read',0,first+mem(2*size),2*size)
                            add('.m16_acc_add',1,w._partial_add_ticks(width),work=size//4)
                            add('.m16_acc_writeback',0,40)
                            add('.m16_acc_write',0,first+mem(size),size)
                    activations.append((ab,first+mem(ab),work,w._cube_ticks(work,span//K_TILE,m,width),tail))
                unpack = span*width if fp8 else 2*bb
                cost = (max(w._fp8_cast_workers(unpack)) if fp8 else vector('expert',span*width,unpack,bp))
                panels.append((start,bp,bb,mem(bp),mem(bb),unpack,cost,eligible,activations))
            local += width
            avoided += (k//K_TILE)*M_TILE*width*4*padded.count(M_TILE)
            outputs = []
            for count,m in zip(rows,padded):
                size = 16*width*4 if m==16 else 0
                if size:
                    charge('.m16_final_read',size)
                elems = count*valid
                charge('.output_cast',work=elems)
                charge('.output_write',2*elems)
                outputs.append((size,first+mem(size),elems,vector('cast',elems,elems),40+mem(2*elems),
                                vector_workers(w.h,'cast',elems) if w.h.get('pe_model') else None))
            cols.append((col,width,panels,outputs))
        columns.append(cols)
    totals = dict(packed_weight_bytes_saved=total_packed*(len(rows)-1),
                  unpack_work_saved=total_packed*(32 if fp8 else 128)//17*(len(rows)-1),
                  partial_write_avoided_bytes=avoided)
    return columns,totals,dict(ledger),reads,total_packed
