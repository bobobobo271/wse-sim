"""Two finite expert tile banks, carved out of existing staging allocations.

Conservative full-tile bounds per core (including replicated activations) rather
than dividing capacity by group size. A bank remains leased through HBM commit.
"""
from .mapping import align


def bank_layout(reserved_bytes):
    sizes = {
        'input_bf16': 32*5120*2,
        'gate_fp32': 32*2304*4,
        'up_fp32': 32*2304*4,
        'activation_bf16': 32*2304*2,
        'down_accumulator_fp32': 32*5120*4,
        'output_bf16': 32*5120*2,
        'gate_up_weight_unpack_pingpong_bf16': 2*2*128*64*2,
        'gate_up_partial_and_accumulator_fp32': 2*2*32*64*4,
        'scales': 128*64//32*4,
    }
    fields={};offset=0
    for name,size in sizes.items():
        offset=align(offset);fields[name]={'offset':offset,'bytes':size};offset+=align(size)
    stride=reserved_bytes//2//4096*4096
    if offset>stride:
        raise ValueError(f'two expert banks need {2*offset} bytes, staging has {reserved_bytes}')
    return {'banks':2,'bank_stride_bytes':stride,'bank_required_bytes':offset,
            'reserved_bytes':reserved_bytes,'bank_relative_offsets':[0,stride],
            'fields':fields,'release':'expert.output_spool_write completion',
            'scope':'per physical card/group/core; reused across target/draft/layers'}


def pack_arrivals(buckets, tile_rows=32):
    """Fixed owner order matching contiguous HBM spool placement. Owners occupy one
    contiguous output row range, even when that range straddles M32 tiles.
    Each tuple is (owner, count, arrival Done); no row becomes visible early.
    """
    jobs=[];owners={};total=0
    for owner,count,arrival in sorted(buckets,key=lambda x:x[0]):
        if count<=0:continue
        if owner in owners:raise ValueError('duplicate owner bucket for physical expert')
        begin=total;remaining=count;indices=[]
        while remaining:
            tile=total//tile_rows;offset=total%tile_rows
            if tile==len(jobs):jobs.append({'deps':[],'rows':0,'segments':[]})
            take=min(remaining,tile_rows-offset);job=jobs[tile]
            if arrival not in job['deps']:job['deps'].append(arrival)
            job['segments'].append((owner,count-remaining,offset,take))
            job['rows']+=take;indices.append(tile);remaining-=take;total+=take
        owners[owner]={'row_offset':begin,'rows':count,'tiles':indices}
    return jobs,owners
