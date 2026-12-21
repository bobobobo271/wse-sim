"""SRAM backing and per-card SSD I/O for the EP64 batch-64 decode model."""
from collections import Counter, defaultdict
from functools import lru_cache

from wse_sim.engine.scheduler import Done, TreeMessages, split
from wse_sim.engine.topology import router

from .attention_dataflow import candidate_layout
from .attention_moe_overlap import AttentionMoEOverlapWorkload
from .attention_reductions import die_output_reduce_layout
from .dataflow import BF16_HIDDEN_ROW, MXFP8_HIDDEN_ROW
from .mapping import AUX, GROUPS, MAIN, align
from .network import CARDS_PER_SERVER
from .selected_kv_cache import SELECTED_ROWS, SelectedKVCache
from .return_inbox import ReturnInbox
from .workload import TEXT_PARAMETERS

CARD_SRAM = 22_000_000_000
CARD_SRAM_RATE = 220_000_000_000_000
CORE_COUNT = 136
PAGE = 4096
H2D = 384_000_000_000
SSD_CAPACITY = 1_000_000_000_000
ENGRAM_BYTES = 202_758_032_400
ENGRAM_ROW_BYTES = 264
ENGRAM_ROWS_PER_QUERY = 24
# Four banks on each die, closer to consumers than a single card-wide bank.
BANKS = tuple(core for group in GROUPS for core in (group[6], group[14]))
KV_BANKS = GROUPS[0]
# Logical lane to physical slot in the sixteen-bank, four-die layout.
# Minimize time on the most loaded selected-KV link, then index pressure.
BALANCED_KV_BANK_ORDER = (12, 0, 4, 8, 1, 5, 9, 13, 14, 2, 6, 10, 11, 15, 7, 3)
SHARED_INPUT_BANKS = (GROUPS[6][6], GROUPS[6][14], *AUX[-2:])
SWA_RING_ROWS = 136
SWA_ROW_BYTES = 528
TICKS_PER_SECOND = 66_000_000_000
L2_SHARED_ROWS = 126976 // 2
L2_PRIVATE_HISTORY_ROWS = 4096 // 2
L2_PRIVATE_STRIDE = (4096+8) // 2
L2_PACKED_ROW_BYTES = 288
L2_RESTORE_CHUNK_ROWS = 4096


def candidate_replica_layout():
    """Four 17-byte shards per die, each with 32 FP4 values and one scale."""
    rows = 126976+64*(4096+8)
    key_bytes = rows*17
    # Two independent M32 requests for the 32 scanners on this die.
    request_bytes = 32*32*16*4
    stride = align(key_bytes)+2*request_bytes
    assert stride*len(BANKS)+256*2048*4 <= 256*136*512*8
    return dict(rows=rows,shard_bytes=17,key_bytes=key_bytes,request_bytes=request_bytes,
                request_base=align(key_bytes),bank_bytes=stride,
                banks_by_die=[BANKS[d:d+4] for d in range(0,16,4)])


def append_candidate_keys(w,card,first,deps):
    """Update all replicas from the two 64-column index-key projection shards."""
    layout = w.memory['candidate_replicas']
    assert first%32==0 and 0<=first<256
    addresses = [126976+(q//4)*4104+4096+q%4 for q in range(first,first+32)]
    assert max(addresses)<layout['rows']
    # Each source owns two different 17-byte fragments. Multicast each
    # separately to all four dies, charging both reads at the producer.
    commits = []
    for side in (0,1):
        moves = [(GROUPS[0][j],die[2*j+side],32*17)
                 for die in layout['banks_by_die'] for j in (0,1)]
        commits.append(w.backing.copy(card,moves,deps,'index.replica_append',
            'candidate_append',multicast=True,copy_local=True,fragment=side,
            replica_row_offsets=[r*17 for r in addresses],query_first=first))
    return w.s.join('index.replica_visible',commits)


def gather_candidate_keys(w,card,first,ids,offset):
    """Route real request volumes before issuing die-local SRAM reads."""
    layout = w.memory['candidate_replicas']
    bank = w.s.context['attention_buffer_bank']
    offset_ids = layout['request_base']+bank*layout['request_bytes']
    assert offset_ids+layout['request_bytes']<=layout['bank_bytes']
    requests = []
    fetches = []
    for d,banks in enumerate(layout['banks_by_die']):
        workers = MAIN[d*32:(d+1)*32]
        requests.extend((c,b,32*16*4) for c in workers for b in banks)
        fetches.extend((b,c,32*128*17) for b in banks for c in workers)
    ready = w.backing.copy(card,requests,[ids],'index.replica_lookup_ids',
        'candidate_requests',multicast=True,copy_local=True,request_offset_bytes=offset_ids)
    # Include reading the staged position list, once per serving bank.
    offsets = [w.s.memory(card,layout['request_bytes'],[ready],'index.replica_request_read',
                          hbm=False,core=c,request_offset_bytes=offset_ids) for c in BANKS]
    return w.backing.copy(card,fetches,offsets,'index.replica_key_gather',
        'candidate_key_shards',copy_local=True,staging_offset_bytes=offset,
        column_fragment_bytes=17,source_layer=20,query_first=first)


def plan_dense_staging(tensors, per_core, capacity):
    """Find each compute core's staging limit before placing remote copies."""
    shards = defaultdict(list)
    for _, spec in tensors:
        for shard in spec['shards']:
            if shard['bytes']:
                shards[shard['core']].append(shard['bytes'])
    limits = {}
    for core, sizes in shards.items():
        used = align(per_core[core]['total'])
        stage = 0
        while True:
            position = used+align(stage)
            needed = 0
            for size in sizes:
                end = position+align(size)
                if end <= capacity:
                    position = end
                else:
                    needed = max(size,needed)
            # With a larger starting offset the same ordered first-fit scan
            # may displace a larger shard. A previously displaced maximum
            # may stay reserved even if a smaller shard changes placement.
            if needed <= stage:
                if stage:
                    limits[core] = stage
                break
            stage = needed
    return limits


def final_stage_limits(tensors, per_core, capacity, scratch):
    positions = {c:align(per_core[c]['total'])+n for c,n in scratch.items()}
    limits = dict.fromkeys(scratch,0)
    for _,spec in tensors:
        for shard in spec['shards']:
            core, size = shard['core'], shard['bytes']
            if core not in positions:
                continue
            if positions[core]+align(size) <= capacity:
                positions[core] += align(size)
            else:
                limits[core] = max(limits[core],size)
    assert all(0 < size <= scratch[c] for c,size in limits.items())
    return limits


def layer_scratch(tensors, per_core, capacity, limits):
    """Size one contiguous block per core for the largest displaced layer.

    Each pass uses exactly the order and page alignment of the placement
    loop. Increasing scratch can displace more tensors. Never shrink a bound
    during the search. The ordinary single-shard limit remains in force.
    """
    by_core = defaultdict(list)
    for name,spec in tensors:
        for shard in spec['shards']:
            if shard['bytes']:
                by_core[shard['core']].append((name.split('.')[0],align(shard['bytes'])))
    sizes = {}
    for core, limit in limits.items():
        start = align(per_core[core]['total'])
        size = align(limit)
        while True:
            if start+size > capacity:
                raise ValueError(f'layer scratch exceeds SRAM on Core {core}')
            pos = start+size
            displaced = Counter()
            for layer,nbytes in by_core[core]:
                if pos+nbytes <= capacity:
                    pos += nbytes
                else:
                    displaced[layer] += nbytes
            needed = max(displaced.values(),default=0)
            if needed <= size:
                break
            size = needed
        sizes[core] = size
    return sizes


def ticks(nbytes, rate):
    return (nbytes * TICKS_PER_SECOND + rate - 1) // rate


def engram_page_counts(trace, cards, queries):
    """Count distinct physical pages within each cold 32-query request batch."""
    if (not isinstance(trace,dict) or type(trace.get('schema_version')) is not int
            or trace['schema_version']!=1 or trace.get('kind') not in ('captured','synthetic')):
        raise ValueError('Engram row trace requires schema version 1 and a captured or synthetic kind')
    if not isinstance(trace.get('provenance'),str) or not trace['provenance'].strip():
        raise ValueError('Engram row trace requires provenance')
    row_offsets = trace.get('row_offsets_by_card')
    if not isinstance(row_offsets,list) or len(row_offsets)!=cards:
        raise ValueError(f'Engram row trace must describe all {cards} cards')
    batch_rows = 32*ENGRAM_ROWS_PER_QUERY
    counts = []
    for offsets in row_offsets:
        if not isinstance(offsets,list) or len(offsets)!=queries*ENGRAM_ROWS_PER_QUERY:
            raise ValueError('Engram row trace must provide all 24 lookup addresses per query')
        waves = []
        for start in range(0,len(offsets),batch_rows):
            for offset in offsets[start:start+batch_rows]:
                if type(offset) is not int or not 0 <= offset <= SSD_CAPACITY-ENGRAM_ROW_BYTES:
                    raise ValueError('Engram row address exceeds the per-card SSD range')
            waves.append(engram_pages(offsets[start:start+batch_rows]))
        counts.append(tuple(waves))
    return tuple(counts)


def engram_pages(offsets):
    """Coalesce physical SSD pages, including records that straddle a page."""
    return len({page for offset in offsets
                for page in (offset//PAGE, (offset+ENGRAM_ROW_BYTES-1)//PAGE)})


def engram_hot_rows(manifest):
    """Validate the same externally initialized set in each card's table replica."""
    if (not isinstance(manifest,dict) or type(manifest.get('schema_version')) is not int
            or manifest['schema_version']!=1 or manifest.get('kind') not in ('captured','synthetic')):
        raise ValueError('Engram hot rows require schema version 1 and a captured or synthetic kind')
    if not isinstance(manifest.get('provenance'),str) or not manifest['provenance'].strip():
        raise ValueError('Engram hot rows require provenance')
    rows = manifest.get('row_offsets')
    if not isinstance(rows,list) or not rows:
        raise ValueError('Engram hot rows require a nonempty address list')
    if any(type(row) is not int or not 0 <= row <= SSD_CAPACITY-ENGRAM_ROW_BYTES for row in rows):
        raise ValueError('Engram hot row address exceeds the per-card SSD range')
    if len(set(rows)) != len(rows):
        raise ValueError('Engram hot rows contain duplicate addresses')
    return {row: i for i,row in enumerate(sorted(rows))}


def engram_partition(offsets, hot_rows):
    """Return cold offsets and a counter of packed hot rows by AUX source and consumer."""
    cold, moves = [], Counter()
    first = 0
    for lane, consumer in enumerate(AUX):
        end = first + split(len(offsets),len(AUX),lane)
        for row in offsets[first:end]:
            if row in hot_rows:
                bank = AUX[hot_rows[row]%len(AUX)]
                moves[bank,consumer] += 1
            else:
                cold.append((consumer,row))
        first = end
    return cold, moves


@lru_cache(maxsize=64)
def _card_routers(card):
    return tuple(router(card,core) for core in range(136))


class SramBacking:
    """Bulk access to striped on-card storage, through real SRAM and NoC ports."""

    def __init__(self, scheduler):
        self.s = scheduler
        # Keep logical KV stripe IDs stable. Place four of the sixteen stripes
        # on each die, clear of the busiest expert inbox and workspace banks.
        self.kv_banks = (tuple(core for group in GROUPS[::2] for core in group[1::4])
                         if scheduler.hw.get('nohbm_stripe_kv_history') else KV_BANKS)
        if scheduler.hw.get('nohbm_balance_kv_history_banks'):
            self.kv_banks = tuple(self.kv_banks[i] for i in BALANCED_KV_BANK_ORDER)
        self.stats = Counter()
        self.allocations = {}
        self.request_log = []
        self.projection_routes = {}
        self.copy_plans = {}
        self.wide_copy_plans = {}
        self.expert_inboxes = {}
        self.expert_inbox_written = Counter()
        self.shared_inputs = {}
        self.return_inbox = None

    @staticmethod
    def region(name):
        if name.startswith(('attention.swa', 'attention.kv_working_set')):
            return 'swa'
        if name.startswith(('index.private', 'kv.packed')):
            return 'kv_history'
        if name.startswith('engram.'):
            return 'engram_staging'
        return 'workspace'

    def _bank(self, region, index):
        if region == 'kv_history':
            return self.kv_banks[index % len(self.kv_banks)]
        if region == 'engram_staging':
            return AUX[index % len(AUX)]
        return BANKS[index % len(BANKS)]

    def read(self, card, destinations, deps, name, **meta):
        if self.return_inbox and name == 'moe.peer_return_gather' and self.s.context['layer_id'] < 40:
            return self.return_inbox.gather(card,destinations,deps,meta)
        if self.expert_inboxes and name in ('expert.input', 'expert.mxfp8_input', 'expert.mxfp8_input_gather'):
            slot = meta['physical_slot']
            core, offset, size = self.expert_inboxes[slot]
            first = meta.get('source_row_offset', meta.get('input_row_offset', 0))
            row_bytes = BF16_HIDDEN_ROW if name == 'expert.input' else MXFP8_HIDDEN_ROW
            payload = destinations[0][1]
            assert tuple(dest for dest, _ in destinations) == GROUPS[slot]
            assert all(count == payload for _, count in destinations)
            assert (first * row_bytes + payload) <= size
            # A tile is replicated at the consumer. The inbox owns it once.
            moves = [(core, dest, payload) for dest, _ in destinations]
            if 'packed_a_buffer_offset' in meta:
                row = meta.get('destination_buffer_row_offset',0)
                dst = meta['packed_a_buffer_offset']+row*MXFP8_HIDDEN_ROW
                meta['destination_offset_bytes'] = dst
            self.stats['expert_inbox_multicast_tiles'] += 1
            return self.copy(card, moves, deps, name, 'expert_inbox', multicast=True, copy_local=True,
                             inbox_offset_bytes=offset + first * row_bytes, **meta)
        if self.shared_inputs and name == 'shared.input':
            assert tuple(dest for dest, _ in destinations) == GROUPS[7]
            payload = destinations[0][1]
            assert all(size == payload for _, size in destinations)
            offsets = self._shared_offsets(meta.get('input_row_offset',0)*BF16_HIDDEN_ROW, payload)
            part = payload // len(self.shared_inputs)
            moves = [(source, dest, part) for dest, _ in destinations for source in self.shared_inputs]
            return self.copy(card, moves, deps, name, 'shared_input', multicast=True,
                             shared_bank_offsets=offsets, **meta)
        region = self.region(name)
        if name == 'engram.prefetch_wkv_input':
            # Every output-column shard consumes the same widened A. The
            # lookup Vec workers each own one eighth of those rows.
            if self.s.hw.get('nohbm_engram_segmented_multicast'):
                return self.segmented_engram_multicast(card,destinations,deps,name,**meta)
            moves = [(source, core, split(size, len(AUX), i))
                     for core, size in destinations for i, source in enumerate(AUX)]
            return self.copy(card, moves, deps, name, region, multicast=True,
                             split_multicast=self.s.hw.get('nohbm_engram_source_multicast',False), **meta)
        moves = [(self._bank(region, core), core, size) for core, size in destinations if size]
        return self.copy(card, moves, deps, name, region, **meta)

    def segmented_engram_multicast(self, card, destinations, deps, name, **meta):
        s = self.s
        targets = tuple(router(card,core) for core,_ in destinations)
        size = destinations[0][1]
        assert all(n==size for _,n in destinations) and size%len(AUX)==0
        source_bytes = size//len(AUX)
        arrivals = []
        for source in AUX:
            read = s.memory(card,source_bytes,deps,name+'.sram_read',hbm=False,core=source,**meta)
            for part in range(4):
                nbytes = split(source_bytes,4,part)
                arrivals.append(s.shifted_collective_broadcast(router(card,source),targets,nbytes,
                                [read],name+'.noc',**meta,segment=part))
        self.stats['engram_staging_read_bytes'] += size
        self.stats['engram_staging_destination_write_bytes'] += size*len(targets)
        writes = [s.memory(card,nbytes,arrivals,name+'.sram_write',hbm=False,core=core,**meta)
                  for core,nbytes in destinations]
        return s.join(name+'.visible',writes)

    def write(self, card, sources, deps, name, **meta):
        if self.return_inbox and name == 'moe.peer_return_commit' and 'return_row_ids' in meta:
            return self.return_inbox.receive(card,sources,deps,meta['return_row_ids'],meta['return_map_first'])
        if self.expert_inboxes and name == 'moe.dispatch_spool_write':
            slot = meta['physical_slot']
            core, offset, capacity = self.expert_inboxes[slot]
            assert len(sources) == 1 and sources[0][0] == core
            size = sources[0][1]
            if 'append_claim_id' not in meta:
                assert self.s.context['layer_id'] in (40,41,42)
                stride = MXFP8_HIDDEN_ROW if meta.get('source_tensor')=='owner_mxfp8_spool' else BF16_HIDDEN_ROW
                assert size == meta['input_rows']*stride
                address = offset + meta['input_row_offset']*stride
                assert address+size <= offset+capacity
                meta['inbox_offset_bytes'] = address
            version = (self.s.context['iteration_id'], self.s.context['layer_id'], card, slot)
            self.expert_inbox_written[version] += size
            assert self.expert_inbox_written[version] <= capacity
            return self.copy(card, [(core, core, size)], deps, name, 'expert_inbox', store=True,
                             inbox_base_bytes=offset, **meta)
        if self.shared_inputs and name == 'shared.input_spool_write':
            assert tuple(core for core, _ in sources) == MAIN
            offsets = self._shared_offsets(meta.get('tensor_offset_bytes',0),sum(size for _, size in sources))
            banks = tuple(self.shared_inputs)
            workers_per_bank = len(MAIN)//len(banks)
            moves = [(core, banks[i//workers_per_bank], size) for i, (core, size) in enumerate(sources)]
            return self.copy(card, moves, deps, name, 'shared_input', store=True,
                             shared_bank_offsets=offsets, **meta)
        region = self.region(name)
        moves = [(core, self._bank(region, core), size) for core, size in sources if size]
        return self.copy(card, moves, deps, name, region, store=True, **meta)

    def _shared_offsets(self, byte_offset, byte_count):
        # Each SRAM bank holds one column-quarter of every token row.
        banks = len(self.shared_inputs)
        assert byte_offset % BF16_HIDDEN_ROW == byte_count % BF16_HIDDEN_ROW == 0
        assert (byte_offset + byte_count)//banks <= min(size for _, size in self.shared_inputs.values())
        return {core: base + byte_offset//banks for core, (base, _) in self.shared_inputs.items()}

    @staticmethod
    def _copy_routes(card,moves,multicast,store,copy_local,*,freeze=False):
        nodes = _card_routers(card)
        sends, receives = Counter(), Counter()
        messages = []
        for source, target, size in moves:
            if store and source == target:
                receives[target] += size
            elif multicast:
                sends[source] = max(sends[source], size)
            else:
                sends[source] += size
            if source != target:
                receives[target] += size
                messages.append((nodes[source],nodes[target],size))
            elif copy_local:
                receives[target] += size
        if freeze:
            messages = TreeMessages(messages)
        return sends,receives,messages,sum(sends.values()),sum(receives.values())

    def copy(self, card, moves, deps, name, region, *, multicast=False, store=False, copy_local=False,
             split_multicast=False, **meta):
        s = self.s
        if s.native is not None and isinstance(moves,(list,tuple)) and len(moves)==1:
            # A single packet needs no endpoint reduction. A local store has
            # no source read, and a local read normally has no writeback.
            src,dst,size = moves[0]
            local = src==dst
            sends = {} if store and local else {src:size}
            write_bytes = size if not local else size*(store+copy_local)
            receives = {dst:write_bytes} if not local or store or copy_local else {}
            read_bytes = size if sends else 0
            if local:
                messages = ()
            else:
                nodes = _card_routers(card)
                messages = ((nodes[src],nodes[dst],size),)
        elif s.native is not None and region == 'output_projection_input' and isinstance(moves,tuple):
            # The immutable projection matrix is shared by all waves. Keep a
            # strong reference alongside the identity key for the whole entry.
            key = (card,id(moves),multicast,store,copy_local)
            cached = self.projection_routes.get(key)
            if cached is None:
                if len(self.projection_routes) >= 256:
                    self.projection_routes.clear()
                cached = moves,self._copy_routes(card,moves,multicast,store,copy_local,freeze=True)
                self.projection_routes[key] = cached
            sends,receives,messages,read_bytes,write_bytes = cached[1]
        elif s.native is not None and isinstance(moves,(list,tuple)) and 16<=len(moves)<=1536:
            # Reuse immutable endpoint maps for a bounded set of repeated
            # in-card copies. Readiness and ranges are still checked below.
            key = (card,tuple(map(tuple,moves)),multicast,store,copy_local)
            plans,limit = (self.copy_plans,2048) if len(moves)<=512 else (self.wide_copy_plans,128)
            plan = plans.get(key)
            if plan is None:
                if len(plans) >= limit:
                    plans.clear()
                plan = self._copy_routes(card,moves,multicast,store,copy_local,freeze=True)
                plans[key] = plan
            sends,receives,messages,read_bytes,write_bytes = plan
        else:
            sends,receives,messages,read_bytes,write_bytes = self._copy_routes(card,moves,multicast,store,copy_local)
        if not sends and not receives:
            return s.join(name + '.empty', deps)
        self.stats[region + '_read_bytes'] += read_bytes
        self.stats[region + '_destination_write_bytes'] += write_bytes
        if region in self.allocations and read_bytes > sum(self.allocations[region].values()):
            raise ValueError(f'{name} exceeds the reserved {region} region')
        if (s.native is not None and not s.tracing_card(card) and not split_multicast
                and messages and not ('not_before' in meta or 'calendar' in meta or 'flops' in meta)):
            # No per-shard consumers here. The tree waits for the last read
            # and the final join waits for the last write, retaining all IDs.
            ready = s.native.sram_group(s,card,sends,deps,False)
            routed = s.tree(messages,[ready],name+'.noc',broadcast=multicast,distinct_sources=multicast)
            return s.native.sram_group(s,card,receives,[routed],True)
        reads = [s.memory(card, size, deps, name + '.sram_read', hbm=False, core=core,
                          sram_region=region, **meta) for core, size in sends.items()]
        if not receives:
            return s.join(name + '.local', reads)
        if split_multicast:
            by_source = defaultdict(list)
            for message in messages:
                by_source[message[0]].append(message)
            arrivals = [s.tree(by_source[router(card,core)],[read],name+'.noc',broadcast=True)
                        for core,read in zip(sends,reads,strict=True)]
            routed = s.join(name+'.all_sources_ready',arrivals)
        else:
            routed = (s.tree(messages, reads, name + '.noc', broadcast=multicast, distinct_sources=multicast)
                      if messages else s.join(name + '.local_source_ready', [*deps, *reads]))
        writes = [s.memory(card, size, [routed], name + '.sram_write', hbm=False, core=core,
                           sram_region=region, **meta) for core, size in receives.items()]
        return s.join(name + '.visible', writes)

    def service_window(self, card, endpoints, ready):
        # A scheduling hint for peer-return candidates, which ultimately go
        # through copy() and reserve the actual SRAM and mesh resources.
        uses = [(f'System/Cards/Card {card}/Die {c//34}/Core {c}/SRAM', 0, 0)
                for c, size in endpoints if size]
        span = max(ticks(size, self.s.hw['sram_Bps_per_core']) for _, size in endpoints)
        start, _ = self.s.common_window(ready, uses, lambda _: span)
        return start, start + span

    def host_read(self, card, endpoints, pages, deps, name, *, ssd_pages_per_io=1, **meta):
        """One modeled queue per SSD, one gather engine and one H2D link."""
        if not pages:
            return self.s.join(name + '.cache_hit', deps)
        s = self.s
        cfg = s.hw['ssd_model']
        card_path = f'System/Cards/Card {card}'
        host = s.resource(card_path + '/Host', card_path, 'host', card_id=card)
        ssd = s.resource(host + '/SSD', host, 'ssd', card_id=card)
        pack = s.resource(host + '/Gather', host, 'host_gather', card_id=card)
        link = s.resource(host + '/H2D', host, 'h2d', card_id=card)
        physical = pages * PAGE
        useful = sum(size for _, size in endpoints)
        sustain_iops = min(cfg['read_iops'], cfg['queue_depth'] * 1_000_000 // cfg['read_latency_us'])
        commands = (pages+ssd_pages_per_io-1)//ssd_pages_per_io
        duration = max(ticks(commands, sustain_iops), ticks(physical, cfg['read_Bps']))
        if ssd_pages_per_io!=1:
            meta.update(ssd_pages_per_io=ssd_pages_per_io,ssd_commands=commands)
        first = s.event(name + '.ssd_first_access', None, deps)
        disk = s.event(name + '.ssd_pages', ssd, [first],
                       not_before=first.end + cfg['read_latency_us'] * 66_000,
                       ticks=duration, nbytes=physical, physical_pages=pages, **meta)
        packed = s.event(name + '.host_gather', pack, [disk],
                         ticks=ticks(physical + useful, cfg['gather_Bps']),
                         nbytes=physical + useful, **meta)
        carried = s.event(name + '.h2d_payload', link, [packed],
                          ticks=ticks(useful, H2D), nbytes=useful, **meta)
        writes = [s.memory(card, size, [carried], name + '.arrive_sram', hbm=False, core=core, **meta)
                  for core, size in endpoints]
        arrived = s.join(name + '.sram_visible', writes)
        self.stats[name + '_page_bytes'] += physical
        self.stats[name + '_h2d_bytes'] += useful
        self.request_log.append(dict(card=card, op=name, pages=pages, physical_bytes=physical,
                                     payload_bytes=useful, issue_tick=first.end, ssd_end_tick=disk.end,
                                     h2d_end_tick=carried.end, sram_ready_tick=arrived.end, **meta))
        return arrived


class LayerWeights:
    """Reuse exact SRAM copies across all M32 waves. A new layer must first
    drain every reader on each participating destination core. Shards of
    different matrices within a layer occupy disjoint aligned intervals.
    """
    def __init__(self,scheduler,backing,bases,sizes):
        self.s,self.backing = scheduler,backing
        self.bases,self.sizes = bases,sizes
        self.blocks = {}

    def acquire(self,card,key,shards,name,*,prefetch=False):
        tag = self.s.context['iteration_id'],key.split('.')[0]
        stats = self.backing.stats
        waits, hits, moves, offsets, sources = [], [], [], {}, {}
        for shard in shards:
            core,n = shard['core'],shard['bytes']
            block = self.blocks.get((card,core))
            if block is None or block['tag'] != tag:
                if block and block['pending']:
                    raise ValueError('unconsumed prefetched weights')
                previous = block['release'] if block else None
                block = dict(tag=tag,prior=previous,release=previous,used=0,entries={},pending=set())
                self.blocks[card,core] = block
            identity = (key,shard['storage_core'],shard['offset'],n)
            if identity in block['entries']:
                hits.append(block['entries'][identity])
                if prefetch:
                    raise ValueError('duplicate weight prefetch')
                if identity in block['pending']:
                    block['pending'].remove(identity)
                    stats['dense_weights_prefetch_used_bytes'] += n
                else:
                    stats['dense_weights_reused_bytes'] += n
                continue
            if core in offsets or block['used']+align(n)>self.sizes[core]:
                raise ValueError(f'{key} exceeds layer weight reservation on Core {core}')
            offsets[core] = self.bases[core]+block['used']
            sources[core] = shard['offset']
            block['used'] += align(n)
            if block['prior'] is not None:
                waits.append(block['prior'])
            moves.append((shard['storage_core'],core,n))
        if moves:
            # Immutable input may be prefetched from the current frontier.
            # The compute operation still waits for its activation producers.
            frontier = Done(-1,self.s.context.get('reservation_frontier_tick',0))
            waits.append(frontier)
            per_core = {}
            if prefetch and self.s.hw.get('independent_weight_packets') and 20<=int(tag[1])<40:
                # Different cores own disjoint staging blocks. Retain the
                # previous layer's last reader and the live scheduler floor.
                for dst in offsets:
                    prior = self.blocks[card,dst]['prior']
                    per_core[dst] = [prior,frontier] if prior is not None else [frontier]
            chunk = self.s.hw.get('weight_chunk_bytes',0)
            if chunk:
                # Keep placement, byte counts and bank lifetimes fixed. Each
                # independent packet reserves only its own directed links.
                pieces = []
                for start in range(0,max(n for _,_,n in moves),chunk):
                    for src,dst,n in moves:
                        if n>start:
                            pieces.append(self.backing.copy(card,[(src,dst,min(n-start,chunk))],per_core.get(dst,waits),
                                name+'.resident_weight','dense_weights',tensor_id=key,
                                destination_offsets={dst:offsets[dst]+start},
                                source_offsets_by_destination={dst:sources[dst]+start}))
                loaded = self.s.join('weights.all_packets_visible',pieces)
            else:
                loaded = self.backing.copy(card,moves,waits,name+'.resident_weight',
                                           'dense_weights',tensor_id=key,destination_offsets=offsets,
                                           source_offsets_by_destination=sources)
            for shard in shards:
                core = shard['core']
                if core in offsets:
                    identity = (key,shard['storage_core'],shard['offset'],shard['bytes'])
                    self.blocks[card,core]['entries'][identity] = loaded
                    if prefetch:
                        self.blocks[card,core]['pending'].add(identity)
                        stats['dense_weights_prefetch_bytes'] += shard['bytes']
            hits.append(loaded)
        return hits[0] if len(hits)==1 else self.s.join(name+'.layer_weights',hits)

    def release(self,card,shards,done):
        for shard in shards:
            block = self.blocks[card,shard['core']]
            last = block['release']
            if last is None or last.end<done.end:
                block['release'] = done


class NoHBMWorkload(AttentionMoEOverlapWorkload):
    """Keep the fixed deployment and replace only the backing storage path."""

    def __init__(self, h, m, batch, capture=False, scheduling_policy='gap_backfill',
                 pipeline_policy='expert_streaming'):
        super().__init__(h, m, batch, capture, scheduling_policy, pipeline_policy)
        self.remote_weight_release = {}
        self.engram_data = {}
        self.engram_pages = None
        self.engram_trace = None
        self.engram_hot_rows = None
        self.engram_hot_waves = []
        self.kv_stats = Counter()
        self.selected_kv_waves = {}
        self.packed_versions = {}
        self.packed_readers = {}
        self.l2_replica_visible = {}
        self.l2_prefix_restored = {}
        self.l2_prefix_pending = {}
        self.shared_combine_release = {}
        if h.get('candidate_banks'):
            assert m['candidate_topk_blocks']==2048 and m['candidate_block_size']==8
            assert m['candidate_source_layer']==20
            self.memory['candidate_layout'] = candidate_layout(
                self.attention_layout,self.decode_wave_layout['combine_offset'],self.return_sram_layout['base'])
        self._place_storage()
        self.weight_last_layer = 39
        self.weight_plans = {}

    def _place_storage(self):
        memory, backing = self.memory, self.backing
        cores = memory['per_core']
        cap = self.h['sram_bytes_per_core']

        def reserve(core, tensor, size, category):
            row = cores[core]
            start = align(row['total'])
            end = start + align(size)
            if end > cap:
                raise ValueError(f'Core {core} SRAM overflow allocating {tensor}: {end} > {cap}')
            row['total'] = end
            self.allocations.append(dict(core=core, tensor=tensor, offset=start, valid_bytes=size,
                                         allocated_bytes=end - start, category=category))
            return start

        engram_stage = memory['engram_prefetch']['bytes']
        history_bytes = memory['kv_bytes'] - memory['index_prefix_sram']
        swa_bytes = memory['swa_bytes']
        if self.h.get('nohbm_archive_inactive_kv'):
            # Archive backing is charged to SSD. The first five layers never
            # address these other sources, so no pages are read in this window.
            live_history = (L2_SHARED_ROWS+self.b*L2_PRIVATE_STRIDE)*(L2_PACKED_ROW_BYTES+68)
            live_swa = self.b*5*SWA_RING_ROWS*SWA_ROW_BYTES
            archive = (memory['kv_bytes']-live_history)+(memory['swa_bytes']-live_swa)
            assert archive + ENGRAM_BYTES <= SSD_CAPACITY
            memory.update(ssd_inactive_kv_bytes=archive,
                          live_kv_bytes=live_history,live_swa_bytes=live_swa)
            history_bytes = live_history-memory['index_prefix_sram']
            swa_bytes = live_swa
        if self.h.get('nohbm_l2_body_replicas_only'):
            # L2's four per-die body replicas are authoritative. The striped
            # history still stores the L2 index keys and the other KV sources.
            duplicate = (L2_SHARED_ROWS+self.b*L2_PRIVATE_STRIDE)*L2_PACKED_ROW_BYTES
            history_bytes -= duplicate
            memory['l2_omitted_master_body_bytes'] = duplicate
        # Direct hierarchical merge does not consume the original full
        # candidate spool. Keep the L20 IDs in its own persistent subregion.
        ids = self.b*4*2048*4 if self.h.get('candidate_banks') else 0
        workspace = memory['hb_workspace_spool'] - engram_stage - ids
        if self.h.get('candidate_replicas'):
            layout = candidate_replica_layout()
            layout['bases'] = {c:reserve(c,'candidate_replica',layout['bank_bytes'],'sram_backing')
                               for c in BANKS}
            memory['candidate_replicas'] = layout
            workspace -= layout['bank_bytes']*len(BANKS)
            backing.allocations['candidate_key_shards'] = dict.fromkeys(BANKS,layout['key_bytes'])
            backing.allocations['candidate_requests'] = dict.fromkeys(BANKS,layout['request_bytes'])
        assert workspace >= 0
        region_specs = ((('candidate_ids', ids, BANKS),) if ids else ()) + (
            ('workspace', workspace, BANKS),
            ('engram_staging', engram_stage, AUX),
            ('swa', swa_bytes, BANKS),
            # The base allocation already counts the immutable prefix key copy.
            ('kv_history', history_bytes, backing.kv_banks),
        )
        for name, size, banks in region_specs:
            backing.allocations[name] = {
                core: align(split(size, len(banks), i)) for i, core in enumerate(banks)
            }
            for core, allocated in backing.allocations[name].items():
                reserve(core, name, allocated, 'sram_backing')
        if self.h.get('nohbm_balance_kv_history_banks'):
            memory['kv_history_bank_by_lane'] = backing.kv_banks
        if self.h.get('nohbm_replicate_l2_kv'):
            rows = L2_SHARED_ROWS + self.b*L2_PRIVATE_STRIDE
            shards = GROUPS[::2]
            shard_rows = len(shards[0])
            bases = {core:reserve(core,'l2_kv_history_replica',
                                  split(rows,shard_rows,i)*L2_PACKED_ROW_BYTES,'sram_backing')
                     for group in shards for i,core in enumerate(group)}
            memory['l2_kv_history_replica'] = dict(rows_per_die=rows,bases=bases,
                                                  row_bytes=L2_PACKED_ROW_BYTES)
            backing.allocations['l2_replica_history'] = {
                core:align(split(rows,shard_rows,i)*L2_PACKED_ROW_BYTES)
                for group in shards for i,core in enumerate(group)}
            if cold_rows := self.h.get('nohbm_l2_cold_prefix_rows'):
                assert cold_rows <= L2_SHARED_ROWS and cold_rows%shard_rows==0
                memory['l2_ssd_prefix_restore'] = dict(rows=cold_rows,
                    prefix_bytes=cold_rows*L2_PACKED_ROW_BYTES,
                    issue_layer=self.h['nohbm_l2_restore_layer'],
                    chunk_rows=self.h.get('nohbm_l2_restore_chunk_rows',L2_RESTORE_CHUNK_ROWS))
        if self.h.get('nohbm_expert_inbox'):
            backbone_routes = [totals for totals in self.route_totals if totals.shape[1] == 7]
            draft_routes = [totals for totals in self.route_totals if totals.shape[1] == 3]
            for slot in range(7):
                rows = max(int(totals[:, slot].max()) for totals in backbone_routes)
                size = rows * MXFP8_HIDDEN_ROW
                if slot < 3 and self.h.get('nohbm_full_step'):
                    draft_rows = max(int(totals[:, slot].max()) for totals in draft_routes)
                    draft_stride = MXFP8_HIDDEN_ROW if self.h.get('deepinfer_precision') else BF16_HIDDEN_ROW
                    size = max(size, draft_rows * draft_stride)
                core = GROUPS[slot][0]
                offset = reserve(core, f'routed_expert_{slot}_inbox', size, 'sram_backing')
                backing.expert_inboxes[slot] = (core, offset, size)
            memory['expert_inbox_sram'] = backing.expert_inboxes
        if self.h.get('nohbm_shared_input'):
            size = self.b * 4 * BF16_HIDDEN_ROW // len(SHARED_INPUT_BANKS)
            for core in SHARED_INPUT_BANKS:
                offset = reserve(core, 'shared_expert_input', size, 'sram_backing')
                backing.shared_inputs[core] = (offset, size)
            memory['shared_input_sram'] = backing.shared_inputs
        if self.h.get('nohbm_return_inbox'):
            rows = self.b*4*6
            size = rows*(BF16_HIDDEN_ROW+2)
            bases = {c:reserve(c,'peer_return_inbox',size,'sram_backing') for c in AUX[::2]}
            backing.return_inbox = ReturnInbox(backing,bases,rows,32*6)
            memory['return_inbox'] = dict(bases=bases,rows=rows,bytes_per_core=size)
        if self.h.get('nohbm_die_selected_kv'):
            lanes = self.attention_layout['max_queries_per_lane']
            wave_bytes = lanes * SELECTED_ROWS * 288
            waves = (self.b*4 + 31)//32
            compact_waves = self.h['nohbm_expanded_kv_waves'] if self.h.get('nohbm_compact_expanded_kv') else 0
            expanded_ids = self.h.get('nohbm_expanded_kv_wave_ids')
            expanded = set(range(compact_waves) if expanded_ids is None else expanded_ids)
            packed_waves = [wave for wave in range(waves) if wave not in expanded]
            self.packed_selection_slots = {wave:slot for slot,wave in enumerate(packed_waves)}
            assert len(packed_waves) == waves-compact_waves
            size = wave_bytes * len(packed_waves)
            if self.h.get('pin_kv_layout'):
                # Preserve the placement of the other tensors while converting
                # one packed wave into an alias of projection scratch.
                assert self.h.get('nohbm_kv_reuse_engram_sram')
                for banks in GROUPS[1::2]:
                    for core in banks:
                        reserve(core, 'retired_packed_slot',wave_bytes,'reserved')
            self.selected_kv_banks = tuple(GROUPS[2*die+1] for die in range(4))
            self.selected_kv_offsets = {
                core: reserve(core, 'die_selected_kv', size, 'sram_backing')
                for banks in self.selected_kv_banks for core in banks if size
            }
            backing.allocations['die_selected_kv'] = dict.fromkeys(self.selected_kv_offsets, size)
            memory['die_selected_kv'] = dict(waves=waves, bytes_per_wave_per_core=wave_bytes,
                                             offsets=self.selected_kv_offsets)
            if expanded_ids is not None:
                memory['die_selected_kv']['packed_wave_slots'] = self.packed_selection_slots
            elif compact_waves:
                memory['die_selected_kv']['first_packed_wave'] = compact_waves
        if self.h.get('nohbm_die_swa'):
            self.swa_banks = tuple(GROUPS[2*die+1][::2] for die in range(4))
            ring_bytes = SWA_RING_ROWS*SWA_ROW_BYTES
            size = 5*(self.b//8)*ring_bytes
            offsets = {core: reserve(core, 'die_swa_rings', size, 'sram_backing')
                       for banks in self.swa_banks for core in banks}
            backing.allocations['die_swa'] = dict.fromkeys(offsets, size)
            memory['die_swa'] = dict(offsets=offsets, bytes_per_ring=ring_bytes, bytes_per_core=size)
        if self.h.get('nohbm_engram_projection_sram'):
            size = memory['engram_prefetch']['sram_bytes']
            slots = self.h.get('nohbm_engram_input_slots',1)
            stride = 32*6144*2
            input_offsets = [0,*(size+i*stride for i in range(slots-1))]
            size += (slots-1)*stride
            offsets = {core: reserve(core, 'engram_projection_sram', size, 'reserved') for core in MAIN}
            memory['engram_projection_sram'] = dict(offsets=offsets, bytes_per_core=size,input_offsets=input_offsets)
        if self.h.get('nohbm_die_output_reduce'):
            layout = die_output_reduce_layout()
            bases = {core:reserve(core,'wo_b_die_output_reduce',2*stride,'reserved')
                     for core,stride in layout['stride_by_core'].items()}
            memory['die_output_reduce'] = dict(layout,base_by_core=bases)
        if max_waves := self.h.get('nohbm_expanded_kv_waves'):
            # Reserve these logical waves before placing dense weights. The
            # other waves keep the existing per-die packed backing.
            self.selected_kv_cache = SelectedKVCache(
                self, groups=tuple(range(len(GROUPS))), max_waves=max_waves,
                wave_ids=self.h.get('nohbm_expanded_kv_wave_ids'))
            if self.selected_kv_cache.waves != max_waves:
                raise ValueError('requested expanded KV waves exceed per-core SRAM capacity')
        weight_stage = self.h.get('nohbm_weight_staging_bytes',2_000_000)
        weight_stage_bases = {}
        weight_stage_limits = {}
        per_core_stage = self.h.get('nohbm_per_core_weight_staging')
        if weight_stage and not per_core_stage:
            for core in MAIN:
                weight_stage_bases[core] = reserve(core,'relocated_weight_input',weight_stage,'reserved')
        for core in AUX:
            reserve(core, 'engram_host_inbox', align(self.b * 4 * ENGRAM_ROWS_PER_QUERY * ENGRAM_ROW_BYTES // len(AUX)), 'reserved')
        if hot := self.h.get('engram_hot_rows'):
            rows = hot['count']
            # All lookup lanes search the same sorted directory. Packed values
            # are striped across AUX cores and read from the owning bank.
            data = {core:reserve(core,'engram_hot_data',split(rows,len(AUX),i)*ENGRAM_ROW_BYTES,'sram_backing')
                    for i,core in enumerate(AUX[:rows])}
            directory = {core:reserve(core,'engram_hot_directory',rows*8,'sram_backing') for core in AUX}
            memory['engram_hot_sram'] = dict(data=data,directory=directory,rows=rows)
        if self.h.get('expert_up_panel_cache'):
            # First pin the required attention and network buffers. The
            # physical placement below still fits and accounts for all weights.
            self.allocate_up_panel_cache()

        remote, listed_bytes = [], 0
        # Prefer the original compute owner. Reserve the shards which run in
        # the measured window ahead of layers that only contribute capacity.
        def priority(item):
            layer = item[0].split('.')[0]
            return (item[0] != 'lm_head', not layer.isdecimal() or int(layer) >= 5, item[0])

        tensors = sorted(self.weights.items(), key=priority)
        if per_core_stage:
            weight_stage_limits = plan_dense_staging(tensors,cores,cap)
            scratch = (layer_scratch(tensors,cores,cap,weight_stage_limits)
                       if self.h.get('layer_weight_reuse') else {})
            if scratch:
                # Growing the contiguous layer block may displace a larger
                # individual shard. Recheck the final first-fit layout before
                # splitting this same block into input and extension regions.
                weight_stage_limits = final_stage_limits(tensors,cores,cap,scratch)
            for core, size in weight_stage_limits.items():
                if size > weight_stage:
                    raise ValueError(f'Core {core} needs {size} B of weight staging, exceeds {weight_stage}')
                weight_stage_bases[core] = reserve(core,'relocated_weight_input',size,'reserved')
                if scratch and scratch[core]>align(size):
                    reserve(core,'layer_weight_extension',scratch[core]-align(size),'reserved')
            if scratch:
                memory['layer_weight_bytes_by_core'] = scratch
                self.layer_weights = LayerWeights(self.s,backing,weight_stage_bases,scratch)

        for name, spec in tensors:
            for shard in spec['shards']:
                size = shard['bytes']
                if not size:
                    shard['resident'] = True
                    continue
                listed_bytes += align(size)
                target = shard['core']
                if align(cores[target]['total']) + align(size) <= cap:
                    shard['storage_core'] = target
                    shard['offset'] = reserve(target, name, size, 'resident_dense')
                    if per_core_stage:
                        self.allocations[-1]['compute_core'] = target
                    shard['resident'] = True
                else:
                    remote.append((name, shard))

        for name, shard in sorted(remote, key=lambda item: -item[1]['bytes']):
            size, target = shard['bytes'], shard['core']
            budget = weight_stage_limits.get(target,0) if per_core_stage else weight_stage
            if size > budget:
                raise ValueError(f'{name} needs {size} B of relocated weight staging on Core {target}; '
                                 f'{budget} B is reserved')
            choices = [c for c in range(CORE_COUNT)
                       if align(cores[c]['total']) + align(size) <= cap]
            if not choices:
                raise ValueError(f'Failed to place {name}')
            owner = min(choices, key=lambda c: (abs(c//34 - target//34), cores[c]['total'], c))
            shard['storage_core'] = owner
            shard['offset'] = reserve(owner, name, size, 'resident_dense')
            if per_core_stage:
                self.allocations[-1]['compute_core'] = target
            shard['resident'] = owner == target

        # The checkpoint-derived dense budget includes allocations outside the
        # explicitly executed matrices, such as embedding and scalar tensors.
        extra = max(0, memory['dense_backing'] - listed_bytes)
        gap = extra
        parameters = {'remaining_dense_budget': extra}
        if self.h.get('deepinfer_precision'):
            parameters = TEXT_PARAMETERS
            assert extra == sum(parameters.values())
            memory['non_matrix_parameters'] = dict(parameters)
        for tensor,remaining in parameters.items():
            for row in sorted(cores, key=lambda row: row['total']):
                core = row['core']
                available = (cap - align(row['total'])) // PAGE * PAGE
                size = min(remaining, available)
                if size:
                    reserve(core, tensor, size, 'resident_dense_budget')
                    remaining -= size
                if not remaining:
                    break
            if remaining:
                raise ValueError(f'SRAM placement cannot cover {tensor}')
        used = sum(row['total'] for row in cores)
        assert used <= CARD_SRAM
        memory.update(per_card_sram_bytes=used, per_card_hbm_bytes=0, engram_hbm=0,
                      sram_capacity_bytes=CARD_SRAM, hbm_backed_workspace_bytes=0,
                      sram_backed_workspace_bytes=memory.pop('hb_workspace_spool'),
                      ssd_engram_bytes=ENGRAM_BYTES, ssd_capacity_bytes=SSD_CAPACITY,
                      ssd_engram_layout='per-card static table replica',
                      dense_listed_aligned_bytes=listed_bytes, other_dense_budget_bytes=gap,
                      relocated_shards=len(remote), relocated_weight_bytes=sum(x['bytes'] for _, x in remote))
        if 'nohbm_weight_staging_bytes' in self.h or per_core_stage:
            memory['max_relocated_weight_shard_bytes'] = max((shard['bytes'] for _,shard in remote),default=0)
            memory['relocated_weight_stage_bases'] = weight_stage_bases
        if per_core_stage:
            memory['relocated_weight_stage_bytes_by_core'] = weight_stage_limits
        memory.pop('init_minimum_seconds', None)

    def moe_return(self, dest, slot, owner, count, deps, **meta):
        inbox = self.backing.return_inbox
        if inbox and dest == owner and 'return_row_ids' in meta:
            assert len(meta['return_row_ids']) == count
            inbox.record(owner,None,meta['return_row_ids'])
        return super().moe_return(dest,slot,owner,count,deps,**meta)

    def return_receiver_core(self, owner, dest, slot, ready):
        if self.h.get('nohbm_return_unpack_on_bank') and owner//CARDS_PER_SERVER != dest//CARDS_PER_SERVER:
            return self._moe_aux_endpoint(dest,slot)+1
        return super().return_receiver_core(owner,dest,slot,ready)

    def commit_received_return(self, owner, core, rows, received, info):
        if not (self.h.get('nohbm_return_unpack_on_bank') and info.get('return_wire_dtype')=='mxfp8'
                and 'return_row_ids' in info):
            return super().commit_received_return(owner,core,rows,received,info)
        s = self.s
        inbox = self.backing.return_inbox
        bank = core-1
        assert bank in inbox.bases
        packed = rows*MXFP8_HIDDEN_ROW
        bank_wait = self._acquire(owner,bank,[],packed)
        slot_offset = self.comm_release.selected[owner,bank]*self.comm_release.stride
        meta = dict(info,return_unpack_core=bank,return_bank_slot_offset_bytes=slot_offset)
        source = s.memory(owner,packed,[received],'moe.return_packed_commit.source_sram_read',
                          hbm=False,core=core,staging_offset_bytes=rows*BF16_HIDDEN_ROW,**meta)
        routed = s.transfer(router(owner,core),router(owner,bank),packed,
                            [source,*bank_wait],'moe.return_packed_commit.noc',**meta)
        copied = s.memory(owner,packed,[routed],'moe.return_packed_commit.sram_write',
                          hbm=False,core=bank,staging_offset_bytes=slot_offset,**meta)
        self.comm_release[owner,core] = routed
        ids = info['return_row_ids']
        assert len(ids)==rows
        deps, offsets = inbox.prepare_receive(owner,bank,[copied],ids,info['return_map_first'])
        ready = s.join('moe.return_packed_mapped',deps)
        committed = self.return_cast(owner,bank,rows,ready,False,meta,input_offset=slot_offset,
                                     output_spans=offsets)
        inbox.mark_received(owner,ids,committed)
        inbox.stats['packed_received_rows'] += rows
        self.comm_release[owner,bank] = committed
        stats = self.moe_peer_return_stats
        stats['mxfp8_bank_unpack_rows'] = stats.get('mxfp8_bank_unpack_rows',0)+rows
        return committed

    def prefetch_weights(self, layer):
        # Immutable remote shards may occupy gaps after this core's final
        # reader. Demand traffic from the previous layer is already booked.
        target = layer+1
        early = 5<=target<=9
        late = 20<=target<=39 and self.h.get('prefetch_late_weights')
        draft = target in (41,42) and self.h.get('draft_weight_prefetch')
        if not (draft or ((early or late) and target<=self.weight_last_layer)):
            return
        if target not in self.weight_plans:
            rows = []
            for key,spec in self.weights.items():
                if not key.startswith(f'{target}.'):
                    continue
                shards = [x for x in spec['shards'] if not x['resident'] and x['bytes']]
                if shards:
                    rows.append((key,shards))
            def priority(item):
                key = item[0].split('.')[1]
                return (key.startswith('shared'), key.startswith('wo_'),key.startswith('router'),
                        key not in ('mhc_attn','q_a','kv'))
            self.weight_plans[target] = sorted(rows,key=priority)
        for card in range(self.h['cards']):
            for key,shards in self.weight_plans[target]:
                self.layer_weights.acquire(card,key,shards,'next_layer',prefetch=True)

    def moe(self, inputs, q, draft):
        result = super().moe(inputs,q,draft)
        if (self.h.get('prefetch_weights') and not draft) or (draft and self.h.get('draft_weight_prefetch')):
            self.prefetch_weights(self.s.context['layer_id'])
        return result

    def prepare_moe_inputs(self, inputs, q, draft, layer):
        routes, shared, spools = super().prepare_moe_inputs(inputs,q,draft,layer)
        if not draft and self.h.get('nohbm_prefetch_shared_combine'):
            # The shared result occupies its own slice of the combine
            # workspace. Reuse the slice only after last layer's readers.
            copy = super().shared_return
            shared = [copy(card,q,self.s.join('shared.combine_input_workspace_ready',
                                             [ready,self.shared_combine_release.get(card)]))
                for card,ready in enumerate(shared)]
        return routes,shared,spools

    def shared_return_groups(self, card, q, dep, tile_rows):
        if self.h.get('nohbm_prefetch_shared_combine') and self.s.context['layer_id']<40:
            return dep
        return super().shared_return_groups(card,q,dep,tile_rows)

    def stage(self, card, name, deps, flops, traffic, **meta):
        done = super().stage(card,name,deps,flops,traffic,**meta)
        if name == 'moe.weighted_combine':
            if self.h.get('nohbm_prefetch_shared_combine'):
                old = self.shared_combine_release.get(card)
                if old is None or done.end>old.end:
                    self.shared_combine_release[card] = done
            inbox = self.backing.return_inbox
            if inbox and inbox.early:
                inbox.combine_release[card,meta['token_offset']//32] = done
        return done

    def gemm(self, card, name, key, m, deps, **kwargs):
        spec = self.weights.get(key)
        remote = [shard for shard in spec['shards'] if not shard['resident']] if spec else []
        if not remote:
            return super().gemm(card, name, key, m, deps, **kwargs)
        if self.h.get('layer_weight_reuse'):
            loaded = self.layer_weights.acquire(card,key,remote,name)
            self.weights[key] = dict(spec,shards=[dict(x,resident=True) for x in spec['shards']])
            try:
                done = super().gemm(card,name,key,m,[*deps,loaded],**kwargs)
            finally:
                self.weights[key] = spec
            self.layer_weights.release(card,remote,done)
            return done
        cores = [x['core'] for x in remote]
        limits = self.memory.get('relocated_weight_stage_bytes_by_core')
        if limits is None:
            assert all(shard['bytes'] <= self.h.get('nohbm_weight_staging_bytes',2_000_000) for shard in remote)
        else:
            assert all(shard['bytes'] <= limits[shard['core']] for shard in remote)
        prior = [self.remote_weight_release.get((card, core)) for core in cores]
        staging = self.memory.get('relocated_weight_stage_bases')
        addresses = (dict(destination_offsets={core:staging[core] for core in cores})
                     if staging is not None else {})
        loaded = self.backing.copy(
            card, [(x['storage_core'], x['core'], x['bytes']) for x in remote],
            [*deps, *prior], name + '.resident_weight', 'dense_weights', tensor_id=key,**addresses)
        self.weights[key] = dict(spec, shards=[dict(shard, resident=True) for shard in spec['shards']])
        try:
            done = super().gemm(card, name, key, m, [loaded], **kwargs)
        finally:
            self.weights[key] = spec
        for core in cores:
            self.remote_weight_release[card, core] = done
        return done

    def store_from(self, card, nbytes, deps, name, sources, **meta):
        layer = self.s.context.get('layer_id',-1)
        if name=='attention.swa_append' and self.h.get('ring_multicast') and 5<=layer<40:
            assert nbytes==32*SWA_ROW_BYTES and sum(size for _,size in sources)==nbytes
            assert all(size%8==0 for _, size in sources)
            first = meta['query_tile']*8
            offsets = self.ring_offsets(layer,first)
            moves = [(source,BANKS[request%len(BANKS)],size//8)
                     for request in range(first,first+8) for source,size in sources]
            return self.backing.copy(card,moves,deps,name,'swa',store=True,
                     request_first=first,ring_row_first=128,ring_relative_offsets=offsets,**meta)
        l2_append = (name=='kv.packed_append' and meta['source_layer']==2
                     and self.h.get('nohbm_replicate_l2_kv'))
        if l2_append and self.h.get('nohbm_l2_body_replicas_only'):
            rows, rem = divmod(nbytes,L2_PACKED_ROW_BYTES+68)
            assert not rem and sources == self.packed_kv_sources(rows)
            keys = super().store_from(card,rows*68,deps,name,sources[-2:],**meta)
            self.backing.stats['l2_master_index_append_bytes'] += rows*68
            self.append_l2_replicas(card,rows,deps,meta['query_tile']*8)
            return keys
        stored = super().store_from(card,nbytes,deps,name,sources,**meta)
        if name=='kv.packed_append' and layer==20 and self.h.get('candidate_replicas'):
            assert nbytes==32*356 and sources==self.packed_kv_sources(32)
            first = meta['query_tile']*32
            replicas = append_candidate_keys(self,card,first,deps)
            stored = self.s.join('kv.all_index_copies_visible',[stored,replicas])
        if l2_append:
            self.append_l2_replicas(card,nbytes//356,deps,meta['query_tile']*8)
        return stored

    def append_l2_replicas(self, card, rows, deps, first_request):
        layout = self.memory['l2_kv_history_replica']
        groups = GROUPS[::2]
        by_shard = defaultdict(list)
        for i in range(rows):
            request, position = first_request+i//2, i%2
            row = L2_SHARED_ROWS + request*L2_PRIVATE_STRIDE + L2_PRIVATE_HISTORY_ROWS + position
            assert row < layout['rows_per_die']
            local, lane = divmod(row,len(groups[0]))
            by_shard[lane].append(local)
        appended = []
        for lane, local_rows in by_shard.items():
            targets = [group[lane] for group in groups]
            addresses = {core:[layout['bases'][core]+r*L2_PACKED_ROW_BYTES for r in local_rows]
                         for core in targets}
            # Only the body is replicated. The contributing 8 column workers
            # each own 36 B per new compressed row. Index keys stay in the master.
            moves = [(source,target,36*len(local_rows)) for target in targets for source in GROUPS[0][:8]]
            appended.append(self.backing.copy(
                card,moves,deps,'kv.append_l2_replica','l2_replica_append',
                multicast=True,copy_local=True,replica_row_addresses=addresses))
        previous = self.l2_replica_visible.get(card)
        self.l2_replica_visible[card] = self.s.join('kv.l2_replicas_visible',[previous,*appended])

    def issue_l2_prefix_restore(self, card, dep):
        """Restore the immutable prefix to the same four SRAM replica addresses."""
        s = self.s
        restore = self.memory['l2_ssd_prefix_restore']
        layout = self.memory['l2_kv_history_replica']
        assert s.context['layer_id'] == restore['issue_layer']
        assert card not in self.l2_prefix_restored
        groups = GROUPS[::2]
        source = groups[0]
        lanes = len(source)
        pending,visible = [],[]
        defer_replicas = self.h.get('nohbm_l2_restore_defer_replicas')
        for first in range(0,restore['rows'],restore['chunk_rows']):
            count = min(restore['chunk_rows'],restore['rows']-first)
            assert first%lanes == count%lanes == 0
            bytes_per_lane = count//lanes*L2_PACKED_ROW_BYTES
            begin = first*L2_PACKED_ROW_BYTES
            end = begin+count*L2_PACKED_ROW_BYTES
            pages = (end+PAGE-1)//PAGE-begin//PAGE
            offsets = {core:base+first//lanes*L2_PACKED_ROW_BYTES for core,base in layout['bases'].items()}
            info = dict(kv_source_layer=2,history_row_first=first,history_row_count=count)
            landed = self.backing.host_read(
                card,[(core,bytes_per_lane) for core in source],pages,[dep],
                'kv.l2_prefix_restore',
                ssd_pages_per_io=self.h.get('nohbm_l2_restore_pages_per_io',1),
                issue_layer=restore['issue_layer'],destination_offsets={core:offsets[core] for core in source},**info)
            chunk = (landed,bytes_per_lane,offsets,info)
            if defer_replicas:
                pending.append(chunk)
            else:
                visible.append(self.copy_l2_prefix_chunk(card,*chunk))
        if defer_replicas:
            assert card not in self.l2_prefix_pending
            self.l2_prefix_pending[card] = pending
            return None
        restored = s.join('kv.l2_prefix_restored',visible)
        self.l2_prefix_restored[card] = restored
        return restored

    def copy_l2_prefix_chunk(self, card, landed, bytes_per_lane, offsets, info):
        source,*targets = GROUPS[::2]
        moves = [(src,target[lane],bytes_per_lane)
                 for target in targets for lane,src in enumerate(source)]
        return self.backing.copy(
            card,moves,[landed],'kv.l2_prefix_restore_replicas','l2_prefix_restore',
            multicast=True,source_offsets={core:offsets[core] for core in source},
            destination_offsets={core:offsets[core] for group in targets for core in group},**info)

    def finish_l2_prefix_restore(self, card):
        visible = [self.copy_l2_prefix_chunk(card,*chunk) for chunk in self.l2_prefix_pending.pop(card)]
        self.l2_prefix_restored[card] = self.s.join('kv.l2_prefix_restored',visible)
        return self.l2_prefix_restored[card]

    def gather_l2_replicas(self, card, sizes, offsets, deps, version, meta, *, retain=True):
        if self.h.get('nohbm_l2_cold_prefix_rows'):
            deps = [*deps,self.l2_prefix_restored[card]]
        if not self.h.get('nohbm_l2_query_pipeline'):
            ready,inputs = self.gather_l2_replica_batch(card,sizes,offsets,deps,version,meta,retain=retain)
            if retain:
                self.selected_kv_waves[self.iteration,card,version['query_first']] = (
                    sizes,self.s.join('attention.packed_kv_replica_selected',inputs))
            return ready
        query_bytes = SELECTED_ROWS*L2_PACKED_ROW_BYTES
        assert all(size%query_bytes==0 for size in sizes.values())
        query_ready = []
        retained = []
        # Gather the same selected version into the same lane-major addresses.
        # Publish a full retained wave to later layers, but let L2 consume each
        # query as soon as its own packed copy reaches the attention group.
        for query, start in enumerate(range(0,max(sizes.values()),query_bytes)):
            payloads = {lane:query_bytes for lane,size in sizes.items() if start<size}
            layout = {core:offset+start for core,offset in offsets.items()}
            info = dict(meta,staging_offset_bytes=meta['staging_offset_bytes']+start,
                        attention_local_query=query)
            chunk = self.h.get('nohbm_l2_gather_rows',SELECTED_ROWS) if not retain else SELECTED_ROWS
            if chunk==SELECTED_ROWS:
                ready,inputs = self.gather_l2_replica_batch(card,payloads,layout,deps,version,info,retain=retain)
            else:
                assert self.h.get('nohbm_l2_share_expansion')
                chunk_bytes = chunk*L2_PACKED_ROW_BYTES
                chunk_payloads = dict.fromkeys(payloads,chunk_bytes)
                segments = []
                for first in range(0,SELECTED_ROWS,chunk):
                    shift = first*L2_PACKED_ROW_BYTES
                    destination = {core:address+shift for core,address in layout.items()}
                    arrived,_ = self.gather_l2_replica_batch(
                        card,chunk_payloads,destination,deps,version,
                        dict(info,selected_row_first=first,selected_row_count=chunk),retain=False)
                    segments.append(arrived)
                ready = tuple(None if segments[0][g] is None else tuple(part[g] for part in segments)
                              for g in range(len(GROUPS)))
                inputs = ()
            query_ready.append(ready)
            retained.extend(inputs)
        if retain:
            self.selected_kv_waves[self.iteration,card,version['query_first']] = (
                sizes,self.s.join('attention.packed_kv_replica_selected',retained))
        return tuple(zip(*query_ready,strict=True))

    def gather_l2_replica_batch(self, card, sizes, offsets, deps, version, meta, *, retain):
        inputs = []
        query = {key:meta[key] for key in ('attention_local_query','selected_row_first','selected_row_count')
                 if key in meta}
        share = not retain and self.h.get('nohbm_l2_share_expansion')
        owner = (query['attention_local_query']%2 if share
                 else int(retain or not self.h.get('nohbm_l2_direct_owner_gather')))
        gather_groups = GROUPS[owner::2]
        for die, (sources,banks) in enumerate(zip(GROUPS[::2],gather_groups,strict=True)):
            # The aggregate model spreads the selected physical row IDs
            # uniformly across the 16 modulo shards. It bills each gather.
            assert all(size % (len(sources)*L2_PACKED_ROW_BYTES)==0 for size in sizes.values())
            moves = [(source,banks[lane],size//len(sources)) for lane,size in sizes.items()
                     for source in sources]
            inputs.append(self.backing.copy(
                card,moves,deps,'attention.packed_kv_replica_gather','l2_replica_history',
                copy_local=owner==0,selected_offsets={banks[lane]:offsets[banks[lane]] for lane in sizes},
                die=die,**version,**query))
        if share:
            # The sibling receives expanded BF16 from the converter, so it
            # has no packed copy and cannot start its own conversion.
            return tuple(done if side==owner else None for done in inputs for side in range(2)),inputs
        ready = []
        in_place = retain and self.h.get('nohbm_l2_retained_in_place')
        for die, (banks,gathered) in enumerate(zip(gather_groups,inputs,strict=True)):
            groups = GROUPS[2*die:2*die+2]
            # A compact wave already occupies one live input. A retained
            # wave can also use the original gather address on that group.
            targets = groups if retain and not in_place else (groups[1-owner],)
            moves = [(banks[lane],group[lane],size) for group in targets for lane,size in sizes.items()]
            copied = self.backing.copy(
                card,moves,[gathered],'attention.packed_kv_replica_fanout','l2_replica_fanout',
                multicast=True,copy_local=True,die=die,**version,**meta,
                source_offsets={banks[lane]:offsets[banks[lane]] for lane in sizes})
            ready.extend(gathered if (not retain or in_place) and g==owner else copied
                         for g in range(2))
        return tuple(ready),inputs

    def packed_selection_offsets(self, first):
        layout = self.memory['die_selected_kv']
        wave, tail = divmod(first, 32)
        assert not tail
        slot = self.packed_selection_slots[wave]
        return {core:base+slot*layout['bytes_per_wave_per_core']
                for core,base in self.selected_kv_offsets.items()}

    def _fill_query_pair(self,card,moves,deps,name,version,meta,offsets=None):
        # Two disjoint packed rows of 512 tokens per lane. The consumer
        # may unpack the first while the second is still in flight.
        size = SELECTED_ROWS*L2_PACKED_ROW_BYTES
        assert moves and all(n==2*size for _,_,n in moves)
        half = [(src,dst,size) for src,dst,_ in moves]
        pair = []
        for query in range(2):
            info = dict(meta,selected_query_slot=query)
            if 'staging_offset_bytes' in info:
                info['staging_offset_bytes'] += query*size
            if offsets is not None:
                info['selected_offsets'] = {core:start+query*size for core,start in offsets.items()}
            pair.append(self.backing.copy(card,half,deps,name,'kv_history',
                        multicast=True,copy_local=True,**version,**info))
        return tuple(pair)

    def selected_delivery(self, card, parts, first, layer, deps, **meta):
        rows = sum(p['rows'] for p in parts) * SELECTED_ROWS
        kv_source = max(source for source in self.m['kv_source_layers'] if source<=layer)
        index_source = max(source for source in self.m['index_source_layers'] if source<=layer)
        if layer > index_source:
            self.kv_stats['cross_layer_selected_rows'] += rows
        version = dict(kv_source_layer=kv_source,index_source_layer=index_source,query_first=first)
        sizes = {p['lane']: p['rows']*SELECTED_ROWS*288 for p in parts}
        kv_banks = self.backing.kv_banks
        extended = self.h.get('reuse_index_groups')
        fill = layer == index_source
        tag = self.iteration,kv_source,index_source
        if not self.h.get('nohbm_die_selected_kv') or (layer>=8 and not extended):
            self.kv_stats['history_sram_selected_rows'] += rows
            moves = [(kv_banks[lane], group[lane], size)
                     for group in GROUPS for lane, size in sizes.items()]
            delivered = self.backing.copy(
                card, moves, deps, 'attention.packed_kv_multicast', 'kv_history',
                multicast=True, **version, **meta)
            return (delivered,) * len(GROUPS)

        layout = self.memory['die_selected_kv']
        wave, tail = divmod(first, 32)
        assert not tail and wave < layout['waves']
        assert max(sizes.values()) <= layout['bytes_per_wave_per_core']
        if wave not in self.packed_selection_slots:
            # L3 and L4 acquire the completed BF16 entries through the cache
            # version and last-reader dependencies in optimized_workload.
            if not fill:
                raise ValueError('expanded selection missing for a reuse layer')
            self.kv_stats['history_sram_selected_rows'] += rows
            if layer==2 and self.h.get('nohbm_replicate_l2_kv'):
                if self.h.get('nohbm_l2_share_expansion'):
                    banks = GROUPS
                else:
                    banks = GROUPS[::2] if self.h.get('nohbm_l2_direct_owner_gather') else self.selected_kv_banks
                offsets = {core:meta['staging_offset_bytes']
                           for group in banks for core in group}
                return self.gather_l2_replicas(
                    card,sizes,offsets,[*deps,self.l2_replica_visible[card]],version,meta,retain=False)
            moves = [(kv_banks[lane], group[lane], size)
                     for group in GROUPS for lane, size in sizes.items()]
            if layer>=8 and self.h.get('refresh_kv_pipeline'):
                pair = self._fill_query_pair(card,moves,deps,'attention.packed_kv_fill_expanded',version,meta)
                return (pair,)*len(GROUPS)
            delivered = self.backing.copy(
                card, moves, deps, 'attention.packed_kv_fill_expanded', 'kv_history',
                multicast=True, copy_local=True, **version, **meta)
            return (delivered,) * len(GROUPS)
        offsets = self.packed_selection_offsets(first)
        key = self.iteration, card, first
        if extended:
            if fill:
                previous = self.packed_readers.get((card,first))
                if previous is not None:
                    deps = [*deps,previous]
                self.packed_versions[card,first] = tag
                self.selected_kv_waves.pop(key,None)
            elif self.packed_versions.get((card,first)) != tag:
                raise ValueError('stale packed selection for this index group')
        if fill:
            self.kv_stats['history_sram_selected_rows'] += rows
            if layer==2 and self.h.get('nohbm_replicate_l2_kv'):
                assert key not in self.selected_kv_waves
                return self.gather_l2_replicas(
                    card,sizes,offsets,[*deps,self.l2_replica_visible[card]],version,meta)
            moves = [(kv_banks[lane], banks[lane], size)
                     for banks in self.selected_kv_banks for lane, size in sizes.items()]
            # L20 took longer with multicast in the isolated full-width scan.
            fanout = (self.h.get('nohbm_kv_fill_fanout') or
                      self.h.get('later_kv_fanout') and layer>=8 and layer!=20)
            if fanout:
                # The same source block can fill the retained copy and the
                # live attention banks in one multicast. When both ranges
                # sit on one core, copy coalesces the route and charges both
                # destination writes on that core's SRAM port.
                moves.extend((kv_banks[lane], group[lane], size)
                             for group in GROUPS for lane, size in sizes.items())
            split = layer>=8 and self.h.get('refresh_kv_pipeline')
            if split:
                pair = self._fill_query_pair(card,moves,deps,'attention.packed_kv_fill_die',
                                             version,meta if fanout else {},offsets)
                # Retain a full version only after both destinations commit.
                ready = self.s.join('attention.packed_kv_pair_ready',pair)
            else:
                ready = self.backing.copy(
                    card, moves, deps, 'attention.packed_kv_fill_die', 'kv_history',
                    multicast=True, copy_local=True, selected_offsets=offsets, **version,
                    **(meta if fanout else {}))
            assert key not in self.selected_kv_waves
            self.selected_kv_waves[key] = sizes, ready
            if fanout:
                return (pair if split else ready,) * len(GROUPS)
        else:
            self.kv_stats['die_cached_selected_rows'] += rows
        cached_sizes, ready = self.selected_kv_waves[key]
        assert sizes == cached_sizes
        # Only skip a staging write when the consumer reads the retained
        # allocation. Refreshes still populate both owner and live buffers.
        reuse_early = extended and 5 <= layer < 40 and not fill and self.h.get('nohbm_early_selected_kv')
        use_retained = (layer in (3,4) or reuse_early) and self.h.get('nohbm_read_retained_kv_in_place')
        local = self.s.join('attention.packed_kv_retained_visible',[ready,*deps]) if use_retained else None
        waits = [ready,*deps]
        if (layer in (3,4) or (extended and not fill)) and self.h.get('nohbm_reused_kv_query_pipeline'):
            query_bytes = SELECTED_ROWS*L2_PACKED_ROW_BYTES
            assert all(size%query_bytes==0 for size in sizes.values())
            transfers = []
            for query,start in enumerate(range(0,max(sizes.values()),query_bytes)):
                payloads = {lane:query_bytes for lane,size in sizes.items() if start<size}
                src = {core:offset+start for core,offset in offsets.items()}
                info = dict(meta,staging_offset_bytes=meta['staging_offset_bytes']+start,
                            attention_local_query=query)
                transfers.append(self.deliver_retained_selection(card,payloads,src,waits,version,info,local))
            return tuple(zip(*transfers,strict=True))
        return self.deliver_retained_selection(card,sizes,offsets,waits,version,meta,local)

    def deliver_retained_selection(self, card, sizes, offsets, deps, version, meta, local):
        delivered = []
        for die, banks in enumerate(self.selected_kv_banks):
            die_groups = GROUPS[2*die:2*die+2]
            if local is not None:
                # The odd group owns the packed selection. Its local unpack
                # can read the retained allocation directly after bank acquire.
                die_groups = die_groups[:1]
            moves = [(banks[lane], group[lane], size)
                     for group in die_groups for lane, size in sizes.items()]
            visible = self.backing.copy(
                card, moves, deps, 'attention.packed_kv_read_die', 'die_selected_kv',
                multicast=True, copy_local=True,
                selected_offsets={banks[lane]: offsets[banks[lane]] for lane in sizes},
                **version, **meta)
            delivered.extend((visible, local if local is not None else visible))
        return tuple(delivered)

    def ring_offsets(self,layer,first_request,requests=8):
        assert 5<=layer<43 and self.b==64 and 1<=requests<=len(BANKS)
        assert 0<=first_request<=self.b-requests
        offsets = {}
        for request in range(first_request,first_request+requests):
            bank = BANKS[request%len(BANKS)]
            index = (layer*self.b+request)//len(BANKS)
            offsets[bank] = index*SWA_RING_ROWS*SWA_ROW_BYTES
            assert offsets[bank]+SWA_RING_ROWS*SWA_ROW_BYTES <= self.backing.allocations['swa'][bank]
        return offsets

    def draft_history(self,card,first,layer,layout,acquired,packed_base):
        """Read a whole 128-row ring once for each distinct draft request.

        A lane may straddle two requests. Give each one a separate slot.
        The query mask, not the DMA, selects its causal span in that slot.
        """
        assert 40<=layer<43 and first%3==0
        starts = {request for origins in layout.values() for request,_,_ in origins}
        assert starts==set(range(first//3,first//3+len(starts)))
        addresses = self.ring_offsets(layer,first//3,len(starts))
        moves, offsets = [], {}
        size = 128*SWA_ROW_BYTES
        for lane,origins in layout.items():
            assert 1<=len(origins)<=2
            for index,(request,start,rows) in enumerate(origins):
                assert start+rows==128 and 0<=start<3
                src = BANKS[request%len(BANKS)]
                for group in GROUPS:
                    dst = group[lane]
                    moves.append((src,dst,size))
                    offsets.setdefault(dst,[]).append((request,packed_base+index*size))
        visible = self.backing.copy(card,moves,[acquired],'attention.draft_history','swa',
            multicast=True,copy_local=True,query_first=first,ring_relative_offsets=addresses,
            history_write_offsets=offsets)
        self.kv_stats['draft_history_rows'] += len(starts)*128
        self.kv_stats['draft_delivered_rows'] += len(moves)*128
        return (visible,)*len(GROUPS)

    def append_draft_ring(self,card,first,layer,rows,deps):
        assert 40<=layer<43 and first%3==rows%3==0 and 0<rows<=30
        count = rows//3
        offsets = self.ring_offsets(layer,first//3,count)
        moves = [(src,bank,size) for bank in offsets for src,size in self.swa_sources(3)]
        assert sum(size for _,_,size in moves)==rows*SWA_ROW_BYTES
        self.kv_stats['draft_append_rows'] += rows
        return self.backing.copy(card,moves,deps,'attention.swa_append','swa',store=True,
                 request_first=first//3,ring_row_first=128,ring_relative_offsets=offsets)

    def multicast_ring(self,card,first,layer,reuse_layout,acquired,packed_base):
        """One master ring per request, striped over the original 16 banks.

        Each verification pair has a common suffix and the left lane needs
        two additional leading rows. A unique bank owns each request here.
        """
        assert first%32==0 and self.b==64 and 5<=layer<40
        common,leading = [],[]
        addresses = self.ring_offsets(layer,first//4)
        writes = {}
        for i in range(8):
            request = first//4+i
            lane = 2*i
            assert reuse_layout[lane]==((request,0,128),)
            assert reuse_layout[lane+1]==((request,2,126),)
            source = BANKS[request%len(BANKS)]
            for group in GROUPS:
                for side in (0,1):
                    core = group[lane+side]
                    common.append((source,core,126*SWA_ROW_BYTES))
                    writes[core] = packed_base+(0 if side else 2*SWA_ROW_BYTES)
                leading.append((source,group[lane],2*SWA_ROW_BYTES))
        def send(moves,part,start,offsets):
            return self.backing.copy(card,moves,[acquired],'attention.swa_master_'+part,'swa',
                multicast=True,copy_local=True,query_first=first,ring_relative_offsets=addresses,
                split_multicast=(self.h.get('request_rings') and layer>=9
                                 and layer not in self.m['index_source_layers']),
                row_start=start,history_write_offsets=offsets)
        a = send(common,'common',2,writes)
        b = send(leading,'leading',0,{dst:packed_base for _,dst,_ in leading})
        return (self.s.join('attention.swa_master_visible',[a,b]),)*len(GROUPS)

    def die_swa_history(self, card, first, layer, reuse_layout, acquired, **meta):
        # In an M32 verification wave, two adjacent lanes share a request
        # with four query positions. The second lane drops the first two
        # historical rows, so multicast the shared 126 and leading 2 separately.
        assert first % 32 == 0 and len(reuse_layout) == 16
        layout = self.memory['die_swa']
        ring = layout['bytes_per_ring']
        row_base = (layer*(self.b//8) + first//32)*ring
        delivered = []
        for die, banks in enumerate(self.swa_banks):
            groups = GROUPS[2*die:2*die+2]
            common, leading = [], []
            common_offsets, leading_offsets = {}, {}
            staging_base = meta.get('staging_offset_bytes', 0)
            for i, source in enumerate(banks):
                left, right = 2*i, 2*i+1
                request = first//4+i
                assert reuse_layout[left] == ((request, 0, 128),)
                assert reuse_layout[right] == ((request, 2, 126),)
                for group in groups:
                    common.extend(((source, group[left], 126*SWA_ROW_BYTES),
                                   (source, group[right], 126*SWA_ROW_BYTES)))
                    leading.append((source, group[left], 2*SWA_ROW_BYTES))
                    common_offsets[group[left]] = staging_base+2*SWA_ROW_BYTES
                    common_offsets[group[right]] = staging_base
                    leading_offsets[group[left]] = staging_base
            info = dict(query_first=first, die=die,
                        ring_offsets={core: layout['offsets'][core]+row_base for core in banks})
            suffix = self.backing.copy(
                card, common, [acquired], 'attention.swa_die_common', 'die_swa',
                multicast=True, copy_local=True, row_start=2,
                history_write_offsets=common_offsets, **info, **meta)
            prefix = self.backing.copy(
                card, leading, [acquired], 'attention.swa_die_leading', 'die_swa',
                multicast=True, copy_local=True, row_start=0,
                history_write_offsets=leading_offsets, **info, **meta)
            ready = self.s.join('attention.swa_die_history_ready', [suffix, prefix])
            delivered.extend((ready, ready))
        return tuple(delivered)

    def append_die_swa(self, card, first, layer, deps):
        layout = self.memory['die_swa']
        row_base = (layer*(self.b//8) + first//32)*layout['bytes_per_ring']
        banks = [core for group in self.swa_banks for core in group]
        moves = [(source, bank, 4*row_bytes) for source, row_bytes in self.swa_sources(1) for bank in banks]
        return self.backing.copy(
            card, moves, deps, 'attention.swa_die_append', 'die_swa', store=True,
            query_first=first, ring_size=128,
            ring_offsets={core: layout['offsets'][core]+row_base for core in banks})

    def expand_die_swa_history(self, card, first, layer, reuse_layout, acquired, widened_base):
        """Decode one ring at its owner and deliver its exact lane-local slices."""
        assert first%32==0 and len(reuse_layout)==16
        s = self.s
        layout = self.memory['die_swa']
        row_base = (layer*(self.b//8)+first//32)*layout['bytes_per_ring']
        readers, delivered = [], []
        row_bytes = 512*2
        for die,banks in enumerate(self.swa_banks):
            groups = GROUPS[2*die:2*die+2]
            for i,source in enumerate(banks):
                request = first//4+i
                assert source==groups[1][2*i]
                assert reuse_layout[2*i] == ((request,0,128),)
                assert reuse_layout[2*i+1] == ((request,2,126),)
            offsets = {core:layout['offsets'][core]+row_base for core in banks}
            ready = self.unpack_attention_kv(
                card,banks,[0]*len(banks),[128]*len(banks),[acquired],
                kv_scope='swa_ring_owner',staging_input_offsets=offsets,
                staging_output_offset_bytes=widened_base,query_first=first,die=die)
            readers.append(ready)
            peers = [(source,group[2*i+side])
                     for i,source in enumerate(banks) for group in groups for side in (0,1)
                     if group[2*i+side]!=source]
            common = [(source,target,126*row_bytes) for source,target in peers]
            left = set(groups[0][::2])
            leading = [(source,target,2*row_bytes) for source,target in peers if target in left]
            suffix = self.backing.copy(
                card,common,[ready],'attention.swa_die_expanded_common','swa_expanded',multicast=True,
                source_offsets=dict.fromkeys(banks,widened_base+2*row_bytes),
                destination_offsets={target:widened_base+(2*row_bytes if target in left else 0)
                                     for _,target,_ in common},query_first=first,die=die)
            prefix = self.backing.copy(
                card,leading,[ready],'attention.swa_die_expanded_leading','swa_expanded',multicast=True,
                source_offsets=dict.fromkeys(banks,widened_base),
                destination_offsets=dict.fromkeys(left,widened_base),query_first=first,die=die)
            visible = s.join('attention.swa_die_expanded_visible',[ready,suffix,prefix])
            delivered.extend((visible,visible))
        return readers,delivered

    def before_target_embedding(self, dependencies, q):
        for card,dep in enumerate(dependencies):
            self.issue_engram(card,dep,q)

    def issue_engram(self, card, ready, q, *, consumer_layer=1):
        """Token IDs are an input of this isolated target window."""
        s = self.s
        prior_consumer = s.context.get('engram_consumer_layer')
        s.context['engram_consumer_layer'] = consumer_layer
        layer_meta = dict(engram_layer=consumer_layer) if consumer_layer!=1 else {}
        try:
            issue = self.stage(card, 'engram.hash', [ready], q*ENGRAM_ROWS_PER_QUERY*32,
                               q*ENGRAM_ROWS_PER_QUERY*8, cores=AUX)
            waves = []
            restore_after = self.h.get('nohbm_l2_restore_after_engram_waves')
            for first in range(0, q, 32):
                if consumer_layer==1 and restore_after is not None and first//32==restore_after:
                    self.issue_l2_prefix_restore(card,ready)
                rows = min(q-first, 32) * ENGRAM_ROWS_PER_QUERY
                counts = [split(rows, len(AUX), i) for i in range(len(AUX))]
                # The default cold scatter puts every row on a separate page.
                # A trace can coalesce overlapping physical pages in this batch.
                if self.engram_hot_rows is not None:
                    offset = first*ENGRAM_ROWS_PER_QUERY
                    addresses = self.engram_trace[card][offset:offset+rows]
                    loaded = self.load_engram_hot_wave(card, first, issue, addresses, counts, **layer_meta)
                else:
                    pages = rows if self.engram_pages is None else self.engram_pages[card][first//32]
                    loaded = self.backing.host_read(
                        card, [(core,n*ENGRAM_ROW_BYTES) for core,n in zip(AUX,counts)],
                        pages, [issue], 'engram.lookup', query_first=first, **layer_meta)
                unpacked = self.stage(card, 'engram.prefetch_unpack', [loaded], 0, 0, cores=AUX,
                                      per_core=[(n*256*3, n*ENGRAM_ROW_BYTES) for n in counts],
                                      outputs=[n*512 for n in counts],
                                      kv_formats=[(0, n*256) for n in counts],
                                      quant_block=32, query_first=first)
                waves.append(unpacked)
            self.engram_data[card] = (issue, tuple(waves))
        finally:
            if prior_consumer is None:
                del s.context['engram_consumer_layer']
            else:
                s.context['engram_consumer_layer'] = prior_consumer

    def load_engram_hot_wave(self, card, first, issue, addresses, counts, **layer_meta):
        cold, moves = engram_partition(addresses,self.engram_hot_rows)
        levels = len(self.engram_hot_rows).bit_length()
        meta = dict(query_first=first,**layer_meta)
        looked_up = self.stage(card,'engram.hot_directory',[issue],0,0,cores=AUX,
                               per_core=[(n*levels*4,n*levels*8) for n in counts],
                               output_bytes=0,directory_levels=levels,**meta)
        parts = []
        if moves:
            copies = [(src,dst,n*ENGRAM_ROW_BYTES) for (src,dst),n in moves.items()]
            parts.append(self.backing.copy(card,copies,[looked_up],
                         'engram.hot_rows','engram_hot_data',copy_local=True,**meta))
        pages = engram_pages(row for _,row in cold)
        if cold:
            sizes = Counter(core for core,_ in cold)
            parts.append(self.backing.host_read(card,[(core,n*ENGRAM_ROW_BYTES) for core,n in sizes.items()],
                         pages,[looked_up],'engram.lookup',**meta))
        done = self.s.join('engram.mixed_rows_ready',parts)
        self.engram_hot_waves.append(dict(card=card,query_first=first,hot_rows=sum(moves.values()),
            cold_rows=len(cold),cold_pages=pages,directory_tick=looked_up.end,sram_ready_tick=done.end,**layer_meta))
        return done

    def prefetch_engram_data(self, card, dep, q):
        if card not in self.engram_data:
            # The complete step also projects Engram for target layer 14.
            # Its input token IDs are known by the preceding target layer.
            consumer = self.s.context.get('engram_consumer_layer', 1)
            self.issue_engram(card,dep,q,consumer_layer=consumer)
        return self.engram_data.pop(card)
