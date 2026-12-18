"""Keep peer BF16 contributions on their receiving core until a combine wave is ready."""
from collections import Counter, defaultdict

from wse_sim.engine.topology import router
from .dataflow import BF16_HIDDEN_ROW
from .mapping import MAIN


def contiguous_runs(rows):
    """Consecutive rows in transfer order, without joining gaps or reordering payload."""
    runs = []
    for row in rows:
        if runs and sum(runs[-1]) == row:
            start, count = runs[-1]
            runs[-1] = start, count+1
        else:
            runs.append((row,1))
    return runs


class ReturnInbox:
    def __init__(self, backing, bases, rows, group_rows):
        self.backing = backing
        self.s = backing.s
        self.bases = bases
        self.rows = rows
        self.group_rows = group_rows
        self.owners = defaultdict(dict)
        self.release = {}
        self.map_read = {}
        self.stats = Counter()
        self.early = self.s.hw.get('nohbm_return_inbox_early')
        self.row_ready = {}
        self.combine_release = {}

    def record(self, card, core, ids):
        for row in ids:
            assert 0 <= row < self.rows
            group = row//self.group_rows
            key = self.s.context['iteration_id'], self.s.context['layer_id'], card, group
            owners = self.owners[key]
            assert row not in owners
            owners[row] = core

    def receive(self, card, sources, deps, ids, map_first):
        (core, nbytes), = sources
        assert nbytes == len(ids)*BF16_HIDDEN_ROW
        waits,offsets = self.prepare_receive(card,core,deps,ids,map_first)
        read = self.s.memory(card,nbytes,deps,'moe.return_inbox_source',hbm=False,core=core)
        writes = [self.s.memory(card,nbytes,[read,*waits],'moe.return_inbox_write',
                                hbm=False,core=core,inbox_offset=address) for address,nbytes in offsets]
        return self.mark_received(card,ids,self.s.join('moe.return_inbox_visible',writes))

    def prepare_receive(self, card, core, deps, ids, map_first):
        self.record(card,core,ids)
        base = self.bases[core]
        groups = {row//self.group_rows for row in ids}
        prior = [self.release[card,g] for g in groups if (card,g) in self.release]
        # The requester retains the token/rank map from dispatch. Charge its
        # 16-bit entries here once, after the route is known, then read them.
        assert 0 <= map_first <= self.rows-len(ids)
        map_offset = base+self.rows*BF16_HIDDEN_ROW+2*map_first
        map_slots = [(card,core,i) for i in range(map_first,map_first+len(ids))]
        old_maps = [self.map_read[k] for k in map_slots if k in self.map_read]
        saved = self.s.memory(card,2*len(ids),[*deps,*old_maps],'moe.return_map_write',
                              hbm=False,core=core,map_offset=map_offset)
        mapped = self.s.memory(card,2*len(ids),[saved],'moe.return_map_read',hbm=False,core=core,map_offset=map_offset)
        for k in map_slots:
            self.map_read[k] = mapped
        return [mapped,*prior], [(base+first*BF16_HIDDEN_ROW,count*BF16_HIDDEN_ROW)
                                for first,count in contiguous_runs(ids)]

    def mark_received(self, card, ids, visible):
        self.stats['received_rows'] += len(ids)
        if self.early:
            for row in ids:
                self.row_ready[card,row] = visible
        return visible

    def gather(self, card, destinations, deps, meta):
        group = meta['token_offset']//32
        start = group*self.group_rows
        count = meta['token_rows']*6
        key = self.s.context['iteration_id'], self.s.context['layer_id'], card, group
        owners = self.owners.pop(key)
        assert set(owners) == set(range(start,start+count))
        width = BF16_HIDDEN_ROW//len(MAIN)
        assert list(destinations) == [(core,count*width) for core in MAIN]
        if self.early:
            return self.gather_early(card,group,start,count,owners,width,deps,meta)
        by_bank = defaultdict(list)
        for row in range(start,start+count):
            by_bank[owners[row]].append(row)
        reads, messages = [], []
        for bank, ids in by_bank.items():
            if bank is None:
                # Same-card contributions still use the base expert output
                # spool, with its existing column-to-workspace-bank mapping.
                amounts = Counter()
                for core in MAIN:
                    source = self.backing._bank('workspace',core)
                    amounts[source] += len(ids)*width
                    if source != core:
                        messages.append((router(card,source),router(card,core),len(ids)*width))
                reads.extend(self.s.memory(card,n,deps,'moe.return_local_spool_read',hbm=False,core=c)
                             for c,n in amounts.items())
            else:
                for first,n in contiguous_runs(ids):
                    reads.append(self.s.memory(card,n*BF16_HIDDEN_ROW,deps,'moe.return_inbox_read',
                                               hbm=False,core=bank,inbox_offset=self.bases[bank]+first*BF16_HIDDEN_ROW))
                messages.extend((router(card,bank),router(card,c),len(ids)*width) for c in MAIN)
        ready = self.s.join('moe.return_gather_sources_ready',reads)
        self.release[card,group] = ready
        routed = self.s.tree(messages,[ready],'moe.return_inbox_scatter') if messages else ready
        # Each ordered source stream scatters into token-major, expert-rank
        # order. Charge one SRAM transaction per contiguous destination span.
        lengths = Counter(n for ids in by_bank.values() for _,n in contiguous_runs(ids))
        rate = self.s.hw['sram_Bps_per_core']
        first_tick = self.s.hw['sram_first_ticks']
        ticks = sum(freq*(first_tick+(n*width*66_000_000_000+rate-1)//rate) for n,freq in lengths.items())
        writes = []
        for core in MAIN:
            port = f'System/Cards/Card {card}/Die {core//34}/Core {core}/SRAM'
            writes.append(self.s.event('moe.return_inbox_columns',port,[routed],ticks=ticks,
                                       nbytes=count*width,spans=sum(lengths.values()),
                                       workspace_offset_bytes=meta['workspace_offset_bytes']))
        self.stats['gathered_peer_rows'] += count-len(by_bank.get(None,()))
        self.stats['gathered_local_rows'] += len(by_bank.get(None,()))
        return self.s.join('moe.return_combine_columns_ready',writes)

    def gather_early(self, card, group, start, count, owners, width, deps, meta):
        """Drain ready rows in batches of 32, writing each original rank slot."""
        local = [row for row in range(start,start+count) if owners[row] is None]
        remote = sorted(((self.row_ready.pop((card,row)),row) for row in owners if owners[row] is not None),
                        key=lambda item:(item[0].end,item[1]))
        previous = self.combine_release.get((card,group))
        last_remote = remote[-1][0].end if remote else 0
        reads, writes = [], []
        for first in range(0,len(remote),32):
            by_bank = defaultdict(list)
            batch = remote[first:first+32]
            for done,row in batch:
                by_bank[owners[row]].append((row,done))
            source_reads = []
            for bank,records in by_bank.items():
                ids = sorted(row for row,_ in records)
                ready = list(dict.fromkeys(done for _,done in records))
                for offset,n in contiguous_runs(ids):
                    source_reads.append(self.s.memory(
                        card,n*BF16_HIDDEN_ROW,ready,'moe.return_inbox_read',hbm=False,core=bank,
                        inbox_offset=self.bases[bank]+offset*BF16_HIDDEN_ROW))
            reads.extend(source_reads)
            messages = [(router(card,bank),router(card,core),len(records)*width)
                        for bank,records in by_bank.items() for core in MAIN]
            routed = self.s.tree(messages,source_reads,'moe.return_inbox_scatter')
            batch_ids = sorted(row for _,row in batch)
            delivered = self.write_columns(card,start,batch_ids,width,[routed,previous],meta)
            self.stats['early_batches'] += max(event.end for event in delivered) < last_remote
            writes.extend(delivered)
        if local:
            local_moves = [(self.backing._bank('workspace',core),core,len(local)*width) for core in MAIN]
            ready = self.backing.copy(card,local_moves,[*deps,previous],'moe.return_local_spool',
                                      'workspace',copy_local=True,
                                      destination_rows=[row-start for row in local],**meta)
            writes.append(ready)
        self.release[card,group] = self.s.join('moe.return_gather_sources_ready',reads)
        self.stats['gathered_peer_rows'] += len(remote)
        self.stats['gathered_local_rows'] += len(local)
        return self.s.join('moe.return_combine_columns_ready',[*deps,*writes])

    def write_columns(self, card, start, rows, width, deps, meta):
        spans = [(row-start,n) for row,n in contiguous_runs(rows)]
        rate = self.s.hw['sram_Bps_per_core']
        service = sum(self.s.hw['sram_first_ticks']+(n*width*66_000_000_000+rate-1)//rate for _,n in spans)
        return [self.s.event('moe.return_inbox_columns',f'System/Cards/Card {card}/Die {c//34}/Core {c}/SRAM',
                             deps,ticks=service,nbytes=len(rows)*width,
                             column_row_spans=spans,**meta) for c in MAIN]
