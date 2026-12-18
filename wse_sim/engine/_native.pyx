# distutils: language=c++
# cython: language_level=3
"""Integer time reservation engine for the fixed EP64 event simulator."""
from libcpp.vector cimport vector
from libcpp.string cimport string
from libcpp.queue cimport priority_queue
from libc.stdint cimport int64_t
from libc.math cimport ceil
from collections import defaultdict


ctypedef int64_t Tick
from wse_sim.model.network import DIE_IO as _io_base
cdef int IO_BASE = _io_base


cdef class Done:
    """Immutable completion token. This is deliberately not a tuple of dependencies."""
    cdef readonly Tick id, end

    def __cinit__(self, Tick id, Tick end):
        self.id = id
        self.end = end

    def __eq__(self, other):
        if isinstance(other,Done):
            return self.id == (<Done>other).id and self.end == (<Done>other).end
        # A process can switch reservation engines after importing scheduler.
        from .scheduler import Done as SchedulerDone
        if isinstance(other,SchedulerDone):
            return self.id == other.id and self.end == other.end
        return NotImplemented

    def __hash__(self):
        return hash((self.id,self.end))

    def __repr__(self):
        return f'Done(id={self.id}, end={self.end})'


cdef inline Tick completion(object token) except -1:
    # Tests may construct Python tokens before switching to native mode.
    if isinstance(token,Done):
        return (<Done>token).end
    return token.end


cdef extern from *:
    """
    #include <tuple>
    #include <charconv>
    #include <string>
    static void append_number(std::string& buf, int64_t value) {
        char tmp[24];
        auto end = std::to_chars(tmp, tmp + sizeof(tmp), value).ptr;
        buf.append(tmp, end);
    }
    struct PendingReturn {
        int64_t window, tier, when, rank;
        bool operator<(const PendingReturn& rhs) const {
            return std::tie(window, tier, when, rank) >
                   std::tie(rhs.window, rhs.tier, rhs.when, rhs.rank);
        }
    };
    """
    void append_number(string&, Tick) except +
    cppclass PendingReturn:
        Tick window, tier, when, rank


cdef struct Gap:
    Tick lo
    Tick hi

cdef class Lane:
    cdef object bundle
    cdef bint cube
    cdef vector[Gap] gaps
    cdef Tick tail
    cdef Tick last_ready, last_duration, last_fit
    cdef object key
    cdef object stats
    cdef Tick nbytes, flops, queued, busy, events

    cdef inline void flush(self):
        if not self.events:
            return
        cdef dict row = self.stats
        row['bytes'] += self.nbytes
        row['flops'] += self.flops
        row['queue_ticks'] += self.queued
        row['busy_ticks'] += self.busy
        row['events'] += self.events
        self.nbytes = self.flops = self.queued = self.busy = self.events = 0

    cdef inline int preceding(self, Tick t) noexcept:
        cdef int lo=0, hi=self.gaps.size(), mid
        while lo < hi:
            mid = (lo+hi)//2
            if self.gaps[mid].lo <= t:
                lo = mid+1
            else:
                hi = mid
        return lo-1

cdef class PortLeg:
    """Ordered physical lanes with fixed propagation times, no cached launch."""
    cdef list lanes
    cdef vector[Tick] offsets, flights

    def __cinit__(self):
        self.lanes = []


cdef class NativeReservations:
    cdef bint pe_mode
    cdef dict lanes, port_legs
    cdef list endpoints, tree_lanes
    cdef public object tails
    cdef public bint defer_counters
    cdef public Tick floor, insertions, inserted_ticks, reservations, max_gaps_per_resource, searches

    def __init__(self, tails):
        self.tails = tails
        self.lanes = {}
        self.endpoints = [None]*(64*136)
        self.port_legs = {}
        self.tree_lanes = []

    cdef inline Lane lane(self, object key):
        cdef Lane item = self.lanes.get(key)
        if item is None:
            item = Lane()
            item.tail = self.tails[key]
            item.key = key
            self.lanes[key] = item
            if self.pe_mode and key.endswith(('/Vec','/Cube')) and '/PE ' not in key:
                from wse_sim.model.core import SHARED, PRIVATE
                root=key.rsplit('/',1)[0]+'/'
                item.cube=key.endswith('/Cube')
                units=[self.lane(root+k) for k in SHARED]
                for pe in range(4):
                    for k in PRIVATE:
                        units.append(self.lane(root+f'PE {pe}/'+k))
                item.bundle=tuple(units)
        return item

    @property
    def gaps(self):
        cdef Lane item
        cdef Gap g
        return defaultdict(list, {key:[(g.lo,g.hi) for g in item.gaps] for key,item in self.lanes.items()})

    cdef inline Tick fit(self, Lane item, Tick ready, Tick duration) except -1:
        if ready >= item.tail and ready >= self.floor:
            return ready
        return self.find_gap(item,ready,duration,None)

    cdef Tick find_gap(self, Lane item, Tick ready, Tick duration, object end_at) except -1:
        cdef int i
        cdef Tick start, end
        cdef Gap gap
        if ready < self.floor:
            raise ValueError(f'{item.key}: release {ready} precedes retired history {self.floor}')
        if ready >= item.tail:
            return ready
        self.searches += 1
        i = max(0,item.preceding(ready))
        while i < <int>item.gaps.size():
            gap = item.gaps[i]
            i += 1
            start = max(ready,gap.lo)
            if start >= gap.hi:
                continue
            if end_at is None:
                end = start + duration
            else:
                end = end_at(start)
            if end <= gap.hi:
                return start
        return item.tail

    cdef inline void book(self, Lane item, Tick start, Tick end) except *:
        cdef Tick lo, hi
        cdef int i
        if start < self.floor or end <= start:
            raise ValueError(f'invalid reservation {item.key}: {start}..{end}, floor={self.floor}')
        item.last_duration = 0
        if start >= item.tail:
            lo = max(item.tail,self.floor)
            if start > lo:
                item.gaps.push_back(Gap(lo,start))
            item.tail = end
            if not self.defer_counters:
                self.tails[item.key] = end
        else:
            i = item.preceding(start)
            if i < 0 or end > item.gaps[i].hi:
                raise ValueError(f'overlapping reservation {item.key}: {start}..{end}')
            lo,hi = item.gaps[i].lo,item.gaps[i].hi
            if lo < start:
                item.gaps[i].hi = start
                if end < hi:
                    item.gaps.insert(item.gaps.begin()+i+1,Gap(end,hi))
            elif end < hi:
                item.gaps[i].lo = end
            else:
                item.gaps.erase(item.gaps.begin()+i)
            self.insertions += 1
            self.inserted_ticks += end-start
        self.reservations += 1
        self.max_gaps_per_resource = max(self.max_gaps_per_resource,<Tick>item.gaps.size())

    def publish(self):
        """Expose the latest resource counters and tails at a driver boundary."""
        cdef Lane item
        for item in self.lanes.values():
            self.tails[item.key] = item.tail
            item.flush()

    def first_fit(self,key,Tick earliest,Tick duration,end_at=None):
        return self.find_gap(self.lane(key),earliest,duration,end_at)

    def reserve(self,key,Tick start,Tick end):
        self.book(self.lane(key),start,end)

    def prune(self,Tick frontier):
        cdef Lane item
        cdef int i
        if frontier < self.floor:
            raise ValueError('dependency frontier moved backwards')
        self.floor = frontier
        for item in self.lanes.values():
            item.last_duration = 0
            i = item.preceding(frontier)
            if i < 0:
                continue
            if item.gaps[i].hi > frontier:
                item.gaps[i].lo = frontier
            else:
                i += 1
            if i:
                item.gaps.erase(item.gaps.begin(),item.gaps.begin()+i)

    def summary(self):
        cdef Lane item
        cdef Tick retained = 0
        for item in self.lanes.values():
            retained += item.gaps.size()
        return dict(reservations=self.reservations, backfilled_reservations=self.insertions,
                    backfilled_resource_ticks=self.inserted_ticks, searches=self.searches,
                    max_gaps_per_resource=self.max_gaps_per_resource,
                    retained_gaps=retained,
                    history_frontier=self.floor)

    def window(self, links, Tick ready, Tick active, bint overlap, bint tree=False):
        return self.launch(links,ready,active,overlap,tree), active

    def on_card(self, links, int card):
        cdef int low=card*160, high=low+160, io=IO_BASE+card*4, a,b
        cdef tuple link
        for link in links:
            a,b = link[1],link[2]
            if not ((low<=a<high or io<=a<io+4) and (low<=b<high or io<=b<io+4)):
                return False
        return True

    cdef inline Tick clock_end(self, Tick t, Tick duration, Tick period, Tick opened) except -1:
        # Same zero-offset service clock and inclusive last tick as fabric.py.
        cdef Tick last = (t//period)*opened + min(opened,t%period) + duration - 1
        return (last//opened)*period + last%opened + 1

    def calendar_tree(self, links, Tick ready, Tick active, Tick period, Tick opened):
        # Tree links have zero offset. Recompute the envelope on each candidate
        # gap, even when two successive candidates use the same physical lane.
        cdef Tick start=ready, candidate, shifted
        cdef Lane lane
        cdef Gap gap
        cdef int i
        if ready < self.floor or not 0 < opened <= period or active <= 0:
            raise ValueError('invalid collective reservation')
        while True:
            shifted = start
            for link in links:
                lane = self.lane(link[0])
                if start >= lane.tail:
                    continue
                self.searches += 1
                i = max(0,lane.preceding(start))
                candidate = lane.tail
                while i < <int>lane.gaps.size():
                    gap = lane.gaps[i]
                    i += 1
                    if start < gap.hi and self.clock_end(max(start,gap.lo),active,period,opened) <= gap.hi:
                        candidate = max(start,gap.lo)
                        break
                shifted = max(shifted,candidate)
            if shifted == start:
                return start,self.clock_end(start,active,period,opened)-start
            start = shifted

    cdef tuple bind_leg(self, object side):
        # The scheduler shares each immutable TX list by sender and each
        # RX list by receiver and arrival offset. Keep the list alive so
        # its id cannot be recycled during this scheduler's lifetime.
        cdef PortLeg leg
        key = id(side)
        entry = self.port_legs.get(key)
        if entry is None:
            plans = []
            for port,links in side:
                leg = PortLeg()
                for link in links:
                    leg.lanes.append(self.lane(link[0]))
                    leg.offsets.push_back(link[3])
                    leg.flights.push_back(link[4])
                plans.append((port,leg))
            entry = self.port_legs[key] = (side,tuple(plans))
        return entry[1]

    def bind_ports(self, groups):
        return tuple((self.bind_leg(tx),self.bind_leg(rx)) for tx,rx in groups.values())

    cdef inline Tick port_fit(self, Lane lane, Tick ready, Tick duration) except -1:
        # Alternative server ports repeatedly test the same shared hops.
        # A booking or frontier advance invalidates this one-entry lookup.
        if ready >= lane.tail or ready < self.floor or duration <= 0:
            return self.fit(lane,ready,duration)
        if lane.last_ready == ready and lane.last_duration == duration:
            self.searches += 1
            return lane.last_fit
        lane.last_fit = self.find_gap(lane,ready,duration,None)
        lane.last_ready = ready
        lane.last_duration = duration
        return lane.last_fit

    cdef Tick port_launch(self, PortLeg links, Tick ready, Tick active, bint overlap) except -1:
        cdef Tick start=ready, next_start, offset, duration
        cdef int i
        cdef Lane lane
        while True:
            next_start = start
            for i in range(len(links.lanes)):
                lane = links.lanes[i]
                offset = links.offsets[i]
                duration = active if overlap else active+links.flights[i]
                next_start = max(next_start,self.port_fit(lane,start+offset,duration)-offset)
            if start == next_start:
                return start
            start = next_start

    def port_pair(self, groups, Tick ready, Tick active, Tick latest, bint overlap):
        """Keep first port on equal launch, probing in reference order."""
        cdef tuple outgoing,incoming
        cdef PortLeg links
        cdef Tick when, start, tx, rx
        cdef int port, out_port=-1, in_port=-1
        pair = None
        for outgoing,incoming in groups:
            when = ready
            while when < latest:
                tx = rx = -1
                for port,links in outgoing:
                    start = self.port_launch(links,when,active,overlap)
                    if tx < 0 or start < tx:
                        tx,out_port = start,port
                for port,links in incoming:
                    start = self.port_launch(links,when,active,overlap)
                    if rx < 0 or start < rx:
                        rx,in_port = start,port
                if tx == rx == when:
                    latest,pair = when,(out_port,in_port)
                    break
                when = max(tx,rx)
            if latest == ready:
                break
        return latest,pair

    cdef Tick launch(self, object links, Tick ready, Tick active, bint overlap, bint tree) except -1:
        """Constant service only. Recheck every shifted link at each candidate."""
        cdef Tick launch=ready, next_launch, offset, flight, fit
        cdef Lane item
        while True:
            next_launch = launch
            for link in links:
                item = self.lane(link[0])
                offset = 0 if tree else link[3]
                flight = 0 if tree or overlap else link[4]
                fit = self.fit(item,launch+offset,active+flight)
                next_launch = max(next_launch,fit-offset)
            if next_launch == launch:
                return launch
            launch = next_launch

    def enable_pe(self):
        self.pe_mode = True

    cdef inline Tick issue(self, Lane unit, object stats, Tick ready, Tick dt, Tick f,
                           object rows, int pe) except -1:
        cdef Tick end = self.raw_service(unit,stats,ready,ready,dt,0,f)
        if not self.defer_counters: unit.flush()
        if rows is not None:
            rows.append((unit.key,end-dt,end,ready,f,pe))
        return end

    cdef inline Tick service(self, Lane item, object stats, Tick ready, Tick earliest,
                             Tick duration, Tick nbytes, Tick flops, int kind=1,
                             object workers=None, object rows=None) except -1:
        if item.bundle is None:
            return self.raw_service(item,stats,ready,earliest,duration,nbytes,flops)
        cdef tuple paths = item.bundle
        cdef int pe, n=4, idx
        cdef Tick t, end, done=0, dt, f, charged=0, total=0
        cdef bint explicit = workers is not None and len(workers)>0
        if item.cube:
            kind=0
        elif kind==4:
            kind=1
            n=1
        if explicit:
            if len(workers)!=4 or min(workers)<0:
                raise ValueError(workers)
            total=sum(workers)
            if not total: raise ValueError('empty PE assignment')
        # Shared issue ports, then independent per-PE read, execute, write.
        # TLSU issues do not transfer a second copy of the SRAM payload.
        t=self.issue(paths[0],stats,earliest,40,0,rows,-1)
        t=self.issue(paths[1],stats,t,40,0,rows,-1)
        for pe in range(n):
            if explicit:
                dt=workers[pe]
                if not dt: continue
                f=(flops-charged)*dt//total
                total-=dt
                charged+=f
            else:
                dt=duration
                f=flops//n+(pe<flops%n)
            idx=3+pe*5
            end=self.issue(paths[idx+4],stats,t,40,0,rows,pe)
            end=self.issue(paths[idx+kind],stats,end,dt,f,rows,pe)
            end=self.issue(paths[idx+4],stats,end,40,0,rows,pe)
            done=max(done,end)
        return self.issue(paths[2],stats,done,40,0,rows,-1)

    def pe_event(self,scheduler,key,name,deps,Tick duration,Tick flops,Tick not_before,meta,bint capture):
        from wse_sim.model.core import emit,vector_kind
        cdef Tick ready=0, end, eid=scheduler.count
        cdef Lane item=self.lane(key)
        if capture: deps=tuple(deps)
        for dep in deps:
            if dep is not None: ready=max(ready,completion(dep))
        rows=[] if capture else None
        end=self.service(item,scheduler.stats,ready,max(ready,not_before),duration,0,flops,
                         vector_kind(name),meta.get('vec_worker_ticks'),rows)
        scheduler.count+=1
        if capture: emit(scheduler,rows,name,deps,eid,meta)
        return Done(eid,end)

    cdef inline Tick raw_service(self, Lane item, object stats, Tick ready, Tick earliest,
                             Tick duration, Tick nbytes, Tick flops) except -1:
        # The batch driver only consumes counters after publish().
        cdef Tick start = self.fit(item,earliest,duration)
        self.book(item,start,start+duration)
        if item.stats is None:
            item.stats = stats[item.key]
        item.nbytes += nbytes
        item.flops += flops
        item.queued += start-ready
        item.busy += duration
        item.events += 1
        return start+duration

    cdef tuple endpoint(self, int card, int core):
        if not (0<=card<64 and 0<=core<136):
            raise ValueError('invalid EP64 endpoint')
        cdef int idx = card*136+core
        cdef tuple lanes = self.endpoints[idx]
        if lanes is None:
            key = f'System/Cards/Card {card}/Die {core//34}/Core {core}/'
            lanes = (self.lane(key+'SRAM'),self.lane(key+'Vec'),self.lane(key+'Cube'))
            self.endpoints[idx] = lanes
        return lanes

    def sram(self, scheduler, int card, int core, Tick nbytes, deps):
        cdef Tick ready=0, end, first=scheduler.hw['sram_first_ticks']
        cdef double bw=scheduler.hw['sram_Bps_per_core']
        cdef Lane ram=self.endpoint(card,core)[0]
        for dep in deps:
            if dep is not None:
                ready = max(ready,completion(dep))
        end = self.service(ram,scheduler.stats,ready,ready,
                           max(<Tick>1,first+<Tick>ceil(nbytes*66e9/bw)),nbytes,0)
        if not self.defer_counters: ram.flush()
        scheduler.count += 1
        return Done(scheduler.count-1,end)

    def sram_group(self, scheduler, int card, endpoints, deps, bint join):
        cdef Tick ready=0, end=0, first=scheduler.hw['sram_first_ticks'], size, duration
        cdef double bw=scheduler.hw['sram_Bps_per_core']
        cdef Lane ram
        cdef int core
        stats = scheduler.stats
        for dep in deps:
            if dep is not None:
                ready = max(ready,completion(dep))
        for core,size in endpoints.items():
            if size:
                ram = self.endpoint(card,core)[0]
                duration = first+<Tick>ceil(size*66e9/bw)
                end = max(end,self.service(ram,stats,ready,ready,duration,size,0))
                if not self.defer_counters: ram.flush()
        scheduler.count += len(endpoints)+join
        return Done(scheduler.count-1,max(end,ready))

    def stage(self, scheduler, int card, cores, parts, deps, ledger, bint cube, double rate,
              int launches, outputs, output_bytes, calibrated=None, int kind=1):
        """Reserve every read, compute and writeback, then the logical join."""
        cdef Tick n, f, written, t, dt, finish=0, count=scheduler.count
        cdef int core,i,size=len(cores)
        cdef double bw = scheduler.hw['sram_Bps_per_core']
        cdef Tick first = scheduler.hw['sram_first_ticks']
        cdef Lane ram, vec, mul, unit
        stats = scheduler.stats
        cdef Tick ready=0, work=0, traffic=0
        for dep in deps:
            ready = max(ready,completion(dep))
        if len(parts) != size:
            raise ValueError('stage partition must match the number of cores')
        for i in range(size):
            core = cores[i]
            f,n = parts[i]
            work += f
            traffic += n
            if not f and not n:
                continue
            ram,vec,mul = self.endpoint(card,core)
            if outputs is not None:
                written = outputs[i]
            elif output_bytes is not None:
                written = output_bytes//size + (i < output_bytes%size)
            else:
                written = (n+7)//8
            if calibrated is not None:
                unit = mul if cube else vec
                dt = max(calibrated[i]) if self.pe_mode else calibrated[i]
            elif cube:
                unit = mul
                dt = 640*launches+<Tick>ceil(f*66e9/rate)
            else:
                unit = vec
                # Mirror vector_cost.vector_ticks. The RAM service below
                # already charges the entire input, including both operands.
                dt = 320+<Tick>ceil(f*4*66e9/rate)
            t = self.service(ram,stats,ready,ready,first+<Tick>ceil(n*66e9/bw),n,0)
            t = self.service(unit,stats,t,t,max(<Tick>1,dt),0,f,kind,
                             calibrated[i] if self.pe_mode and calibrated is not None else None)
            t = self.service(ram,stats,t,t,40+<Tick>ceil(written*66e9/bw),written,0)
            if not self.defer_counters: ram.flush()
            if not self.defer_counters: unit.flush()
            count += 3
            finish = max(finish,t)
        ledger['FLOPs'] += work
        ledger['logical_bytes'] += traffic
        ledger['calls'] += 1
        scheduler.count = count+1
        return Done(count,max(finish,ready))

    cdef Tick release(self, object pool, object key) except -1:
        # A queue pop does not change a lease. Reuse its minimum until
        # the next write (including a lease extension) or mask change.
        cdef dict cache = pool.release_cache
        cached = cache.get(key)
        if cached is not None:
            return cached
        cdef list slots = pool.pool.get(key)
        cdef Tick best=-1, t
        cdef int i, first=0
        if slots is None:
            return 0
        if pool.restricted_cores and key[1] in pool.restricted_cores:
            first = pool.count//2
        for i in range(first,len(slots)):
            if slots[i] is None:
                return 0
            t = completion(slots[i])
            if best < 0 or t < best:
                best = t
        cache[key] = best
        return best

    def eligible(self, pool, source, target, Tick ready):
        return max(ready,self.release(pool,source),self.release(pool,target))

    def issue_returns(self, w, queue, Tick window):
        """Same heap order as (window,tier,when,ready,key), fixed endpoints only."""
        cdef priority_queue[PendingReturn] heap
        cdef PendingReturn row
        cdef Tick ready, earliest, requeues=0
        cdef int owner, dest, slot
        pool = w.comm_release
        # Keys uniquely identify owner, bucket and optional fragment. Ranking
        # the immutable suffix once avoids comparing Python tuples on requeue.
        ordered = sorted(queue,key=lambda entry:(entry[3],entry[4]))
        endpoints = []
        for i,entry in enumerate(ordered):
            row.window,row.tier,row.when,row.rank = entry[0],entry[1],entry[2],i
            heap.push(row)
            owner,dest,slot = entry[4][:3]
            endpoints.append(((dest,w.return_sender_core(owner,slot)),
                              (owner,w.return_receiver_core(owner,dest,slot,entry[3]))) if owner!=dest else None)
        issued = {}
        while not heap.empty():
            row = heap.top()
            heap.pop()
            entry = ordered[row.rank]
            pair = endpoints[row.rank]
            if pair is not None:
                ready = entry[3]
                earliest = max(ready,self.release(pool,pair[0]),self.release(pool,pair[1]))
                if earliest > row.when:
                    row.window,row.when = earliest//window,earliest
                    heap.push(row)
                    requeues += 1
                    continue
            key = entry[4]
            owner,dest,slot = key[:3]
            issued[key] = w.moe_return(dest,slot,owner,entry[5],entry[6],**entry[7])
        w.moe_peer_return_stats['credit_requeues'] += requeues
        return issued

    cdef object acquire_slot(self, object pool, object key):
        # Same finite lease rules as CommSlots.get, including pending aliases.
        cdef list slots = pool.pool.get(key)
        cdef int i, first=0, chosen=0
        cdef Tick t, best=-1
        if slots is None:
            slots = [None]*pool.count
            pool.pool[key] = slots
        if key in pool.pending:
            chosen = pool.selected[key]
        else:
            if pool.restricted_cores and key[1] in pool.restricted_cores:
                first = pool.count//2
            for i in range(first,len(slots)):
                if slots[i] is None:
                    chosen = i
                    break
                t = completion(slots[i])
                if best < 0 or t < best:
                    best,chosen = t,i
            pool.selected[key] = chosen
            pool.pending.add(key)
        pool.acquires += 1
        return slots[chosen]

    def gather(self, w, int card, int root, int rows, deps, group, widths, int row_offset):
        """Each non-root shard leases a slot and sends one read into the tree."""
        cdef Tick base=0, ready, t, f, n, packed, root_end=0, last=0
        cdef Tick first=w.h['sram_first_ticks'], traffic=0, outgoing=0, reuses=0
        cdef double rate = w.h.get('vec_bytes_per_cycle',256)*w.h['core_hz']*w.h['vec_efficiency']
        cdef double bw = w.h['sram_Bps_per_core']
        cdef Lane ram, vec, mul
        cdef int core,width
        cdef Tick largest=0
        scheduler = w.s
        pool = w.comm_release
        stats = scheduler.stats
        messages, keys = [], []
        target = card*160+root//34*40+root%34
        if len(group)!=len(widths) or row_offset+rows>w.return_sram_layout['rows']:
            raise ValueError('invalid return shard range')
        for dep in deps:
            base = max(base,completion(dep))
        for core,width in zip(group,widths):
            if width%64:
                raise ValueError('incomplete MX block')
            n = rows*width
            packed = (n//64)*33
            f = 3*n
            traffic += n
            ready = base
            if core != root:
                key = card,core
                if packed < 0 or packed > pool.stride:
                    raise AssertionError('communication slot overflow')
                largest = max(largest,packed)
                old = self.acquire_slot(pool,key)
                if old is not None:
                    reuses += 1
                    ready = max(ready,completion(old))
                keys.append(key)
                messages.append((card*160+core//34*40+core%34,target,packed))
                outgoing += packed
            ram,vec,mul = self.endpoint(card,core)
            t = self.service(ram,stats,ready,ready,first+<Tick>ceil(n*66e9/bw),n,0)
            t = self.service(vec,stats,t,t,320+<Tick>ceil(4*f*66e9/rate),0,f,2)
            t = self.service(ram,stats,t,t,40+<Tick>ceil(packed*66e9/bw),packed,0)
            if core != root:
                t = self.service(ram,stats,t,t,first+<Tick>ceil(packed*66e9/bw),packed,0)
                last = max(last,t)
            else:
                root_end = t
            if not self.defer_counters: ram.flush()
            if not self.defer_counters: vec.flush()
        pool.check(largest)
        assert traffic == rows*10240 and root_end>0
        row = w.ledger['moe.return_mxfp8_pack']
        row['calls'] += len(group)
        row['FLOPs'] += 3*traffic
        row['logical_bytes'] += traffic
        row = w.direct_staging_stats
        row['buffer_reuses'] += reuses
        row['max_buffer_bytes'] = max(row['max_buffer_bytes'],largest)
        # Three services plus a logical join per core and one remote read per sender.
        scheduler.count += 4*len(group)+len(keys)
        gathered = scheduler.tree(messages,[Done(-1,last)],'moe.return_mxfp8_shard_gather')
        for key in keys:
            slots = pool.pool[key]
            index = pool.selected[key]
            if slots[index] is not None and slots[index].end > gathered.end:
                raise AssertionError('lease release moved backwards')
            slots[index] = gathered
            pool.release_cache.pop(key,None)
            pool.pending.discard(key)
        ready = max(root_end,completion(gathered))
        ram = self.endpoint(card,root)[0]
        t = self.service(ram,stats,ready,ready,first+<Tick>ceil(outgoing*66e9/bw),outgoing,0)
        if not self.defer_counters: ram.flush()
        scheduler.count += 1
        return Done(scheduler.count-1,t),outgoing

    def event(self, scheduler, key, deps, Tick duration, Tick nbytes, Tick flops, Tick not_before):
        cdef Tick ready=0, end
        for dep in deps:
            if dep is not None:
                ready = max(ready,completion(dep))
        cdef Lane lane = self.lane(key)
        end = self.service(lane,scheduler.stats,ready,max(ready,not_before),
                           duration,nbytes,flops)
        if not self.defer_counters: lane.flush()
        scheduler.count += 1
        return Done(scheduler.count-1,end)

    def transfer(self, scheduler, links, Tick ready, Tick launch, Tick span,
                 bint overlap, Tick wire, bint retirement, bint capture):
        cdef Tick first=scheduler.count, start, duration, flight, end=0
        cdef Lane item
        cdef dict row
        for hop in links:
            item = self.lane(hop[0])
            start = launch+<Tick>hop[3]
            flight = hop[4]
            duration = span if overlap else span+flight
            if capture and start < item.tail:
                self.searches += 1
            self.book(item,start,start+duration)
            if item.stats is None:
                item.stats = scheduler.stats[item.key]
            item.nbytes += wire
            item.busy += duration
            item.queued += start-ready
            item.events += 1
            if not self.defer_counters: item.flush()
            end = max(end,start+span+flight)
        scheduler.count = first+len(links)+1
        arrived = Done(scheduler.count-1,end)
        if retirement:
            return arrived,Done(first,launch+span+(0 if overlap else <Tick>links[0][4]))
        return arrived

    def reserve_tree(self, scheduler, links, Tick ready, Tick span, bint capture):
        """One lookup per edge for the search and commit of a constant-rate tree."""
        cdef list lanes = self.tree_lanes
        cdef Tick start = ready, candidate
        cdef int i, count = len(links)
        cdef Lane lane
        if len(lanes)<count:
            lanes.extend([None]*(count-len(lanes)))
        candidate = ready
        for i in range(count):
            lane = self.lane(links[i][0])
            lanes[i] = lane
            candidate = max(candidate,self.fit(lane,start,span))
        while candidate!=start:
            start = candidate
            for i in range(count):
                lane = lanes[i]
                candidate = max(candidate,self.fit(lane,start,span))
        return self.tree(scheduler,links,ready,start,span,capture,lanes)

    def tree(self, scheduler, links, Tick ready, Tick start, Tick span, bint capture, list lanes=None):
        cdef Lane item
        cdef Tick end=start+span
        cdef int i
        for i,link in enumerate(links):
            item = self.lane(link[0]) if lanes is None else lanes[i]
            # The traced reference also runs first_fit on the prevalidated
            # window. It counts one search if starting before the tail.
            if capture and start < item.tail:
                self.searches += 1
            self.book(item,start,end)
            if item.stats is None:
                item.stats = scheduler.stats[link[0]]
            item.nbytes += <Tick>link[4]
            item.busy += span
            item.queued += start-ready
            item.events += 1
            if not self.defer_counters: item.flush()
        scheduler.count += len(links)+1
        return Done(scheduler.count-1,end)

    def panels(self, w, card, group, op, tiles, decoded, weights_ready, plan, bint a_prefetch=False, bint overlap=False, bint rotate=False):
        """Execute BF16 or expanded MXFP8 expert panels. Only immutable costs are shared across calls."""
        cdef Lane ram, vec, cube
        cdef Tick count=w.s.count, first=w.h['sram_first_ticks']
        cdef Tick a_ready, pending_write, pending_id
        cdef Tick a_free[2]
        cdef Tick chain[2]
        cdef Tick slot[2]
        cdef Tick chain_id[2]
        cdef Tick slot_id[2]
        cdef Tick wake, b, used, used_id, ar, work, read, conv, write, taken, size
        cdef Tick bp, bb, br, bw, unpack, convert, ab, ticks, output, cast, write_ticks
        cdef int i, j, bank, step, lane, core, col, width, start, phase, slots=len(tiles)
        cdef bint cached, keep
        cdef Tick hits=0, fills=0, hit_bytes=0, fill_bytes=0, saved=0
        cdef Tick weight_ready = (tiles[0][2] if weights_ready is None else weights_ready).end
        cdef Tick finish[2]
        if slots < 1 or slots > 2:
            raise ValueError('expected one or two live expert tiles')
        if overlap and (slots != 1 or not a_prefetch):
            raise ValueError("two output slots require a single prefetched tile")
        finish[0] = finish[1] = 0
        stats = w.s.stats
        columns, totals, ledger, reads, total_packed = plan
        for lane, core in enumerate(group):
            if not columns[lane]:
                continue
            ram,vec,cube = self.endpoint(card,core)
            leases = w.panel_b_leases.setdefault((card,core,tiles[0][0]),[None,None])
            for i in range(2):
                slot[i] = 0 if leases[i] is None else completion(leases[i])
                slot_id[i] = -1 if leases[i] is None else leases[i].id
            for i in range(slots):
                bank,rows,dep = tiles[i]
                last = w.panel_acc_leases.get((card,core,bank))
                chain[i] = completion(dep)
                if last is not None:
                    chain[i] = max(chain[i],completion(last))
                    count += 1
            a_ready = chain[0]
            pending_write = pending_id = -1
            phase = 0
            a_free[0] = a_free[1] = 0
            for col, width, panels, outputs in columns[lane]:
                for step, (start,bp,bb,br,bw,unpack,convert,eligible,activations) in enumerate(panels):
                    j = (phase + step) % 2
                    wake = max(weight_ready,slot[j])
                    keep = decoded is not None and eligible
                    if keep:
                        cache_key = (op,core,col,start)
                        token = decoded.get(cache_key)
                        cached = token is not None
                    else:
                        cached = False
                    if cached:
                        wake = max(wake,completion(token))
                        conv = self.service(ram,stats,wake,wake,first+bw,bb,0)
                        hits += 1
                        hit_bytes += bb
                        saved += unpack
                        count += 1
                    else:
                        read = self.service(ram,stats,wake,wake,first+br,bp,0)
                        conv = self.service(vec,stats,read,read,convert,0,unpack,2)
                        count += 2
                    b = self.service(ram,stats,conv,conv,40+bw,bb,0)
                    count += 1
                    used = -1
                    used_id = -1
                    if keep and not cached:
                        write = self.service(ram,stats,b,b,40+bw,bb,0)
                        used = self.service(ram,stats,write,write,first+bw,bb,0)
                        count += 2
                        used_id = count-1
                        decoded[cache_key] = Done(used_id,used)
                        finish[0] = max(finish[0],used)
                        fills += 1
                        fill_bytes += bb
                    for i in range(slots):
                        ab,read,work,ticks,tail = activations[i]
                        wake = max(a_ready,a_free[j]) if a_prefetch else chain[i]
                        ar = self.service(ram,stats,wake,wake,read,ab,0)
                        wake = max(ar,b)
                        if a_prefetch:
                            wake = max(wake,chain[i])
                        chain[i] = self.service(cube,stats,wake,wake,ticks,0,work)
                        count += 2
                        if a_prefetch:
                            a_free[j] = chain[i]
                        if chain[i] > used:
                            used,used_id = chain[i],count-1
                        if tail:
                            for unit,ticks,size,work in tail:
                                chain[i] = self.service(vec if unit else ram,stats,chain[i],chain[i],ticks,size,work,4)
                                count += 1
                    slot[j],slot_id[j] = used,used_id
                if rotate:
                    phase ^= len(panels) % 2
                for i in range(slots):
                    size,read,output,cast,write_ticks,cast_workers = outputs[i]
                    if size:
                        chain[i] = self.service(ram,stats,chain[i],chain[i],read,size,0)
                        count += 1
                    taken = self.service(vec,stats,chain[i],chain[i],cast,0,output,2,cast_workers)
                    write = self.service(ram,stats,taken,taken,write_ticks,2*output,0)
                    count += 2
                    if overlap:
                        if pending_write > chain[i]:
                            chain[i] = pending_write
                            chain_id[i] = pending_id
                        else:
                            chain_id[i] = -1
                        pending_write, pending_id = write, count-1
                    else:
                        chain[i], chain_id[i] = write, count-1
            if overlap and pending_write > chain[0]:
                chain[0], chain_id[0] = pending_write, pending_id
            if not self.defer_counters: ram.flush()
            if not self.defer_counters: vec.flush()
            if not self.defer_counters: cube.flush()
            for i in range(slots):
                w.panel_acc_leases[card,core,tiles[i][0]] = Done(chain_id[i],chain[i])
                finish[i] = max(finish[i],chain[i])
            for i in range(2):
                leases[i] = Done(slot_id[i],slot[i])
        counters = w.panel_stats
        for name,value in totals.items():
            counters[name] += value
        if hits or fills:
            counters['cache_hits'] += hits
            counters['cache_fills'] += fills
            counters['cache_read_bytes'] += hit_bytes
            counters['cache_write_bytes'] += fill_bytes
            counters['cache_unpack_work_saved'] += saved
        for name, (calls,nbytes,flops) in ledger.items():
            row = w.ledger[op+name]
            row['calls'] += calls
            row['logical_bytes'] += nbytes
            row['FLOPs'] += flops
        # One scale byte per 32 values for each MX operand.
        expanded = 33 if w.routed_fp8 else 64
        unpack_op = '.fp4_to_fp8' if w.routed_fp8 else '.fp4_unpack_scale'
        for name, calls, nbytes, flops in (
                ('.panel_packed_read', reads-hits, total_packed-hit_bytes*17//expanded, 0),
                (unpack_op, reads-hits, 0, total_packed*(32 if w.routed_fp8 else 128)//17-saved),
                ('.cached_panel_read', hits, hit_bytes, 0),
                ('.panel_cache_copy', fills, fill_bytes, 0),
                ('.panel_cache_write', fills, fill_bytes, 0)):
            if calls:
                row = w.ledger[op+name]
                row['calls'] += calls
                row['logical_bytes'] += nbytes
                row['FLOPs'] += flops
        w.s.count = count+slots
        return [Done(count+i,finish[i]) for i in range(slots)]


def encode_trace(tuple row):
    """The compact capture schema consists of eight integers and a list of IDs."""
    cdef string buf
    cdef int i
    buf.reserve(128)
    buf.push_back(91)
    for i in range(8):
        append_number(buf,row[i])
        buf.push_back(44)
    buf.push_back(91)
    for i,value in enumerate(row[8]):
        if i:
            buf.push_back(44)
        append_number(buf,value)
    buf.append(b"]]\n")
    return <bytes>buf


cdef struct Hop:
    int src
    int dst
    int edge
    Tick flight

cdef class MeshRoutes:
    """Lazy table of card-relative paths. No counters, clocks or link keys."""
    cdef vector[vector[Hop]] routes
    cdef Tick local, cross, access

    def __init__(self, hw):
        self.routes.resize(160*160)
        self.local = hw['link_local_ticks']
        self.cross = hw['link_die_ticks']
        self.access = hw.get('die_io_link_ticks',self.local)

    cdef void build(self, s, int src, int dst) except *:
        cdef int a,b,d
        cdef Hop hop
        for a,b in s.route(src,dst):
            if 0<=a<160 and 0<=b<160:
                d = {1:0,-1:1,8:2,-8:3,40:4,-40:5}[b-a]
                hop.edge = a*6+d
                hop.flight = self.cross if d>=4 else self.local
            elif IO_BASE<=a<IO_BASE+4 and IO_BASE<=b<IO_BASE+4:
                hop.edge = 1280+(a-IO_BASE)*4+b-IO_BASE
                hop.flight = self.cross
            elif 0<=a<160 and b==IO_BASE+a//40:
                hop.edge,hop.flight = 960+a,self.access
            elif 0<=b<160 and a==IO_BASE+b//40:
                hop.edge,hop.flight = 1120+b,self.access
            else:
                raise ValueError('invalid card-relative route')
            hop.src,hop.dst = a,b
            self.routes[src*160+dst].push_back(hop)


def mesh_plan(s, messages, bint broadcast, bint distinct):
    """Accumulate on-card link traffic in first-encounter order.

    Use the topology's original route and link attributes. Each directed
    mesh edge maps to a source router and one of six directions. The
    direct topology adds 160 TX and 160 RX slots plus a 4x4 die matrix.
    """
    cdef Tick totals[1296]
    cdef Tick wires[1296]
    cdef Tick source_bytes[160]
    cdef unsigned long long seen[1296][3]
    cdef int order[1296]
    cdef int frm[1296]
    cdef int to[1296]
    cdef int src, dst, a, b, i, k, node, nlinks=0, lo=10240, hi=0
    cdef int base, route_index, j
    cdef MeshRoutes routes
    cdef Hop hop
    cdef unsigned long long mask=0
    cdef Tick n, flight, longest=0, active=0, service, wire, payload=0
    cdef double bandwidth
    cdef list links=[]
    if not messages or (distinct and not broadcast):
        return s._make_tree_plan(messages,broadcast,distinct)
    base = (messages[0][0]//160)*160
    if base<0 or base>=10240:
        return s._make_tree_plan(messages,broadcast,distinct)
    routes = getattr(s,'_mesh_routes',None)
    if routes is None:
        from wse_sim.model.network import path, direct_path
        if s.route is not path and s.route is not direct_path:
            return s._make_tree_plan(messages,broadcast,distinct)
        routes = s._mesh_routes = MeshRoutes(s.hw)
    cdef int io_offset = (base//160)*4
    for i in range(1296):
        totals[i]=0
    if distinct:
        for i in range(160):
            source_bytes[i]=0
    for src,dst,n in messages:
        if n<=0:
            continue
        if not (base<=src<base+160 and base<=dst<base+160):
            return s._make_tree_plan(messages,broadcast,distinct)
        lo=min(lo,src)
        hi=max(hi,dst)
        node=src-base
        if distinct:
            if source_bytes[node]==0:
                payload+=n
                source_bytes[node]=n
            elif source_bytes[node]!=n:
                raise ValueError('a multicast source must send the same block to each target')
            mask=(<unsigned long long>1) << (node%64)
        elif broadcast:
            payload=max(payload,n)
        else:
            payload+=n
        flight=0
        if src==dst:
            continue
        route_index=node*160+dst-base
        if routes.routes[route_index].empty():
            routes.build(s,node,dst-base)
        for j in range(routes.routes[route_index].size()):
            hop=routes.routes[route_index][j]
            k=hop.edge
            a=hop.src+(io_offset if hop.src>=IO_BASE else base)
            b=hop.dst+(io_offset if hop.dst>=IO_BASE else base)
            if totals[k]==0:
                frm[k],to[k]=a,b
                order[nlinks]=k
                nlinks+=1
                if distinct:
                    wires[k]=0
                    seen[k][0]=seen[k][1]=seen[k][2]=0
            flight+=hop.flight
            if distinct:
                if not (seen[k][node//64]&mask):
                    seen[k][node//64]|=mask
                    totals[k]+=n
                    wires[k]+=((n+51)//52)*64
            elif broadcast:
                totals[k]=max(totals[k],n)
            else:
                totals[k]+=n
        longest=max(longest,flight)
    if not nlinks:
        return (),0,0,0,0
    for i in range(nlinks):
        k=order[i]
        a,b=frm[k],to[k]
        key,bandwidth,_=s.link(a,b)
        n=totals[k]
        wire=wires[k] if distinct else ((n+51)//52)*64
        service=<Tick>ceil(wire*66e9/bandwidth)
        active=max(active,service)
        links.append((key,a,b,n,wire,service))
    return tuple(links),active+longest,payload,lo,hi
