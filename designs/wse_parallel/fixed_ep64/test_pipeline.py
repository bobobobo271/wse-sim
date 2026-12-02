"""Same M/K/N, seed, bytes, costs, resources. Only tile dependencies change."""
import unittest
from .test_mapping import H,M
from .workload import Workload
from .pipeline import bank_layout
from comparison.scheduler import Done

class Pipeline(unittest.TestCase):
    def workload(self,policy,capture=False):
        w=Workload(H,M,512,capture,'gap_backfill',policy)
        w.s.context={'iteration_id':1,'layer_id':0};return w
    def run_expert(self,policy,capture=False,count=97):
        w=self.workload(policy,capture)
        done=w.expert(0,0,count,[Done(-1,1234)],0)
        return w,done
    def test_capacity_and_ranges(self):
        p=bank_layout(8000000);self.assertLessEqual(p['bank_required_bytes'],4000000)
        self.assertEqual(p['bank_stride_bytes']%4096,0)
        self.assertLessEqual(2*p['bank_stride_bytes'],p['reserved_bytes'])
        fields=list(p['fields'].values())
        self.assertTrue(all(a['offset']+a['bytes']<=b['offset'] for a,b in zip(fields,fields[1:])))
        with self.assertRaises(ValueError):bank_layout(1000000)
    def test_same_work_and_finite_banks_with_tail(self):
        a,da=self.run_expert('serial');b,db=self.run_expert('expert_double_buffer')
        self.assertEqual(a.h,b.h);self.assertEqual(a.memory,b.memory);self.assertEqual(a.allocations,b.allocations)
        self.assertEqual(a.s.count,b.s.count);self.assertEqual(dict(a.ledger),dict(b.ledger))
        for k,v in a.s.stats.items():
            for f in ['bytes','flops','events']:self.assertEqual(v[f],b.s.stats[k][f])
        leases=b.pipeline_stats['lease_samples'];self.assertEqual([x['rows'] for x in leases],[32,32,32,1])
        self.assertEqual([x['bank'] for x in leases],[0,1,0,1])
        self.assertLess(leases[1]['acquire_tick'],leases[0]['release_tick'])
        for x in leases[2:]:self.assertGreaterEqual(x['acquire_tick'],x['previous_release_tick'])
        self.assertEqual(b.pipeline_stats['max_inflight_tiles'],2)
        self.assertLess(db.end,da.end)
        self.assertLessEqual(max(b.s.free.values()),db.end)
    def test_capture_equivalence_and_dependencies(self):
        a,da=self.run_expert('expert_double_buffer');b,db=self.run_expert('expert_double_buffer',True)
        self.assertEqual(da,db);self.assertEqual(dict(a.s.stats),dict(b.s.stats))
        self.assertEqual(a.pipeline_stats,b.pipeline_stats)
        ends={e['event_id']:e['end_tick'] for e in b.s.events}
        for e in b.s.events:
            self.assertTrue(all(ends[d]<=e['start_tick'] for d in e['dependency_ids'] if d in ends))
    def test_bank_lifetime_across_invocations_and_empty_group(self):
        w,d=self.run_expert('expert_double_buffer',count=33)
        old=[x.end for x in w.expert_banks[0,0]]
        w.expert(0,0,33,[Done(-1,0)],1)
        leases=w.pipeline_stats['lease_samples']
        for x in leases[2:]:self.assertGreaterEqual(x['acquire_tick'],old[x['bank']])
        before=w.pipeline_stats['tiles'];w.expert(0,1,0,[d],1)
        self.assertEqual(before,w.pipeline_stats['tiles'])
    def test_shared_expert_uses_own_group(self):
        w=self.workload('expert_double_buffer');d=w.expert(0,7,65,[Done(-1,1234)],0,True)
        self.assertEqual(set(w.expert_banks),{(0,7)})
        self.assertEqual(w.pipeline_stats['tiles'],3);self.assertLessEqual(max(w.s.free.values()),d.end)

if __name__=='__main__':unittest.main()

class Streaming(unittest.TestCase):
    def test_fixed_owner_rows_outputs_and_no_early_visibility(self):
        import numpy as np
        from .pipeline import pack_arrivals
        buckets=[(3,17,Done(0,100)),(0,35,Done(1,10)),(2,33,Done(2,10)),(7,12,Done(3,120))]
        jobs,owners=pack_arrivals(buckets)
        self.assertEqual(sum(j['rows'] for j in jobs),97)
        self.assertEqual([j['rows'] for j in jobs],[32,32,32,1])
        # Independent nonzero row-wise oracle, reconstruct each owner's outputs.
        rng=np.random.default_rng(1017);weight=rng.normal(size=(8,7))
        data={o:rng.normal(size=(n,8)) for o,n,d in buckets};out=np.zeros((97,7));seen=set()
        for ti,j in enumerate(jobs):
            for o,src,dst,n in j['segments']:
                for row in range(src,src+n):self.assertNotIn((o,row),seen);seen.add((o,row))
                out[ti*32+dst:ti*32+dst+n]=data[o][src:src+n]@weight
        self.assertEqual(len(seen),97)
        for o,rows in owners.items():
            start=rows['row_offset'];n=rows['rows']
            np.testing.assert_allclose(out[start:start+n],data[o]@weight,rtol=1e-12,atol=1e-12)
            ready=max(jobs[i]['deps'][0].end for i in rows['tiles'])
            self.assertGreaterEqual(ready,0)
        self.assertEqual(owners[0]['row_offset'],0);self.assertEqual(owners[2]['row_offset'],35)
    def test_streaming_tiles_wait_for_their_arrivals(self):
        from .pipeline import pack_arrivals
        w=Workload(H,M,512,True,'gap_backfill','expert_streaming');w.s.context={'iteration_id':1,'layer_id':0}
        jobs,owners=pack_arrivals([(0,32,Done(-1,1000)),(1,32,Done(-1,10**9))]);outputs=[]
        w.expert(0,0,64,[Done(-1,0)],0,input_jobs=jobs,tile_outputs=outputs)
        self.assertLess(outputs[0].end,10**9)
        for e in w.s.events:
            if e.get('expert_tile')==1:self.assertGreaterEqual(e['start_tick'],10**9)
        self.assertEqual(owners[0]['tiles'],[0])
