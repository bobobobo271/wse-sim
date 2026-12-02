"""Native serialization regression: 2048 same-time completions, fixed data."""
import csv,io,json,subprocess,tempfile,unittest
from pathlib import Path
from .native_trace import Writer

class Native(unittest.TestCase):
    def test_coincident_markers_do_not_exceed_parser_depth(self):
        binary=Path('.references/perfetto/trace_processor_shell').resolve()
        if not binary.exists():self.skipTest('fetch fixed official Trace Processor first')
        resources={'System':{'parent':None,'name':'System'},'System/Dependencies':{'parent':'System','name':'Dependencies'}}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'markers.pftrace';w=Writer(path)
            for i in range(2048):w.event('System/Dependencies','complete',66000,66000,{'event_id':i},resources)
            w.close()
            sql="SELECT 'slices' AS item,COUNT(*) AS n FROM slice UNION ALL SELECT 'depth_errors',value FROM stats WHERE name='slice_max_depth_exceeded'"
            p=subprocess.run([str(binary),'--full-sort',str(path),'-Q',sql],capture_output=True,text=True,check=True)
            result={r['item']:int(r['n']) for r in csv.DictReader(io.StringIO(p.stdout))}
            self.assertEqual(result,{'slices':2048,'depth_errors':0})
if __name__=='__main__':unittest.main()
