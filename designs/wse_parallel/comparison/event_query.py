"""Look up a native trace event_id in the layer-sharded full event records."""
import argparse,gzip,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--trace',required=True,type=Path);p.add_argument('--layer',type=int,required=True);p.add_argument('--event-id',type=int,required=True);a=p.parse_args()
    with gzip.open(a.trace/'events'/f'layer_{a.layer:02d}.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line)
            if row['event_id']==a.event_id:
                row['start_ns']=row['start_tick']/66;row['end_ns']=row['end_tick']/66
                print(json.dumps(row,indent=2));return
    raise SystemExit('event_id not present in the specified layer')
if __name__=='__main__':main()
