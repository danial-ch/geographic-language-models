import csv,json,collections
from pathlib import Path
from .bglm import ROOT
p=ROOT/'results'; files=sorted(p.glob('*_test.jsonl')); data={}; keys=['iou','dice','precision','recall']
for f in files:
 rows=[json.loads(x) for x in f.read_text().splitlines() if x.strip()];name=f.stem;data[name]={r['id']:r for r in rows};fields=sorted({k for r in rows for k in r})
 with (p/(name+'.csv')).open('w',newline='') as out:
  w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(rows)
def stats(name,rows):
 good=[r for r in rows if r.get('status') in ('ok','ok_empty')];result={'method':name,'attempted':len(rows),'evaluated':len(good),'empty_predictions':sum(r['status']=='ok_empty' for r in good),'statuses':json.dumps(dict(collections.Counter(r.get('status') for r in rows)))}
 for k in keys:result['mean_'+k]=sum(r[k] for r in good)/len(good) if good and all(k in r for r in good) else ''
 return result
summary=[stats(name,list(rows.values())) for name,rows in data.items()]
if summary:
 with (p/'summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
if len(data)==3:
 common=set.intersection(*(set(d) for d in data.values()));common={id for id in common if all(data[n][id].get('status') in ('ok','ok_empty') for n in data)}
 paired=[stats(n,[d[id] for id in sorted(common)]) for n,d in data.items()]
 with (p/'matched_summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=paired[0].keys());w.writeheader();w.writerows(paired)
 (p/'matched_ids.txt').write_text(''.join(i+'\n' for i in sorted(common)))
print(json.dumps(summary,indent=2))
