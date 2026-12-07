"""Create examples from completed test JSONL, selecting both best and worst IoUs."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
from .bglm import ROOT
p=argparse.ArgumentParser();p.add_argument('--method',default='clipseg');p.add_argument('--count',type=int,default=3);args=p.parse_args();path=ROOT/'results'/f'{args.method}_test.jsonl';rows=[json.loads(s) for s in path.read_text().splitlines()];rows=sorted([r for r in rows if r.get('status') in ('ok','ok_empty')],key=lambda x:(x['iou'],x['id']));chosen=[('failure',r) for r in rows[:args.count]]+[('best',r) for r in rows[-args.count:]]
for label,r in chosen:
 folder=ROOT/'results'/'masks'/args.method/'test'/r['id'];inp=folder/'input.png'
 if not inp.exists():inp=folder/'combined_input.png'
 fig,ax=plt.subplots(1,3,figsize=(9,3))
 for a,name,f in zip(ax,['Combined references','Target','Prediction'],[inp,folder/'target.png',folder/'prediction.png']):a.imshow(Image.open(f),cmap='gray' if name!='Combined references' else None);a.set_title(name);a.axis('off')
 fig.suptitle(f"{label}: {r['id']} — IoU {r['iou']:.4f}, Dice {r['dice']:.4f}");fig.tight_layout();fig.savefig(ROOT/'plots'/f"{args.method}_{label}_{r['id']}.png",dpi=120);plt.close(fig)
print('Wrote',len(chosen),'panels; failures are the lowest IoUs, not necessarily inference errors.')
