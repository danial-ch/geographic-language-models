#!/usr/bin/env python3
"""GCDP Between audit, reference-only rasterization and CLIPSeg evaluation."""
import argparse,csv,hashlib,json,re,collections,sys,platform,traceback,os
from pathlib import Path
import numpy as np
from PIL import Image
from shapely.geometry import shape,box
from shapely.errors import GEOSException
from rasterio.features import rasterize
from rasterio.transform import from_bounds

ROOT=Path(os.environ.get("BGLM_RUN_DIR", "runs/default")).expanduser().resolve()

def prepare_run():
 (ROOT/"results").mkdir(parents=True, exist_ok=True)
 (ROOT/"plots").mkdir(parents=True, exist_ok=True)
FIELDS=['id','operator','reference_count','feature_ids','text','split','eligible','reason','ref1_valid','ref2_valid','target_valid','target_clipped','target_empty_raster','ref1_empty_raster','ref2_empty_raster','target_coverage']
def read(path): return path.read_text(encoding='utf-8').strip()
def split(id):
 n=int(hashlib.sha256(('bglm-2026-v1:'+id).encode()).hexdigest()[:12],16)/16**12
 return 'train' if n<.8 else ('validation' if n<.9 else 'test')
def getdata(base,id):
 g=json.loads((base/'geojson'/f'{id}.geojson').read_text()); t=read(base/'text'/f'{id}.txt'); c=read(base/'code'/f'{id}.txt')
 return g,t,c
def process(g,text,code,size=256):
 ids=[f.get('properties',{}).get('id') for f in g.get('features',[])]; op=code.split('(')[0]; refs=[i for i in ids if i!='TARGET']; reasons=[]
 if op!='Between': reasons.append('not_between')
 if sorted(refs)!=['LOCATION_1','LOCATION_2']: reasons.append('not_exactly_two_named_references')
 if ids.count('TARGET')!=1: reasons.append('target_count_not_one')
 if not all(re.search(r'\b'+x+r'\b',text) for x in ['LOCATION_1','LOCATION_2','TARGET']): reasons.append('placeholder_mismatch')
 if op=='Between' and not re.fullmatch(r'Between\(\s*LOCATION_1\s*,\s*LOCATION_2\s*\)',code): reasons.append('unexpected_operator_arguments')
 if reasons:return None,reasons,{}
 geoms=[]
 for name in ['LOCATION_1','LOCATION_2','TARGET']:
  try:
   raw=g['features'][ids.index(name)]['geometry']; geo=shape(raw) if raw else None
   if geo is None: reasons.append(name+'_missing'); geoms.append(None); continue
   if geo.is_empty: reasons.append(name+'_empty'); geoms.append(None); continue
   if not geo.is_valid: reasons.append(name+'_invalid'); geoms.append(None); continue
   if geo.geom_type not in ('Polygon','MultiPolygon'): reasons.append(name+'_nonpolygon'); geoms.append(None); continue
   if not np.isfinite(geo.bounds).all(): reasons.append(name+'_nonfinite');geoms.append(None);continue
   geoms.append(geo)
  except Exception: reasons.append(name+'_unreadable');geoms.append(None)
 flags={k+'_valid':int(geoms[i] is not None) for i,k in enumerate(['ref1','ref2','target'])}
 if reasons:return None,reasons,flags
 a,b,t=geoms; x0=min(a.bounds[0],b.bounds[0]); y0=min(a.bounds[1],b.bounds[1]); x1=max(a.bounds[2],b.bounds[2]); y1=max(a.bounds[3],b.bounds[3]); side=max(x1-x0,y1-y0)*1.4
 if side<=0: return None,['degenerate_reference_extent'],flags
 cx=(x0+x1)/2;cy=(y0+y1)/2; bounds=(cx-side/2,cy-side/2,cx+side/2,cy+side/2)
 trans=from_bounds(*bounds,size,size)
 masks=[rasterize([(geo,1)],out_shape=(size,size),transform=trans,fill=0,dtype='uint8') for geo in geoms]
 window=box(*bounds); clipped=not window.covers(t); coverage=t.intersection(window).area/t.area if t.area else 0
 flags.update(target_clipped=int(clipped),target_coverage=coverage,ref1_empty_raster=int(not masks[0].any()),ref2_empty_raster=int(not masks[1].any()),target_empty_raster=int(not masks[2].any()))
 for name,m in zip(['LOCATION_1','LOCATION_2','TARGET'],masks):
  if not m.any(): reasons.append(name+'_empty_raster')
 if reasons:return None,reasons,flags
 return (masks,bounds),[],flags

def audit(args):
 prepare_run()
 base=Path(args.data); evidence=[str(p.relative_to(base)) for p in base.rglob('*') if p.is_file() and (('split' in p.name.lower()) or (p.stem.lower() in ('train','test','valid','validation','dev'))) and not any(x in p.parts for x in ('geojson','text','code'))];
 if evidence: raise RuntimeError('Possible official split metadata found; inspect and implement it before hash splitting: '+str(evidence[:40]))
 files={d:{p.stem for p in (base/d).glob('*') if p.is_file() and not p.name.startswith('.')} for d in ['text','code','geojson']}; ids=sorted(set.union(*files.values())); rows=[];counts=collections.Counter()
 for i,id in enumerate(ids):
  row={'id':id,'split':split(id)}; missing=[d for d in files if id not in files[d]]
  if missing: row.update(eligible=0,reason='missing_files:'+','.join(missing)); rows.append(row);continue
  try:
   g,t,c=getdata(base,id); f=g.get('features',[]); names=[x.get('properties',{}).get('id') for x in f]; op=c.split('(')[0]; row.update(operator=op,reference_count=len([x for x in names if x!='TARGET']),feature_ids='|'.join(str(x) for x in names),text=t)
   result,reasons,flags=process(g,t,c,args.size); row.update(flags); row['eligible']=int(result is not None); row['reason']='|'.join(reasons)
  except Exception as e:row.update(eligible=0,reason='parse_error:'+type(e).__name__)
  rows.append(row)
  if (i+1)%5000==0:print('audited',i+1,flush=True)
 out=ROOT/'results';out.mkdir(exist_ok=True,parents=True)
 with (out/'inventory.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore');w.writeheader();w.writerows(rows)
 summary={'files':{k:len(v) for k,v in files.items()},'unique_ids':len(ids),'operators':dict(collections.Counter(r.get('operator','missing') for r in rows)),'reference_counts':dict(collections.Counter(str(r.get('reference_count','unknown')) for r in rows)),'eligible':sum(int(r['eligible']) for r in rows),'eligible_by_split':dict(collections.Counter(r['split'] for r in rows if r['eligible'])),'excluded_reasons':dict(collections.Counter(r['reason'] for r in rows if not r['eligible'])),'eligible_clipped_targets':sum(int(r.get('target_clipped',0)) for r in rows if r['eligible']),'eligible_coverage_below_99pct':sum(float(r.get('target_coverage',0))<.99 for r in rows if r['eligible']),'grid_size':args.size}
 (out/'audit.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
 plot_examples(base,rows,args.size)
def images(masks):
 a,b,_=masks; rgb=np.full((*a.shape,3),255,dtype=np.uint8);rgb[a.astype(bool)]=[220,55,55];rgb[b.astype(bool)]=[45,95,220];rgb[(a&b).astype(bool)]=[150,55,160]
 aa=np.full_like(rgb,255);bb=aa.copy();aa[a.astype(bool)]=[220,55,55];bb[b.astype(bool)]=[45,95,220];return rgb,aa,bb
def prompt(t):return 'Segment the target region: '+re.sub(r'\bLOCATION_2\b','the blue reference',re.sub(r'\bLOCATION_1\b','the red reference',t.replace('TARGET','the target region')))+'.'
def plot_examples(base,rows,size):
 import matplotlib.pyplot as plt
 selected=[r for r in rows if r['eligible'] and r['split']=='test'][:6]
 for row in selected:
  result,_,_=process(*getdata(base,row['id']),size);masks,bounds=result; rgb,_,_=images(masks)
  fig,ax=plt.subplots(1,2,figsize=(8,4));ax[0].imshow(rgb);ax[0].set_title('Input: red A, blue B');ax[1].imshow(rgb);ax[1].imshow(np.ma.masked_where(~masks[2].astype(bool),masks[2]),alpha=.55,cmap='summer',vmin=0,vmax=1);ax[1].set_title('Target overlay (score only)');
  for a in ax:a.axis('off')
  fig.suptitle(row['id']+': '+row['text'],fontsize=9);fig.tight_layout();fig.savefig(ROOT/'plots'/f"{row['id']}_alignment.png",dpi=120);plt.close(fig)
def metrics(p,t):
 p=np.asarray(p,dtype=bool);t=np.asarray(t,dtype=bool);inter=int((p&t).sum());union=int((p|t).sum());den=int(p.sum()+t.sum());return (inter/union if union else 1.,2*inter/den if den else 1.)
def pixel_metrics(pred,target):
 p=np.asarray(pred,dtype=bool);t=np.asarray(target,dtype=bool);tp=int((p&t).sum());fp=int((p&~t).sum());fn=int((~p&t).sum())
 return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.}
def evaluate(args):
 prepare_run()
 import torch
 from transformers import CLIPSegProcessor,CLIPSegForImageSegmentation
 import torch.nn.functional as F
 base=Path(args.data);out=ROOT/'results';audit_info=json.loads((out/'audit.json').read_text());
 if audit_info.get('grid_size') != args.size:raise RuntimeError('Grid size differs from audit. Use a fresh run directory and re-audit.')
 config_path=out/f'clipseg_{args.split}.config.json';config={'data':str(base.resolve()),'size':args.size,'threshold':args.threshold,'checkpoint':args.checkpoint,'revision':args.revision,'split':args.split};
 if config_path.exists() and json.loads(config_path.read_text())!=config:raise RuntimeError('Resume configuration mismatch; use a fresh results directory')
 if not config_path.exists() and (out/f'clipseg_{args.split}.jsonl').exists():raise RuntimeError('Existing results lack a configuration manifest; use a fresh results directory')
 config_path.write_text(json.dumps(config,indent=2));rows=list(csv.DictReader((out/'inventory.csv').open()));chosen=[r for r in rows if r['eligible']=='1' and r['split']==args.split];chosen=chosen[:args.limit] if args.limit else chosen
 path=out/f'clipseg_{args.split}.jsonl';done={json.loads(x)['id'] for x in path.read_text().splitlines()} if path.exists() else set()
 print('Loading CLIPSeg...',flush=True);proc=CLIPSegProcessor.from_pretrained(args.checkpoint,revision=args.revision);model=CLIPSegForImageSegmentation.from_pretrained(args.checkpoint,revision=args.revision).eval();device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu');model.to(device); print('device',device,flush=True)
 for row in chosen:
  if row['id'] in done:continue
  rec={'id':row['id'],'method':'clipseg','split':args.split,'threshold_probability':args.threshold}
  try:
   (masks,bounds),reasons,flags=process(*getdata(base,row['id']),args.size); rgb,_,_=images(masks); inp=proc(text=[prompt(row['text'])],images=[Image.fromarray(rgb)],padding=True,return_tensors='pt').to(device)
   with torch.no_grad():logits=model(**inp).logits; logits=F.interpolate(logits.reshape(1,1,*logits.shape[-2:]),size=masks[2].shape,mode='bilinear',align_corners=False)[0,0];prob=logits.sigmoid().float().cpu().numpy()
   if not np.isfinite(prob).all():rec['status']='nonfinite'
   else:
    pred=prob>=args.threshold; maskdir=ROOT/'results'/'masks'/'clipseg'/args.split/row['id'];maskdir.mkdir(parents=True,exist_ok=True);Image.fromarray(pred.astype('uint8')*255).save(maskdir/'prediction.png');Image.fromarray(masks[2]*255).save(maskdir/'target.png');Image.fromarray(rgb).save(maskdir/'input.png');rec.update(pixel_metrics(pred,masks[2]));rec.update(status='ok_empty' if not pred.any() else 'ok',iou=metrics(pred,masks[2])[0],dice=metrics(pred,masks[2])[1],target_clipped=flags['target_clipped'],target_coverage=flags['target_coverage'])
    if len(done)<6:
     import matplotlib.pyplot as plt
     fig,ax=plt.subplots(1,3,figsize=(9,3));ax[0].imshow(rgb);ax[1].imshow(masks[2],cmap='gray');ax[2].imshow(pred,cmap='gray');
     for a,title in zip(ax,['Input','Target','CLIPSeg prediction']):a.set_title(title);a.axis('off')
     fig.suptitle(row['id']);fig.tight_layout();fig.savefig(ROOT/'plots'/f"{row['id']}_clipseg.png");plt.close(fig)
  except Exception as e:rec.update(status='inference_failure',error=repr(e))
  with path.open('a') as f:f.write(json.dumps(rec)+'\n')
  done.add(row['id']);print(row['id'],rec['status'],flush=True)
 summarize(path)
def summarize(path):
 rows=[json.loads(x) for x in path.read_text().splitlines()];ok=[r for r in rows if r['status'] in ('ok','ok_empty')];s={'attempted':len(rows),'statuses':dict(collections.Counter(r['status'] for r in rows)),'evaluated':len(ok),'mean_iou':float(np.mean([r['iou'] for r in ok])) if ok else None,'mean_dice':float(np.mean([r['dice'] for r in ok])) if ok else None};path.with_suffix('.summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['audit','evaluate']);p.add_argument('--data',required=True);p.add_argument('--size',type=int,default=256);p.add_argument('--split',choices=['train','validation','test'],default='test');p.add_argument('--limit',type=int,default=0);p.add_argument('--threshold',type=float,default=.5);p.add_argument('--checkpoint',default='CIDAS/clipseg-rd64-refined');p.add_argument('--revision',default='999e0328d9e10b484360c477313983f9afdd7050');args=p.parse_args();globals()[args.action](args)
