import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPSegProcessor,CLIPSegForImageSegmentation
from .bglm import ROOT,metrics,prepare_run
prepare_run()
p=CLIPSegProcessor.from_pretrained('CIDAS/clipseg-rd64-refined',revision='999e0328d9e10b484360c477313983f9afdd7050');m=CLIPSegForImageSegmentation.from_pretrained('CIDAS/clipseg-rd64-refined',revision='999e0328d9e10b484360c477313983f9afdd7050').eval();device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu');m.to(device)
a=np.zeros((256,256),bool);b=a.copy();gap=a.copy();a[85:170,30:95]=1;b[85:170,160:225]=1;gap[85:170,95:160]=1
single=np.full((256,256,3),255,np.uint8);single[a]=[220,55,55];both=single.copy();both[b]=[45,95,220]
cases=[('single_red',single,'Segment the red square.',a),('select_red',both,'Segment the red square.',a),('select_blue',both,'Segment the blue square.',b),('gap',both,'Segment the gap between the red square and the blue square.',gap)];result=[]
for name,img,text,target in cases:
 with torch.no_grad():
  inputs=p(text=[text],images=[Image.fromarray(img)],return_tensors='pt').to(device);logits=m(**inputs).logits;logits=F.interpolate(logits.reshape(1,1,*logits.shape[-2:]),size=(256,256),mode='bilinear',align_corners=False)[0,0];prob=logits.sigmoid().float().cpu().numpy()
 finite=bool(np.isfinite(prob).all());pred=prob>=.5; iou,dice=metrics(pred,target) if finite else (None,None);result.append(dict(control=name,prompt=text,finite=finite,predicted_pixels=int(pred.sum()),iou=iou,dice=dice));print(result[-1],flush=True)
(ROOT/'results/clipseg_synthetic_controls.json').write_text(json.dumps(result,indent=2))
