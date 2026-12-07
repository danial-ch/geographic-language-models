"""Experimental LISA-7B inference adapter. Run from official LISA checkout on CUDA.
Unverified until the synthetic controls succeed on the target environment.
"""
import argparse,csv,json,sys,collections
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer,CLIPImageProcessor
from model.LISA import LISAForCausalLM
from model.llava import conversation as convlib
from model.llava.mm_utils import tokenizer_image_token
from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.utils import DEFAULT_IMAGE_TOKEN,DEFAULT_IM_START_TOKEN,DEFAULT_IM_END_TOKEN,IMAGE_TOKEN_INDEX
from .bglm import ROOT,getdata,process,images,prompt,metrics,pixel_metrics,prepare_run

def load():
 name='xinlai/LISA-7B-v1'; tok=AutoTokenizer.from_pretrained(name,model_max_length=2048,padding_side='right',use_fast=False);tok.pad_token=tok.unk_token
 ids=tok('[SEG]',add_special_tokens=False).input_ids
 if len(ids)!=1:raise RuntimeError(f'[SEG] expected one token; got {ids}')
 model=LISAForCausalLM.from_pretrained(name,low_cpu_mem_usage=True,vision_tower='openai/clip-vit-large-patch14',seg_token_idx=ids[0],torch_dtype=torch.bfloat16)
 model.config.eos_token_id=tok.eos_token_id;model.config.bos_token_id=tok.bos_token_id;model.config.pad_token_id=tok.pad_token_id
 model.get_model().initialize_vision_modules(model.get_model().config);model=model.bfloat16().cuda().eval()
 model.get_model().visual_model.float() # SAM branch avoids fp16/bf16 numerical overflow
 return tok,model,CLIPImageProcessor.from_pretrained(model.config.vision_tower),ids[0]

def infer(tok,model,processor,seg_id,imgs,question,feature='mean'):
 assert len(imgs) in (1,2)
 prefix='\n'.join((('Map' if len(imgs)==1 else ('Reference A (red)' if i==0 else 'Reference B (blue)'))+': '+DEFAULT_IM_START_TOKEN+DEFAULT_IMAGE_TOKEN+DEFAULT_IM_END_TOKEN) for i in range(len(imgs)))
 conv=convlib.conv_templates['llava_v1'].copy();conv.messages=[];conv.append_message(conv.roles[0],prefix+'\n'+question);conv.append_message(conv.roles[1],'')
 input_ids=tokenizer_image_token(conv.get_prompt(),tok,return_tensors='pt').unsqueeze(0).cuda();assert (input_ids==IMAGE_TOKEN_INDEX).sum().item()==len(imgs)
 clip=torch.stack([processor.preprocess(x,return_tensors='pt')['pixel_values'][0] for x in imgs]).cuda().bfloat16()
 transform=ResizeLongestSide(1024); sam=[];sizes=[]
 for img in imgs:
  img=transform.apply_image(img);sizes.append(img.shape[:2]);x=torch.from_numpy(img).permute(2,0,1).float().cuda();x=(x-torch.tensor([123.675,116.28,103.53],device='cuda')[:,None,None])/torch.tensor([58.395,57.12,57.375],device='cuda')[:,None,None];sam.append(F.pad(x,(0,1024-x.shape[-1],0,1024-x.shape[-2])))
 with torch.no_grad():
  # Official LLaVA consumes image_features in the same order as image placeholders.
  encoded=model.encode_images(clip);assert encoded.shape[0]==len(imgs);patches=encoded.shape[1]
  if len(imgs)==2:
   for i in range(2):
    one=model.encode_images(clip[i:i+1])[0]
    if not torch.allclose(encoded[i].float(),one.float(),atol=.03,rtol=.03):raise RuntimeError('batched CLIP feature order/consistency check failed')
  out=model.generate(images=clip,input_ids=input_ids,max_new_tokens=64,num_beams=1,output_hidden_states=True,return_dict_in_generate=True)
  seq=out.sequences[0];positions=(seq==seg_id).nonzero().flatten().tolist()
  if not positions:return None,{'status':'missing_seg','output':tok.decode(seq[seq>=0],skip_special_tokens=False)}
  if len(positions)!=1:return None,{'status':'multiple_seg','count':len(positions)}
  hidden=out.hidden_states[-1];
  if isinstance(hidden,(tuple,list)):hidden=hidden[-1]
  # [SEG] uses the preceding hidden state, as in official evaluate. Each image token
  # becomes `patches` embeddings; count only image tokens before that position.
  pos=positions[0];offset=int((seq[:pos]==IMAGE_TOKEN_INDEX).sum())*(patches-1);index=pos-1+offset
  if hidden.ndim!=3 or index>=hidden.shape[1]:return None,{'status':'alignment_failure','hidden_shape':list(hidden.shape),'index':index,'patches':patches}
  emb=model.model.text_hidden_fcs[0](hidden[:,index:index+1,:]).float(); visual=model.model.visual_model;sam_features=visual.image_encoder(torch.stack(sam))
  f=sam_features.mean(0,keepdim=True) if feature=='mean' else sam_features[0 if feature=='A' else -1].unsqueeze(0)
  sparse,dense=visual.prompt_encoder(points=None,boxes=None,masks=None,text_embeds=emb);low,_=visual.mask_decoder(image_embeddings=f,image_pe=visual.prompt_encoder.get_dense_pe(),sparse_prompt_embeddings=sparse,dense_prompt_embeddings=dense,multimask_output=False)
  mask=visual.postprocess_masks(low,input_size=sizes[0],original_size=imgs[0].shape[:2])[0,0].cpu().numpy()
  if not np.isfinite(mask).all():return None,{'status':'nonfinite'}
  return mask>0,{'status':'ok','patches':patches,'seg_index':index,'feature':feature,'image_tokens':len(imgs)}

def main():
 prepare_run()
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--method',choices=['combined','separate'],required=True);p.add_argument('--split',choices=['test','validation'],default='test');p.add_argument('--limit',type=int,default=10);p.add_argument('--diagnostics',action='store_true');args=p.parse_args();tok,model,processor,seg=load()
 if args.diagnostics:
  a=np.full((256,256,3),255,np.uint8);b=a.copy();a[85:170,30:95]=[220,55,55];b[85:170,160:225]=[45,95,220];combined=a.copy();combined[85:170,160:225]=[45,95,220]
  for imgs,q in [([a],'Segment the red square.'),([a,b],'Segment reference A, the red square.'),([a,b],'Segment reference B, the blue square.'),([a,b],'Segment the gap between the two squares.')]:
   for feat in (['mean'] if len(imgs)==1 else ['mean','A','B']):
    try:
     mask,info=infer(tok,model,processor,seg,imgs,q,feat);info.update(prompt=q,manual_diagnostic_feature=feat,foreground_pixels=int(mask.sum()) if mask is not None else None)
     if mask is not None:
      expected=np.zeros((256,256),dtype=bool)
      if 'gap' in q:expected[85:170,95:160]=True
      elif 'reference B' in q:expected[85:170,160:225]=True
      else:expected[85:170,30:95]=True
      info['iou'],info['dice']=metrics(mask,expected)
      name=('gap' if 'gap' in q else ('B' if 'reference B' in q else ('A' if len(imgs)==2 else 'single')));Image.fromarray(mask.astype('uint8')*255).save(ROOT/'plots'/f'lisa_control_{name}_{feat}.png')
     print(json.dumps(info),flush=True)
    except Exception as e: print(json.dumps({'status':'failure','error':repr(e),'prompt':q,'manual_diagnostic_feature':feat}),flush=True)
  return
 rows=list(csv.DictReader((ROOT/'results/inventory.csv').open()));rows=[r for r in rows if r['eligible']=='1' and r['split']==args.split][:args.limit];path=ROOT/'results'/f'lisa_{args.method}_{args.split}.jsonl';done={json.loads(x)['id'] for x in path.read_text().splitlines()} if path.exists() else set()
 for row in rows:
  if row['id'] in done:continue
  rec={'id':row['id'],'method':args.method}
  try:
   (masks,_),_,flags=process(*getdata(Path(args.data),row['id']));rgb,a,b=images(masks);ims=[rgb] if args.method=='combined' else [a,b];pred,info=infer(tok,model,processor,seg,ims,prompt(row['text']));rec.update(info)
   if pred is not None:
    maskdir=ROOT/'results'/'masks'/('lisa_'+args.method)/args.split/row['id'];maskdir.mkdir(parents=True,exist_ok=True);Image.fromarray(pred.astype('uint8')*255).save(maskdir/'prediction.png');Image.fromarray(masks[2]*255).save(maskdir/'target.png');Image.fromarray(rgb).save(maskdir/'combined_input.png');Image.fromarray(a).save(maskdir/'reference_a.png');Image.fromarray(b).save(maskdir/'reference_b.png');rec.update(pixel_metrics(pred,masks[2]));rec.update(status='ok' if pred.any() else 'ok_empty',iou=metrics(pred,masks[2])[0],dice=metrics(pred,masks[2])[1],target_coverage=flags['target_coverage'])
  except Exception as e:rec.update(status='inference_failure',error=repr(e))
  with path.open('a') as f:f.write(json.dumps(rec)+'\n')
  print(rec,flush=True)
if __name__=='__main__':main()
