"""Audit local GeoCoDe inputs. The held-out XML is parsed only for integrity/key coverage."""
import argparse,collections,csv,hashlib,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--dev-fraction',type=float,default=.1);p.add_argument('--seed',default='bglm-full-development-v1');a=p.parse_args();base=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
geo=sorted((base/'geojson').glob('*.geojson'));expected={f'geometries_{i:02}.geojson' for i in range(1,21)};actual={x.name for x in geo}
if actual!=expected:raise SystemExit(f'geojson set mismatch missing={expected-actual}, extra={actual-expected}')
xml_key_counts={};summary={'seed':a.seed,'dev_fraction':a.dev_fraction,'geojson_file_count':len(geo),'files':{},'xml':{},'note':'test XML inspected only to check well-formedness and OSM key resolution; no examples or scores selected from it.'};xmls={};wanted=set()
def pairs(el):
 ids=el.get('osm','').split();types=el.get('type','').split()
 if len(ids)!=len(types):return None
 return [(typ.lower(),id) for typ,id in zip(types,ids)]
for label,name in [('train','train_all_geometries.xml'),('test_integrity_only','test.xml')]:
 path=base/name;counts=collections.Counter();target_counts=collections.Counter();reference_counts=collections.Counter();records=[];digest=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
 for _,entity in ET.iterparse(path,events=('end',)):
  if entity.tag!='entity':continue
  counts['entities']+=1; target=pairs(entity);eid=entity.get('id','');sample=int(hashlib.sha256((a.seed+':'+eid).encode()).hexdigest()[:12],16)/16**12<a.dev_fraction
  if target is None:counts['target_id_type_length_mismatch']+=1;target=[]
  if not target:counts['target_no_keys']+=1
  wanted.update(target);target_counts.update(target)
  for para in entity.findall('.//p'):
   counts['paragraphs']+=1;links=para.findall('.//link'); rp=[];mismatch=0
   for link in links:
    pr=pairs(link)
    if pr is None:mismatch+=1;pr=[]
    wanted.update(pr);reference_counts.update(pr);rp.append(pr)
   counts['links']+=len(links);counts['reference_count_'+str(len(links))]+=1;counts['link_id_type_length_mismatch']+=mismatch
   if label=='train' and sample:
    records.append({'entity_id':eid,'paragraph_id':para.get('id',''),'target_keys':target,'reference_key_groups':rp,'reference_count':len(links),'mismatched_link_keys':mismatch})
  entity.clear()
 summary['xml'][label]={'file':name,'sha256':digest.hexdigest(),'counts':dict(counts)};xmls[label]=records;xml_key_counts[label]=(target_counts,reference_counts)
print('XML parsing complete; unique OSM keys',len(wanted),flush=True)
found={};dups=collections.Counter();geometry_types=collections.Counter()
for path in geo:
 # The dataset is a newline-delimited collection: one complete feature per line.
 # Validate each feature as JSON and validate collection framing explicitly.
 count=0;sha=hashlib.sha256()
 with path.open('rb') as f:
  prefix=[f.readline() for _ in range(3)]
  for line in prefix:sha.update(line)
  if [x.strip() for x in prefix]!=[b'{',b'"type": "FeatureCollection",',b'"features": [']:raise ValueError(f'unexpected collection framing: {path}')
  closed=False;last_comma=None;offset=sum(map(len,prefix))
  for line in f:
   start=offset;offset+=len(line);sha.update(line);raw=line.strip()
   if not raw:continue
   if raw==b']':
    if last_comma:raise ValueError(f'trailing comma before collection end: {path}')
    closed=True;break
   if not raw.startswith(b'{'):raise ValueError(f'feature not one line: {path}')
   if count and not last_comma:raise ValueError(f'missing comma between features: {path}')
   last_comma=raw.endswith(b',');obj=json.loads(raw[:-1] if last_comma else raw)
   if obj.get('type')!='Feature' or not isinstance(obj.get('properties'),dict):raise ValueError(f'invalid feature {path}')
   props=obj['properties'];key=(str(props.get('osm_type','')).lower(),str(props.get('osm_id','')));geometry=obj.get('geometry');gtype=geometry.get('type') if isinstance(geometry,dict) else None
   geometry_types[str(gtype)]+=1;count+=1
   if key in wanted:
    if key in found:dups[key]+=1
    else:found[key]={'file':path.name,'geometry_type':gtype,'byte_offset':start,'byte_length':len(line)}
  if not closed:raise ValueError(f'features array not closed: {path}')
  rem=f.read();sha.update(rem)
  if rem.strip()!=b'}':raise ValueError(f'collection object not closed correctly: {path}')
 summary['files'][path.name]={'sha256':sha.hexdigest(),'readable_valid_json_features':count};print(path.name,count,flush=True)
(out/'geometry_index.jsonl').write_text(''.join(json.dumps({'osm_type':k[0],'osm_id':k[1],**v,'duplicate':k in dups})+'\n' for k,v in sorted(found.items())))
summary['feature_geometry_types']=dict(geometry_types);summary['key_resolution']={'xml_distinct_osm_type_id_pairs':len(wanted),'matched_distinct_pairs':len(found),'unmatched_distinct_pairs':len(wanted-set(found)),'duplicate_matched_pairs':len(dups)}
for label,(targets,refs) in xml_key_counts.items():
 summary['xml'][label]['key_resolution']={role:{'occurrences':sum(counter.values()),'matched_occurrences':sum(n for key,n in counter.items() if key in found),'unmatched_occurrences':sum(n for key,n in counter.items() if key not in found),'ambiguous_duplicate_occurrences':sum(n for key,n in counter.items() if key in dups)} for role,counter in [('target',targets),('reference',refs)]}
rows=xmls['train'];counts=collections.Counter()
for row in rows:
 target=row['target_keys'];refs=row['reference_key_groups'];row['resolved_target_keys']=sum(tuple(x) in found for x in target);row['resolved_reference_key_counts']=[sum(tuple(x) in found for x in group) for group in refs];row['all_target_keys_resolved']=bool(target) and row['resolved_target_keys']==len(target);row['all_reference_groups_have_a_match']=bool(refs) and all(n>0 for n in row['resolved_reference_key_counts']);row['target_key_ambiguous']=any(tuple(k) in dups for k in target);row['reference_key_ambiguous']=any(tuple(k) in dups for group in refs for k in group);counts['sampled_paragraphs']+=1;counts['refs_'+str(len(refs))]+=1
 if len(refs)>2:counts['more_than_two_link_references']+=1
 if len(refs)==2:counts['exactly_two_link_references']+=1
 if row['all_target_keys_resolved']:counts['all_target_keys_resolved']+=1
 if row['all_reference_groups_have_a_match']:counts['every_link_has_at_least_one_geometry']+=1
 if row['target_key_ambiguous'] or row['reference_key_ambiguous']:counts['some_duplicate_keys']+=1
summary['sampled_train_development']=dict(counts)
(out/'development_manifest.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));(out/'data_audit.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
