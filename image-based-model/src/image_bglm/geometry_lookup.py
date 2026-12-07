"""Load exact type/id GeoJSON features using audit offsets; reject missing or ambiguous keys."""
import json
from pathlib import Path
class GeometryIndex:
 def __init__(self,data_dir,index):
  self.directory=Path(data_dir)/'geojson';self.records={}
  with open(index) as f:
   for line in f:
    r=json.loads(line);key=(r['osm_type'],str(r['osm_id']));
    if key in self.records:raise ValueError('duplicate index key '+str(key))
    self.records[key]=r
 def get(self,typ,osm_id):
  key=(typ.lower(),str(osm_id));r=self.records[key]
  if r['duplicate']:raise ValueError('ambiguous GeoJSON key '+str(key))
  with (self.directory/r['file']).open('rb') as f:f.seek(r['byte_offset']);raw=f.read(r['byte_length']).strip()
  feature=json.loads(raw[:-1] if raw.endswith(b',') else raw);props=feature['properties']
  if (str(props.get('osm_type','')).lower(),str(props.get('osm_id','')))!=key:raise ValueError('index and source disagree: '+str(key))
  return feature['geometry']
