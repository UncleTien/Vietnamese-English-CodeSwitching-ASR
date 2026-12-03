"""Freeze Parquet row-group composition from existing ID/split metadata only."""
import bisect,csv,gzip,hashlib,json,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];HERE=Path(__file__).resolve().parent
master=ROOT/'audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz'
table=ROOT/'audio_pipeline/dist/g13v5-pilot-bundle/hf_metadata_evidence/row_group_table.csv'
rgrows=list(csv.DictReader(table.open()))
starts=[];bounds=[];total=0
for x in rgrows:
 starts.append(total);bounds.append((x['unit'],int(x['row_group']),int(x['rows']),int(x['audio_bytes'])));total+=int(x['rows'])
assert total==49729 and len(bounds)==499
by=collections.defaultdict(list)
with gzip.open(master,'rt') as f:
 for line in f:
  r=json.loads(line);idx=int(r['source_row_locator'].split('#')[1]);b=bounds[bisect.bisect_right(starts,idx)-1]
  by[(b[0],b[1])].append((idx,r['sample_id'],r['split']))
assert sum(map(len,by.values()))==49729
out=[]
for unit,rg,rows,audio_bytes in bounds:
 items=sorted(by[(unit,rg)])
 assert len(items)==rows
 ids=[x[1] for x in items];sp=collections.Counter(x[2] for x in items)
 out.append({'group_id':'rg'+unit.split('train-')[-1].split('.')[0]+'-'+str(rg).zfill(2),'unit':unit,'row_group':rg,'rows':rows,'audio_chunk_bytes':audio_bytes,'split_counts':dict(sp),'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest()})
p=HERE/'group_index.json';p.write_text(json.dumps({'schema':'g6.rowgroup.index/1','source_revision':'21beffb18c4974550a4bec66adb59c516cad1947','source_master_sha256':hashlib.sha256(master.read_bytes()).hexdigest(),'row_group_table_sha256':hashlib.sha256(table.read_bytes()).hexdigest(),'groups':out},indent=2)+'\n')
sha=hashlib.sha256(p.read_bytes()).hexdigest();q=HERE/'group_index.sha256';q.write_text(sha+'  group_index.json\n')
train_ids=set((HERE/'train_ids.txt').read_text().splitlines())
with gzip.open(master,'rt') as f:rgids={r['sample_id']:int(r['source_row_locator'].split('#')[1]) for r in map(json.loads,f)}
train_by=collections.Counter()
for sid in train_ids:
 idx=rgids[sid];b=bounds[bisect.bisect_right(starts,idx)-1];train_by[(b[0],b[1])]+=1
mixed=[x for x in out if x['split_counts'].get('internal_test',0) and train_by[(x['unit'],x['row_group'])]>0]
assert len(mixed)==347
pilot=sorted((x for x in mixed if x['split_counts'].get('validation',0)>0),key=lambda x:(x['audio_chunk_bytes'],x['group_id']))[0]
(HERE/'pilot_group.json').write_text(json.dumps({'status':'FROZEN_BEFORE_AUDIO','group':pilot,'train_allowed_count':train_by[(pilot['unit'],pilot['row_group'])],'group_index_sha256':sha},indent=2)+'\n')
print(json.dumps({'groups':len(out),'mixed_needed':len(mixed),'index_sha256':sha,'pilot':{'id':pilot['group_id'],'bytes':pilot['audio_chunk_bytes'],'splits':pilot['split_counts'],'train_allowed':train_by[(pilot['unit'],pilot['row_group'])]}}))
