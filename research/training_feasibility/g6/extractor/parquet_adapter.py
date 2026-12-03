"""Separate, conditional G6 mixed-row-group adapter. Never uses the old quarantine reader.

Requires an injected exact-Range source. Reads only id and audio column chunks;
PyArrow may parse nontrain compressed audio bytes in memory. No reference columns.
"""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'audio_pipeline/src'))
from prep_v2 import hf_meta as H
from train_only import IsolationError,Policy

class ParquetMixedAdapter:
 def __init__(self,policy:Policy,group_index_path:Path,source_factory,*,real_source=False,expected_schema=None,per_group_cap=64*2**20):
  self.policy,self.factory,self.real_source=policy,source_factory,real_source
  p=Path(group_index_path);digest=hashlib.sha256(p.read_bytes()).hexdigest();sha_file=p.with_suffix('.sha256')
  if sha_file.exists() and sha_file.read_text().split()[0]!=digest:raise IsolationError('group index checksum mismatch')
  index=json.loads(p.read_text())
  if index['source_revision']!=policy.pins['dataset_revision'] or ('source_master_sha256' in policy.pins and index['source_master_sha256']!=policy.pins['source_master_sha256']):
   raise IsolationError('group index revision/source mismatch')
  self.groups={x['group_id']:x for x in index['groups']}
  if len(self.groups)!=len(index['groups']):raise IsolationError('duplicate group index IDs')
  self.revision=index['source_revision'];self.expected_schema=expected_schema;self.cap=per_group_cap
  self.sources={};self.ids_by_unit={};self.ids_by_group={};self.account={};self.start_bytes={}
 def _src(self,unit):
  if unit not in self.sources:self.sources[unit]=self.factory(unit)
  return self.sources[unit]
 def _g(self,group_id):
  if group_id not in self.groups:raise IsolationError('unknown group')
  return self.groups[group_id]
 def read_group_ids(self,group_id):
  g=self._g(group_id);u=g['unit'];rg=g['row_group'];s=self._src(u)
  self.start_bytes.setdefault(group_id,s.stats['http_bytes_received'])
  if u not in self.ids_by_unit:
   # Preflight every id-column window against all reference leaves before ID reads.
   import pyarrow.parquet as pq
   md,_=H.read_footer(s,s.size())
   paths=[md.schema.column(i).path for i in range(md.num_columns)]
   if self.expected_schema is not None and paths!=self.expected_schema:raise IsolationError('Parquet schema drift before ID read')
   id_windows=H.column_windows(md,'id')
   for path in paths:
    if path=='id':continue
    for a,b in H.column_windows(md,path):
     if any(a<y and x<b for x,y in id_windows):raise IsolationError('ID window overlaps non-ID column')
   by,rep=H.read_ids(s,'id',('audio',))
   self.ids_by_unit[u]=by
  by=self.ids_by_unit[u]
  if rg>=len(by):raise IsolationError('row group out of range')
  ids=by[rg]
  if len(ids)!=g['rows'] or hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=g['ids_sha256']:raise IsolationError('live row IDs/layout drift')
  self.policy.check_ids(ids)
  self.ids_by_group[group_id]=ids
  return ids
 def read_group_audio(self,group_id):
  if group_id not in self.ids_by_group:raise IsolationError('ID preflight missing')
  import pyarrow.parquet as pq
  g=self._g(group_id);u=g['unit'];rg=g['row_group'];src=self._src(u);size=src.size();md,_=H.read_footer(src,size)
  paths=[md.schema.column(i).path for i in range(md.num_columns)]
  if self.expected_schema is not None and paths!=self.expected_schema:raise IsolationError('Parquet schema drift')
  if rg>=md.num_row_groups or md.row_group(rg).num_rows!=g['rows']:raise IsolationError('row group row count drift')
  idw=H.column_windows_by_rg(md,'id')[rg];aw=H.column_windows_by_rg(md,'audio')[rg]
  abytes=sum(b-a for a,b in aw)
  if abytes!=g['audio_chunk_bytes'] or abytes>self.cap:raise IsolationError('audio layout/cap drift')
  allowed=idw+aw
  for path in paths:
   if path=='id' or path.startswith('audio.'):continue
   for a,b in H.column_windows_by_rg(md,path)[rg]:
    if any(a<y and x<b for x,y in allowed):raise IsolationError('reference chunk overlaps allowed range')
  f=H.AllowlistedRangeFile(src,size,allowed,abytes+sum(b-a for a,b in idw))
  table=pq.ParquetFile(f,metadata=md).read_row_group(rg,columns=['id','audio'])
  live_ids=table.column('id').to_pylist();audio=table.column('audio').to_pylist()
  if live_ids!=self.ids_by_group[group_id] or len(set(live_ids))!=len(live_ids):raise IsolationError('audio row alignment/duplicate drift')
  if any(not isinstance(x,dict) or not isinstance(x.get('bytes'),bytes) for x in audio):raise IsolationError('missing audio payload')
  audio_only=sum(max(0,min(y,b)-max(x,a)) for x,y in f.requests for a,b in aw)
  id_only=sum(max(0,min(y,b)-max(x,a)) for x,y in f.requests for a,b in idw)
  self.account[group_id]={'network_bytes_total':src.stats['http_bytes_received']-self.start_bytes[group_id],'audio_column_range_bytes':audio_only,'id_column_range_bytes_in_audio_stage':id_only,'combined_id_audio_range_bytes':f.bytes,'http_requests_cumulative':src.stats['requests'],'parsed_rows':len(live_ids),'decoded_waveforms':0,'reference_columns_requested':0,'persisted_nontrain':0}
  return dict(zip(live_ids,(x['bytes'] for x in audio)))
 def transferred_bytes(self,group_id):return self.account[group_id]['audio_column_range_bytes']
 def accounting(self,group_id):return self.account[group_id]
