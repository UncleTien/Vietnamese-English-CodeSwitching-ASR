"""G6 controlled train-only export core. No network or real mixed-group adapter here.

A future adapter may transfer a mixed audio column chunk, but must never request
reference columns. This core only persists allowlisted training bytes. It does
not relax the historical StrictRangeParquetSource quarantine reader.
"""
from __future__ import annotations
import csv, hashlib, json, os, re, shutil, tempfile
from pathlib import Path

class IsolationError(RuntimeError): pass

def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()

def read_id_lines(path: Path) -> set[str]:
 lines=path.read_text().splitlines()
 if len(lines)!=len(set(lines)) or any(not x for x in lines):raise IsolationError('duplicate/blank manifest ID')
 return set(lines)

class Policy:
 def __init__(self, folder: Path, expected_revision: str):
  self.folder=Path(folder); p=json.loads((self.folder/'pins.json').read_text())
  if p['dataset_revision']!=expected_revision:raise IsolationError('dataset revision mismatch')
  for name,digest in p['manifest_sha256'].items():
   if sha(self.folder/name)!=digest:raise IsolationError('manifest checksum mismatch: '+name)
  self.train=read_id_lines(self.folder/'train_ids.txt');self.validation=read_id_lines(self.folder/'validation_ids.txt');self.test=read_id_lines(self.folder/'test_ids.txt')
  if self.train&self.validation or self.train&self.test or self.validation&self.test:raise IsolationError('split ID overlap')
  with (self.folder/'source_id_split.csv').open(newline='') as f: rows=list(csv.DictReader(f))
  self.source={r['sample_id']:r['split'] for r in rows}
  if len(self.source)!=len(rows):raise IsolationError('duplicate source IDs')
  if not all(self.source.get(i)=='train' for i in self.train) or not all(self.source.get(i)=='validation' for i in self.validation) or not all(self.source.get(i)=='internal_test' for i in self.test):raise IsolationError('manifest split membership mismatch')
  self.pins=p

 def check_ids(self, ids):
  ids=list(ids)
  if len(ids)!=len(set(ids)):raise IsolationError('duplicate source row IDs')
  if any(i not in self.source for i in ids):raise IsolationError('unknown source row ID')
  if any(i in self.train and self.source[i]!='train' for i in ids):raise IsolationError('unauthorized split membership')
  return [i for i in ids if i in self.train]

class Extractor:
 def __init__(self, policy: Policy, out: Path):self.policy,self.out=policy,Path(out)
 def extract_group(self, source, group_id: str):
  if group_id in ('.','..') or not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}',group_id):raise IsolationError('unsafe group identifier')
  if source.revision!=self.policy.pins['dataset_revision']:raise IsolationError('source revision mismatch')
  ids=source.read_group_ids(group_id) # ID-column only; must not load audio/references
  wanted=self.policy.check_ids(ids) # fail before any audio access
  final=self.out/'groups'/group_id
  if final.exists():
   m=json.loads((final/'manifest.json').read_text())
   if m['group_id']!=group_id or m['source_ids_sha256']!=hashlib.sha256('\n'.join(ids).encode()).hexdigest() or m['train_ids']!=sorted(wanted):raise IsolationError('resume group mismatch')
   for r in m['records']:
    if sha(final/r['path'])!=r['sha256']:raise IsolationError('resume audio hash mismatch')
   return m
  self.out.mkdir(parents=True,exist_ok=True)
  stage=Path(tempfile.mkdtemp(prefix='.g6-stage-',dir=self.out))
  try:
   audio=source.read_group_audio(group_id) # may contain test audio IN MEMORY; amendment required for real source
   if set(audio)!=set(ids):raise IsolationError('audio/id mismatch')
   records=[]
   for i in sorted(wanted):
    payload=audio[i]
    if not isinstance(payload,bytes) or not payload:raise IsolationError('missing/nonbytes train audio')
    name=hashlib.sha256(i.encode()).hexdigest()+'.bin'
    q=stage/name
    with q.open('wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
    records.append({'sample_id':i,'path':name,'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()})
   m={'schema':'g6.extract.group/1','dataset_revision':source.revision,'group_id':group_id,'source_ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'train_ids':sorted(wanted),'records':records,'counts':{'source_rows':len(ids),'train_exported':len(records),'nontrain_not_exported':len(ids)-len(records)},'resource':{'audio_chunk_bytes_transferred':source.transferred_bytes(group_id),'train_bytes_persisted':sum(x['bytes'] for x in records), 'adapter_accounting':source.accounting(group_id) if hasattr(source,'accounting') else {}}}
   (stage/'manifest.json').write_text(json.dumps(m,sort_keys=True,indent=2)+'\n')
   os.makedirs(final.parent,exist_ok=True)
   os.replace(stage,final) # directory-level atomic commit, no partial group on resume
   return m
  except BaseException:
   shutil.rmtree(stage,ignore_errors=True)
   raise
