"""Freeze ID-only G6 extraction inputs from existing local metadata, without audio/reference access."""
import csv, gzip, hashlib, json, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).resolve().parent
SRC=ROOT/'audio_pipeline/outputs/experiment_candidates/exp1_p2_v1'
MASTER=ROOT/'audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz'
G14=ROOT/'audio_pipeline/reports/g14_reports_Materialize2_run2.zip'
REV='21beffb18c4974550a4bec66adb59c516cad1947'
def read_ids(p):
 with gzip.open(p,'rt') as f:
  return {json.loads(line)['sample_id'] for line in f}
def emit(name, ids):
 p=HERE/name;p.write_text(''.join(i+'\n' for i in sorted(ids)));return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 with gzip.open(MASTER,'rt') as f: master=[json.loads(x) for x in f]
 source={r['sample_id']:r['split'] for r in master}
 assert len(source)==49729 and {r['dataset_revision'] for r in master}=={REV}
 with zipfile.ZipFile(G14) as z:
  plan=json.loads(z.read('g14_plan.json'))
  pool={r['sample_id'] for r in plan['samples'] if r['split']=='train'}
  bad={r['sample_id'] for r in map(json.loads,z.read('audio_provenance/ledger.jsonl').splitlines()) if r['sample_id'] in pool and r['clipping_fraction']>=.01}
 assert len(bad)==7
 train=read_ids(SRC/'train_candidate.jsonl.gz')-bad
 val_candidates=read_ids(SRC/'validation_candidate.jsonl.gz')
 test_candidates=read_ids(SRC/'internal_test_candidate.jsonl.gz')
 val={i for i,split in source.items() if split=='validation'}
 test={i for i,split in source.items() if split=='internal_test'}
 assert len(val_candidates)==4592 and len(test_candidates)==4617
 assert val_candidates<=val and test_candidates<=test
 assert len(train)==36583 and len(val)==4980 and len(test)==4983
 assert not train&val and not train&test and not val&test
 assert all(source[x]=='train' for x in train) and all(source[x]=='validation' for x in val) and all(source[x]=='internal_test' for x in test)
 hashes={n:emit(n,ids) for n,ids in [('train_ids.txt',train),('validation_ids.txt',val),('test_ids.txt',test)]}
 p=HERE/'source_id_split.csv'
 with p.open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['sample_id','split']);w.writerows((x,source[x]) for x in sorted(source))
 hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
 pins={'schema':'g6.extractor.pins/1','dataset_revision':REV,'source_master_sha256':hashlib.sha256(MASTER.read_bytes()).hexdigest(),'source_train_candidate_sha256':hashlib.sha256((SRC/'train_candidate.jsonl.gz').read_bytes()).hexdigest(),'manifest_sha256':hashes,'counts':{'source':len(source),'train':len(train),'validation':len(val),'test':len(test),'known_clipping_excluded':len(bad)},'policy':'train allowlist only; validation/test excluded; other source IDs known but not exported'}
 (HERE/'pins.json').write_text(json.dumps(pins,indent=2)+'\n');print(json.dumps(pins['counts']))
if __name__=='__main__':main()
