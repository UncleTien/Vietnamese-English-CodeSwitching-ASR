"""Final train-only G6 audit. Reads no protected evaluation audio/references.
Requires complete 347-group QA manifests. Writes deterministic NEW-train manifest only.
"""
import argparse,collections,csv,gzip,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];G6=Path(__file__).resolve().parent
OUT=ROOT/'audio_pipeline/outputs/g6_train_only';QA=OUT/'qa_groups';EXP=ROOT/'audio_pipeline/outputs/experiment_candidates/exp1_p2_v1'
def load(path):
 with gzip.open(path,'rt') as f:return [json.loads(x) for x in f]
def main(near_report=None):
 groups=[json.loads(p.read_text()) for p in sorted(QA.glob('*.json'))]
 if len(groups)!=347:raise SystemExit(f'PARTIAL_QA_GROUPS {len(groups)}/347')
 rows=[r for g in groups for r in g['records']];ids=[r['sample_id'] for r in rows]
 assert len(ids)==len(set(ids))==23986
 pins=json.loads((G6/'extractor/pins.json').read_text());allow=set((G6/'extractor/train_ids.txt').read_text().splitlines());val=set((G6/'extractor/validation_ids.txt').read_text().splitlines());test=set((G6/'extractor/test_ids.txt').read_text().splitlines())
 assert set(ids)<=allow and not set(ids)&(val|test)
 train=load(EXP/'train_candidate.jsonl.gz');tm={r['sample_id']:r for r in train};assert set(ids)<=set(tm)
 # All new IDs are a subset of the frozen train split. The frozen split audit
 # already established zero channel/video/group overlap for the entire train
 # split. Use that aggregate evidence without opening protected references.
 split_stats_path=ROOT/'audio_pipeline/outputs/prep_v2_run1/stages/manifest/split_statistics.json'
 split_stats=json.loads(split_stats_path.read_text())
 checks=split_stats['leakage_checks']
 for key in ('channel_id_overlap','youtube_id_overlap','group_id_overlap'):
  assert checks[key]['train&validation']==checks[key]['train&internal_test']==0
 assert checks['sample_ids_with_multiple_split_assignments']==0
 with zipfile.ZipFile(ROOT/'audio_pipeline/reports/g14_reports_Materialize2_run2.zip') as z:
  plan=json.loads(z.read('g14_plan.json'))
  pool={r['sample_id'] for r in plan['samples'] if r['split']=='train'}
  ledger=[json.loads(x) for x in z.read('audio_provenance/ledger.jsonl').splitlines()]
 clipped={r['sample_id'] for r in ledger if r['sample_id'] in pool and r['clipping_fraction']>=.01};control=pool-clipped
 assert len(control)==12597 and not set(ids)&control
 control_hash={r['pcm_sha256'] for r in ledger if r['sample_id'] in control and r.get('pcm_sha256')}
 control_duration={r['sample_id']:float(r['duration_sec']) for r in ledger if r['sample_id'] in control}
 assert len(control_duration)==12597
 test_hash=set()
 with (ROOT/'audio_pipeline/outputs/g5_test_data/internal_test/ledger.jsonl').open() as f:
  for line in f:
   r=json.loads(line)
   if r.get('pcm_sha256'):test_hash.add(r['pcm_sha256'])
 viable=[r for r in rows if r['status']=='VALID'];seen={};exact_within=[];exact_control=[];exact_test=[];kept=[]
 for r in sorted(viable,key=lambda x:x['sample_id']):
  h=r['pcm_sha256'];sid=r['sample_id']
  if h in test_hash:exact_test.append(sid);continue
  if h in control_hash:exact_control.append(sid);continue
  if h in seen:exact_within.append({'sample_id':sid,'kept_id':seen[h]});continue
  seen[h]=sid;kept.append(r)
 manifest=G6/'train_new_qa_manifest.jsonl';lines=[]
 for r in kept:
  sid=r['sample_id'];m=tm[sid];flac=OUT/'flac'/(hashlib.sha256(sid.encode()).hexdigest()+'.flac')
  assert flac.exists() and hashlib.sha256(flac.read_bytes()).hexdigest()==r['flac_sha256']
  lines.append(json.dumps({'sample_id':sid,'audio_path':str(flac.relative_to(ROOT)),'duration_sec':r['duration_sec'],'pcm_sha256':r['pcm_sha256'],'flac_sha256':r['flac_sha256'],'normalized_text':m['normalized_text'],'normalized_target_words':m['normalized_target_words'],'label_source':m['label_source'],'channel_id':m['channel_id'],'youtube_id':m['youtube_id'],'group_id':m['group_id'],'source_revision':m['dataset_revision']},sort_keys=True,ensure_ascii=False))
 pre_near_sha=hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest()
 near_excluded=[];near_evidence=None
 if near_report:
  near_evidence=json.loads(near_report.read_text());near_excluded=sorted(set(near_evidence['matched_new_ids']))
  if near_evidence['status']!='SCREEN_COMPLETE_WITH_KNOWN_DETECTOR_LIMITATIONS' or near_evidence['new_manifest_sha256']!=pre_near_sha or near_evidence['new_train_count']!=len(kept) or not set(near_excluded)<={r['sample_id'] for r in kept}:
   raise SystemExit('near-duplicate report does not match frozen pre-screen manifest')
  kept=[r for r in kept if r['sample_id'] not in set(near_excluded)]
  lines=[line for line in lines if json.loads(line)['sample_id'] not in set(near_excluded)]
 manifest.write_text('\n'.join(lines)+'\n')
 def strict_count(text,kw):
  t=text.split();w=kw.split();i=h=0
  while w and i+len(w)<=len(t):
   if t[i:i+len(w)]==w:h+=1;i+=len(w)
   else:i+=1
  return h
 def lex(ids):
  f=collections.Counter()
  for sid in ids:
   m=tm[sid]
   for k,n in collections.Counter(m['normalized_target_words']).items():f[k]+=min(n,strict_count(m['normalized_text'],k))
  f=collections.Counter({k:n for k,n in f.items() if n})
  return {'types':len(f),'occurrences':sum(f.values()),'types_frequency_1_4':sum(1 for n in f.values() if n<=4),'types_frequency_5_19':sum(1 for n in f.values() if 5<=n<=19),'types_frequency_20plus':sum(1 for n in f.values() if n>=20),'type_frequency_histogram':dict(sorted(collections.Counter(f.values()).items()))}
 kept_ids=[r['sample_id'] for r in kept]
 diversity={'control':{'samples':len(control),'hours_audio_qa':round(sum(control_duration.values())/3600,4),'channels':len({tm[i]['channel_id'] for i in control}),'videos':len({tm[i]['youtube_id'] for i in control}),'unique_normalized_text':len({tm[i]['normalized_text'] for i in control}),'keywords':lex(control)},'new':{'samples':len(kept),'hours_audio_qa':round(sum(r['duration_sec'] for r in kept)/3600,4),'channels':len({tm[i]['channel_id'] for i in kept_ids}),'videos':len({tm[i]['youtube_id'] for i in kept_ids}),'unique_normalized_text':len({tm[i]['normalized_text'] for i in kept_ids}),'keywords':lex(kept_ids)},'diverse':{'samples':len(control)+len(kept),'hours_audio_qa':round((sum(control_duration.values())+sum(r['duration_sec'] for r in kept))/3600,4),'channels':len({tm[i]['channel_id'] for i in control|set(kept_ids)}),'videos':len({tm[i]['youtube_id'] for i in control|set(kept_ids)}),'unique_normalized_text':len({tm[i]['normalized_text'] for i in control|set(kept_ids)}),'keywords':lex(control|set(kept_ids))}}
 out={'status':'COMPLETE_WITH_LIMITATIONS','groups':len(groups),'new_candidates':len(rows),'qa_status':dict(collections.Counter(r['status'] for r in rows)),'valid_before_dedup':len(viable),'exact_duplicate_within_new':len(exact_within),'exact_duplicate_with_control':len(exact_control),'exact_duplicate_with_G5_test':len(exact_test),'near_duplicate_G5_test_train_excluded':len(near_excluded),'final_new_eligible':len(kept),'control_eligible':len(control),'combined_corpus_samples':len(control)+len(kept),'combined_hours_audio_qa':diversity['diverse']['hours_audio_qa'],'diversity':diversity,'split_overlap':{'ids':0,'channel':0,'video':0,'group':0},'split_overlap_basis':'new IDs are subset of frozen train; split_statistics.json aggregate leakage checks zero; protected references unopened','normalized_transcript_overlap_with_protected':'NOT_CHECKED_NO_NEW_REFERENCE_ACCESS','near_duplicate_with_protected':'G5 internal_test screened; other protected audio NOT_VERIFIED' if near_evidence else 'NOT_VERIFIED_FROM_AVAILABLE_HASHES','pretraining_overlap':'UNKNOWN','pre_near_manifest_sha256':pre_near_sha,'near_screen_sha256':hashlib.sha256(near_report.read_bytes()).hexdigest() if near_report else None,'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'duplicate_ids':{'within_new':exact_within,'control':exact_control,'test':exact_test,'near_G5_test':near_excluded}}
 (G6/'corpus_audit.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print(json.dumps({k:out[k] for k in out if k not in ('duplicate_ids',)},ensure_ascii=False))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--near-report',type=Path);a=ap.parse_args();main(a.near_report)
