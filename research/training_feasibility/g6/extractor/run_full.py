"""Conditional G6 full train-only materialization after frozen real pilot PASS.
CPU/network only. Never reads source reference columns or decodes nontrain audio.
No Kaggle upload or training. One group at a time, resumable from verified manifests.
"""
from __future__ import annotations
import argparse,gzip,hashlib,json,os,resource,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'audio_pipeline/src'))
from prep_v2 import hf_meta as H,audio as A,flac_shards as F
from train_only import Extractor,Policy,IsolationError
from parquet_adapter import ParquetMixedAdapter
from exact_range import MeteredExactRangeSource
import numpy as np
REV='21beffb18c4974550a4bec66adb59c516cad1947'
OUT=ROOT/'audio_pipeline/outputs/g6_train_only';TMP=ROOT/'audio_pipeline/outputs/g6_isolated_tmp';G6=ROOT/'research/training_feasibility/g6'
INDEX=HERE/'group_index.json';PROGRESS=G6/'materialization_progress.jsonl';SUMMARY=G6/'materialization_summary.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metadata():
 p=ROOT/'audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz';d={}
 with gzip.open(p,'rt') as f:
  for line in f:
   r=json.loads(line);d[r['sample_id']]={'duration_sec':float(r['duration_sec']),'label_source':r['label_source'],'channel_id':r['channel_id'],'youtube_id':r['youtube_id'],'group_id':r['group_id'],'normalized_text':r['normalized_text'],'normalized_target_words':r['normalized_target_words']}
 return d
def atomic_json(p,data):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.part');q.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n');os.replace(q,p)
def qa_one(sid,row,meta,flacdir):
 payload=row.read_bytes();h=hashlib.sha256(payload).hexdigest()
 try:
  wave,sr,info=A.decode_bytes(payload);mono,conv=A.to_target(wave,sr)
  dur=len(mono)/16000;diff=dur-meta['duration_sec'];pcm=np.clip(np.round(mono*32768),-32768,32767).astype(np.int16)
  clip=float((np.abs(pcm.astype(np.int32))>=32700).mean()) if len(pcm) else 1.0
  rms=float(np.sqrt(np.mean(mono.astype(np.float64)**2))) if len(mono) else 0.0
  status='EXCLUDE_CORRUPT' if not len(mono) else ('EXCLUDE_DURATION' if abs(diff)>.15 else ('EXCLUDE_SILENT' if rms==0 else ('EXCLUDE_CLIPPING' if clip>=.01 else 'VALID')))
  record={'sample_id':sid,'status':status,'source_audio_sha256':h,'source_format':info['format'],'source_sample_rate':sr,'source_channels':info['channels'],'duration_sec':round(dur,5),'duration_diff_sec':round(diff,5),'clipping_fraction':round(clip,6),'rms':round(rms,6),'converted':conv,'label_source':meta['label_source']}
  if status=='VALID':
   fb,ph=F.encode_flac(pcm,16000)
   if not F.verify_lossless(fb,ph):raise IsolationError('FLAC lossless failure')
   fp=flacdir/(hashlib.sha256(sid.encode()).hexdigest()+'.flac');tmp=fp.with_suffix('.flac.part');tmp.write_bytes(fb);os.replace(tmp,fp)
   record.update({'pcm_sha256':ph,'flac_sha256':hashlib.sha256(fb).hexdigest(),'flac_bytes':len(fb)})
  return record
 except (IsolationError,KeyboardInterrupt):raise
 except Exception as e:return {'sample_id':sid,'status':'EXCLUDE_CORRUPT','source_audio_sha256':h,'error_type':type(e).__name__,'label_source':meta['label_source']}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute-full',action='store_true');ap.add_argument('--workers',type=int,default=1);ap.add_argument('--worker-index',type=int,default=0);args=ap.parse_args()
 if args.workers<1 or not (0<=args.worker_index<args.workers):raise SystemExit('invalid worker partition')
 if not args.execute_full:raise SystemExit('DRY_ONLY: explicit --execute-full required')
 pilot=json.loads((G6/'pilot_result.json').read_text());audit=json.loads((G6/'pilot_range_audit.json').read_text())
 if pilot['status']!='PASS' or audit['status']!='PASS_METADATA_ONLY':raise IsolationError('pilot gate not passed')
 if 'Phê duyệt có điều kiện' not in (G6/'G6_protocol_amendment_CONDITIONAL.md').read_text():raise IsolationError('amendment gate')
 if 'Tôi cho phép sử dụng dataset để xử lý audio' not in (ROOT/'research/training_feasibility/authorization/g0_rights_confirmation_2026-11-26.md').read_text():raise IsolationError('rights gate')
 policy=Policy(HERE,REV); index=json.loads(INDEX.read_text());pins=json.loads((HERE/'pilot_group.json').read_text());assert sha(INDEX)==pins['group_index_sha256']
 for d in (OUT,TMP):d.mkdir(parents=True,exist_ok=True);os.chmod(d,0o700)
 if any(TMP.iterdir()):raise IsolationError('mixed temp directory not empty')
 os.environ['TMPDIR']=str(TMP)
 meta=metadata();expected=json.loads((ROOT/'audio_pipeline/dist/g13v5-pilot-bundle/hf_metadata_evidence/hf_metadata_report.json').read_text())['parquet_schema']['columns_first_shard']
 # Membership without opening protected references: frozen source ID locator + group index.
 import bisect,csv
 table=list(csv.DictReader((ROOT/'audio_pipeline/dist/g13v5-pilot-bundle/hf_metadata_evidence/row_group_table.csv').open()))
 starts=[];total=0;maprg=[]
 for r in table:starts.append(total);maprg.append((r['unit'],int(r['row_group'])));total+=int(r['rows'])
 source_master=ROOT/'audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz';wanted_groups=set()
 with gzip.open(source_master,'rt') as f:
  for line in f:
   r=json.loads(line)
   if r['sample_id'] in policy.train:
    pos=int(r['source_row_locator'].split('#')[1]);wanted_groups.add(maprg[bisect.bisect_right(starts,pos)-1])
 groups=[g for g in index['groups'] if (g['unit'],g['row_group']) in wanted_groups and g['split_counts'].get('internal_test',0)]
 assert len(groups)==347
 groups.sort(key=lambda g:(g['unit'],g['row_group']))
 groups=[g for g in groups if int(g['unit'].split('train-')[-1].split('.')[0])%args.workers==args.worker_index]
 progress=G6/('materialization_progress_worker'+str(args.worker_index)+'.jsonl') if args.workers>1 else PROGRESS
 summary=G6/('materialization_summary_worker'+str(args.worker_index)+'.json') if args.workers>1 else SUMMARY
 sources={}
 def factory(unit):
  if unit not in sources:sources[unit]=MeteredExactRangeSource(H.hf_url('nhatminh/code_switch_OM',REV,unit),max_bytes=450*2**20,max_requests=160)
  return sources[unit]
 adapter=ParquetMixedAdapter(policy,INDEX,factory,real_source=True,expected_schema=expected,per_group_cap=40*2**20)
 ext=Extractor(policy,OUT);flacdir=OUT/'flac';flacdir.mkdir(exist_ok=True);qadir=OUT/'qa_groups';qadir.mkdir(exist_ok=True)
 t0=time.monotonic();completed=0;net_total=0
 for g in groups:
  gid=g['group_id'];t=time.monotonic();stage='preflight';src=factory(g['unit']);before=src.stats['http_bytes_received']
  try:
   # Resume only an already committed group whose train-only files and QA hashes
   # still match the frozen source layout. This avoids refetching mixed bytes.
   prior=qadir/(gid+'.json');committed=OUT/'groups'/gid/'manifest.json'
   if prior.exists():
    if not committed.exists():raise IsolationError('QA exists without committed group')
    old=json.loads(prior.read_text());cm=json.loads(committed.read_text())
    if old['group_id']!=gid or old['source_revision']!=REV or cm['group_id']!=gid or cm['source_ids_sha256']!=g['ids_sha256']:raise IsolationError('resume provenance mismatch')
    prior_ids=[x['sample_id'] for x in old['records']]
    if len(prior_ids)!=len(set(prior_ids)) or set(prior_ids)!=set(cm['train_ids']) or policy.check_ids(prior_ids)!=prior_ids:raise IsolationError('resume membership mismatch')
    for x in cm['records']:
     raw=OUT/'groups'/gid/x['path']
     if not raw.exists() or sha(raw)!=x['sha256']:raise IsolationError('resume raw hash mismatch')
    for x in old['records']:
     if x['status']=='VALID':
      flac=flacdir/(hashlib.sha256(x['sample_id'].encode()).hexdigest()+'.flac')
      if not flac.exists() or sha(flac)!=x['flac_sha256']:raise IsolationError('resume FLAC hash mismatch')
    completed+=1
    continue
   if shutil.disk_usage(OUT).free<10*2**30:raise IsolationError('free disk <10 GiB')
   ids=adapter.read_group_ids(gid);wanted=policy.check_ids(ids)
   stage='extract';manifest=ext.extract_group(adapter,gid)
   if set(manifest['train_ids'])!=set(wanted) or set(wanted)&(policy.validation|policy.test):raise IsolationError('nontrain export')
   stage='qa';qa=[]
   for r in manifest['records']:qa.append(qa_one(r['sample_id'],OUT/'groups'/gid/r['path'],meta[r['sample_id']],flacdir))
   if len(qa)!=len(wanted):raise IsolationError('QA count mismatch')
   atomic_json(qadir/(gid+'.json'),{'group_id':gid,'source_revision':REV,'records':qa})
   if any(TMP.iterdir()):raise IsolationError('unexpected temp artifact')
   rec={'group_id':gid,'status':'COMPLETE','source_rows':len(ids),'train_exported':len(wanted),'qa_status':{k:sum(x['status']==k for x in qa) for k in sorted({x['status'] for x in qa})},'network_bytes':src.stats['http_bytes_received']-before,'audio_chunk_bytes':adapter.accounting(gid)['audio_column_range_bytes'] if gid in adapter.account else 0,'elapsed_sec':round(time.monotonic()-t,3),'peak_rss_raw':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
   with progress.open('a') as f:f.write(json.dumps(rec,sort_keys=True)+'\n')
   completed+=1;net_total+=rec['network_bytes']
   if completed%10==0:print(json.dumps({'completed_this_run':completed,'of':len(groups),'network_gib':round(net_total/2**30,3),'elapsed_sec':round(time.monotonic()-t0,1)}),flush=True)
   if net_total>11*2**30:raise IsolationError('network >11 GiB cap')
  except BaseException as e:
   rec={'group_id':gid,'status':'FAILED','stage':stage,'error_type':type(e).__name__,'network_bytes':src.stats['http_bytes_received']-before,'completed_this_run':completed}
   with progress.open('a') as f:f.write(json.dumps(rec,sort_keys=True)+'\n')
   atomic_json(summary,{'status':'STOPPED','failure':rec,'completed_this_run':completed,'network_bytes_this_run':net_total,'temporary_entries':len(list(TMP.iterdir()))});raise
 all_qa=[json.loads(p.read_text()) for p in sorted(qadir.glob('*.json'))]
 all_ids=[r['sample_id'] for g in all_qa for r in g['records']]
 if len(set(all_ids))!=len(all_ids):raise IsolationError('duplicate QA IDs')
 if args.workers==1 and (len(all_qa)!=347 or len(all_ids)!=23986):raise IsolationError('final coverage mismatch')
 if set(all_ids)&(policy.validation|policy.test):raise IsolationError('final split leakage')
 status={k:sum(r['status']==k for g in all_qa for r in g['records']) for k in sorted({r['status'] for g in all_qa for r in g['records']})}
 final={'status':'WORKER_COMPLETE_PENDING_GLOBAL_AUDIT' if args.workers>1 else 'MATERIALIZED_PENDING_FINAL_AUDIT','worker_index':args.worker_index,'workers':args.workers,'groups':len(all_qa),'train_candidates':len(all_ids),'qa_status':status,'network_bytes_this_run':net_total,'elapsed_sec_this_run':round(time.monotonic()-t0,2),'temporary_entries':len(list(TMP.iterdir())),'free_disk_bytes':shutil.disk_usage(OUT).free}
 atomic_json(summary,final);print(json.dumps(final),flush=True)
if __name__=='__main__':main()
