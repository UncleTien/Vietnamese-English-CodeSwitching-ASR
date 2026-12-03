"""G6 conditional real mixed-row-group pilot. Explicit --execute-real-pilot only.
No validation/test waveform decode or reference column access. One frozen group.
"""
from __future__ import annotations
import argparse,gzip,hashlib,json,os,resource,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'audio_pipeline/src'))
from prep_v2 import hf_meta as H,audio as A,flac_shards as F
from train_only import Extractor,Policy,IsolationError
from parquet_adapter import ParquetMixedAdapter
from exact_range import MeteredExactRangeSource
import numpy as np
REV='21beffb18c4974550a4bec66adb59c516cad1947'
OUT=ROOT/'audio_pipeline/outputs/g6_train_only'
TMP=ROOT/'audio_pipeline/outputs/g6_isolated_tmp'
REPORT=ROOT/'research/training_feasibility/g6/pilot_result.json'
G13=ROOT/'audio_pipeline/dist/g13v5-pilot-bundle/hf_metadata_evidence/hf_metadata_report.json'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def train_metadata(ids):
 p=ROOT/'audio_pipeline/outputs/experiment_candidates/exp1_p2_v1/train_candidate.jsonl.gz';found={}
 with gzip.open(p,'rt') as f:
  for line in f:
   r=json.loads(line)
   if r['sample_id'] in ids:found[r['sample_id']]={'duration_sec':r['duration_sec'],'label_source':r['label_source'],'channel_id':r['channel_id'],'youtube_id':r['youtube_id'],'group_id':r['group_id']}
 if set(found)!=set(ids):raise IsolationError('train metadata missing')
 return found
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute-real-pilot',action='store_true');args=ap.parse_args()
 if not args.execute_real_pilot:raise SystemExit('DRY_ONLY: pass --execute-real-pilot after amendment gates')
 rights=(ROOT/'research/training_feasibility/authorization/g0_rights_confirmation_2026-11-26.md').read_text()
 amendment=(ROOT/'research/training_feasibility/g6/G6_protocol_amendment_CONDITIONAL.md').read_text()
 if 'Tôi cho phép sử dụng dataset để xử lý audio' not in rights or 'Phê duyệt có điều kiện' not in amendment:raise IsolationError('authorization/amendment gate not verified')
 pin=json.loads((HERE/'pilot_group.json').read_text());g=pin['group'];gi=HERE/'group_index.json'
 if digest(gi)!=pin['group_index_sha256']:raise IsolationError('group index changed')
 policy=Policy(HERE,REV); assert len(policy.train)==36583 and len(policy.validation)==4980 and len(policy.test)==4983
 expected=json.loads(G13.read_text())['parquet_schema']['columns_first_shard']
 for d in (OUT,TMP):
  d.mkdir(parents=True,exist_ok=True);os.chmod(d,0o700)
 if any(TMP.iterdir()):raise IsolationError('isolated temp directory not empty before pilot')
 os.environ['TMPDIR']=str(TMP)
 url=H.hf_url('nhatminh/code_switch_OM',REV,g['unit'])
 src=MeteredExactRangeSource(url,max_bytes=80*2**20,max_requests=80)
 adapter=ParquetMixedAdapter(policy,gi,lambda unit:src,real_source=True,expected_schema=expected,per_group_cap=40*2**20)
 t=time.monotonic();stage='preflight';result={'status':'IN_PROGRESS','revision':REV,'group_id':g['group_id'],'group_index_sha256':pin['group_index_sha256'],'train_allowed_expected':pin['train_allowed_count'],'nontrain_waveforms_decoded':0,'nontrain_records_exported':0}
 try:
  ids=adapter.read_group_ids(g['group_id']);wanted=policy.check_ids(ids)
  if len(wanted)!=pin['train_allowed_count']:raise IsolationError('train count drift')
  stage='extract';m=Extractor(policy,OUT).extract_group(adapter,g['group_id'])
  if set(m['train_ids'])!=set(wanted) or set(m['train_ids']) & (policy.validation|policy.test):raise IsolationError('nontrain export')
  meta=train_metadata(wanted)
  stage='train_only_decode_qa';qa=[];flacdir=OUT/'flac_pilot';flacdir.mkdir(exist_ok=True)
  for row in m['records']:
   sid=row['sample_id'];payload=(OUT/'groups'/g['group_id']/row['path']).read_bytes()
   wave,sr,info=A.decode_bytes(payload);mono,conv=A.to_target(wave,sr)
   dur=len(mono)/16000;diff=dur-float(meta[sid]['duration_sec'])
   pcm=np.clip(np.round(mono*32768),-32768,32767).astype(np.int16)
   clipping=float((np.abs(pcm.astype(np.int32))>=32700).mean()) if len(pcm) else 1.0
   rms=float(np.sqrt(np.mean(mono.astype(np.float64)**2))) if len(mono) else 0.0
   fb,ph=F.encode_flac(pcm,16000)
   if not F.verify_lossless(fb,ph):raise IsolationError('FLAC lossless check failed')
   fp=flacdir/(hashlib.sha256(sid.encode()).hexdigest()+'.flac');fp.write_bytes(fb)
   status='FAILED' if not len(mono) or abs(diff)>.15 or rms==0 else ('EXCLUDE_CLIPPING' if clipping>=.01 else 'VALID')
   qa.append({'sample_id':sid,'status':status,'source_format':info['format'],'source_sample_rate':sr,'source_channels':info['channels'],'duration_sec':round(dur,5),'duration_diff_sec':round(diff,5),'clipping_fraction':round(clipping,6),'rms':round(rms,6),'pcm_sha256':ph,'flac_sha256':hashlib.sha256(fb).hexdigest(),'label_source':meta[sid]['label_source']})
  if len(qa)!=len(wanted) or any(x['status']=='FAILED' for x in qa):raise IsolationError('pilot audio integrity failure')
  stage='final_audit';result.update({'status':'PASS','source_rows_parsed':len(ids),'train_bytes_exported':m['resource']['train_bytes_persisted'],'network_bytes_actual':src.stats['http_bytes_received'],'http_requests_actual':src.stats['requests'],'http_retries':src.stats['retries'],'audio_chunk_bytes_actual':adapter.accounting(g['group_id'])['audio_column_range_bytes'],'decoded_train_waveforms':len(qa),'qa_status_counts':{k:sum(x['status']==k for x in qa) for k in sorted({x['status'] for x in qa})},'qa':qa,'output_manifest_sha256':digest(OUT/'groups'/g['group_id']/'manifest.json'),'elapsed_sec':round(time.monotonic()-t,3),'peak_rss_raw':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'temporary_dir_entries_after':len(list(TMP.iterdir())),'output_bytes':sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())})
 except BaseException as e:
  result.update({'status':'FAILED','failure_stage':stage,'failure_type':type(e).__name__,'elapsed_sec':round(time.monotonic()-t,3),'network_bytes_actual':src.stats['http_bytes_received'],'http_requests_actual':src.stats['requests'],'temporary_dir_entries_after':len(list(TMP.iterdir()))})
  REPORT.write_text(json.dumps(result,indent=2)+'\n');raise
 REPORT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('status','group_id','source_rows_parsed','decoded_train_waveforms','network_bytes_actual','qa_status_counts','elapsed_sec','temporary_dir_entries_after')}))
if __name__=='__main__':main()
