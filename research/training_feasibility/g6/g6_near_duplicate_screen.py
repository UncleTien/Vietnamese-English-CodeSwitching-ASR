"""CPU-only G6 near-duplicate screen: new train audio versus existing G5 test audio.

Uses the frozen G14/G5 fingerprint detector and only already-materialized local
audio plus audio hash ledgers. Never reads test transcripts or keyword labels.
This is a screen, not proof that all near duplicates are absent.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
G6=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'audio_pipeline/g14_src'))
from g14 import fingerprint as F

def _one(task):
    label,path,expected=task
    import soundfile as sf
    x,sr=sf.read(path,dtype='int16')
    if sr!=16000 or x.ndim!=1:raise RuntimeError('unexpected audio format: '+label)
    if hashlib.sha256(x.astype('<i2',copy=False).tobytes()).hexdigest()!=expected:
        raise RuntimeError('PCM hash mismatch: '+label)
    return label,F.fingerprint(x)

def main(batch_size=4000,workers=3):
    manifest=G6/'train_new_qa_manifest.jsonl'
    if not manifest.exists():raise SystemExit('final new-train manifest missing')
    new=[json.loads(line) for line in manifest.read_text().splitlines() if line]
    if len(new)!=len({r['sample_id'] for r in new}):raise SystemExit('duplicate new train ID')
    test_root=ROOT/'audio_pipeline/outputs/g5_test_data/internal_test'
    ledger=test_root/'ledger.jsonl'
    test=[json.loads(line) for line in ledger.read_text().splitlines() if line]
    test=[r for r in test if r.get('wav_rel') and r.get('pcm_sha256') and r.get('status') in ('VALID','WARNING')]
    test_tasks=[('T|'+r['sample_id'],test_root/'wav'/r['wav_rel'],r['pcm_sha256']) for r in sorted(test,key=lambda x:x['sample_id'])]
    train_tasks=[('N|'+r['sample_id'],ROOT/r['audio_path'],r['pcm_sha256']) for r in sorted(new,key=lambda x:x['sample_id'])]
    if not test_tasks or not train_tasks:raise SystemExit('audio screen inputs empty')
    matches=[];stats=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        protected=dict(ex.map(_one,test_tasks,chunksize=4))
        for start in range(0,len(train_tasks),batch_size):
            batch=dict(ex.map(_one,train_tasks[start:start+batch_size],chunksize=4))
            found,st=F.find_matches({**protected,**batch})
            cross=[]
            for x in found:
                a,b=x['a'],x['b']
                if {a[:2],b[:2]}!={'T|','N|'}:continue
                cross.append({'new_train_id':(a if a.startswith('N|') else b)[2:],
                              'existing_g5_test_id':(a if a.startswith('T|') else b)[2:],
                              'ber':x['ber'],'overlap_frames':x['overlap_frames']})
            matches.extend(cross);stats.append({'start':start,'new_count':len(batch),'detector':st,'cross_matches':len(cross)})
            print(json.dumps({'screened_new':min(start+batch_size,len(train_tasks)),'of':len(train_tasks),'cross_matches_so_far':len(matches)}),flush=True)
    out={'status':'SCREEN_COMPLETE_WITH_KNOWN_DETECTOR_LIMITATIONS','new_train_count':len(train_tasks),
         'existing_g5_test_count':len(test_tasks),'new_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
         'existing_g5_ledger_sha256':hashlib.sha256(ledger.read_bytes()).hexdigest(),
         'algorithm':'frozen G14/G5 Haitsma-Kalker-style subfingerprints; BER < 0.35; 256-frame block',
         'matched_new_ids':sorted({x['new_train_id'] for x in matches}),'matches':matches,'batch_stats':stats,
         'limits':'Only already authorized G5 internal_test audio screened; confirmation/full validation audio not opened. No tolerance to speed/pitch changes, re-recordings or shared audio shorter than about 3 seconds. A non-match is not proof of independence.'}
    p=G6/'near_duplicate_g5_screen.json';p.write_text(json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'status':out['status'],'matched_new_ids':len(out['matched_new_ids']),'matches':len(matches),'report':str(p)}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--batch-size',type=int,default=4000);ap.add_argument('--workers',type=int,default=3);a=ap.parse_args()
    if not 1<=a.batch_size<=5000 or not 1<=a.workers<=4:raise SystemExit('invalid resource cap')
    main(a.batch_size,a.workers)
