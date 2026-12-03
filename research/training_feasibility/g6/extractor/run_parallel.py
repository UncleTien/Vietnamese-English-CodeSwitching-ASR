"""Run four disjoint CPU/network materialization workers; stop peers on first failure."""
import argparse,json,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;G6=HERE.parent
ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
if not 1<=args.workers<=12:raise SystemExit('workers must be 1..12')
workers=[];logs=[];start=time.monotonic()
try:
 for i in range(args.workers):
  f=(G6/f'materialization_worker{i}.log').open('a');logs.append(f)
  p=subprocess.Popen([sys.executable,str(HERE/'run_full.py'),'--execute-full','--workers',str(args.workers),'--worker-index',str(i)],stdout=f,stderr=subprocess.STDOUT)
  workers.append(p)
 while True:
  states=[p.poll() for p in workers]
  counts=[]
  for i in range(args.workers):
   q=G6/f'materialization_progress_worker{i}.jsonl';counts.append(sum(1 for line in q.open() if json.loads(line).get('status')=='COMPLETE') if q.exists() else 0)
  print(json.dumps({'elapsed_sec':round(time.monotonic()-start),'completed_lines_per_worker':counts,'exit_codes':states}),flush=True)
  if any(x not in (None,0) for x in states):
   for p in workers:
    if p.poll() is None:p.send_signal(2)
   raise SystemExit('WORKER_FAILED_STOPPED_PEERS')
  if all(x==0 for x in states):break
  time.sleep(30)
finally:
 for p in workers:
  if p.poll() is None:p.send_signal(2)
 for p in workers:p.wait()
 for f in logs:f.close()
print('ALL_WORKERS_COMPLETE',flush=True)
