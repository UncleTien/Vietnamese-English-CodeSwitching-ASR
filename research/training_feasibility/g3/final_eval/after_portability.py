"""Wait (background) until the portability job has finished, then run: usage: after_portability.py PORT_LOG PHASE_TAG TRACK MODEL..."""
import subprocess, sys, time, os
log, tag, track, models = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
here = os.path.dirname(os.path.abspath(__file__))
for _ in range(2000):
    if "ALLDONE" in open(log, errors="replace").read(): break
    time.sleep(15)
else: sys.exit("portability did not finish")
print("portability finished at", time.strftime("%H:%M:%S"), flush=True)
r = os.path.join(here, "run_final_eval.py")
subprocess.run([sys.executable, "-I", r, "decode", track] + models, check=True)
if all(os.path.isfile(os.path.join(here, "results", track, m, "run_meta.json")) for m in models):
    subprocess.run([sys.executable, "-I", r, "score", track, tag] + models, check=True)
else: sys.exit("a decode failed: not scoring")
print("DONE", track, tag, time.strftime("%H:%M:%S"))
