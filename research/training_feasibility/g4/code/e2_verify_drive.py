#!/usr/bin/env python3
"""Amendment AM1-1: hash-check and locally reload-decode every saved E2 epoch checkpoint (CPU, 2 workers). usage: G4_SCRATCH=... python3 -I e2_verify_drive.py LH_PYTHON WORK"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import g4_analyze as A
LH, WORK = sys.argv[1:3]; todo = []
for rid, (r, d) in A.e2_runs().items():
    for ep in r["epochs"]:
        p = A.e2_local_path(rid, ep["epoch"]); assert p, ("model file missing", rid, ep["epoch"])
        h = A.E.S.hashlib.sha256(open(p, "rb").read()).hexdigest(); assert h == ep["model_checkpoint"]["sha256"], ("hash differs", p)
        todo.append((rid, ep, d, p))
print("hash-verified model files:", len(todo), flush=True)
def one(t):
    rid, ep, d, p = t; tag = "%s-ep%d-local" % (rid, ep["epoch"])
    if not os.path.isfile(os.path.join(A.RES, "hyps", tag + "_meta.json")):
        with open(os.path.join(WORK, tag + ".log"), "a") as f: subprocess.run([LH, "-I", os.path.join(HERE, "interp_run.py"), "decode", WORK, p, tag], stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, G4_THREADS="4"), check=True)
    info = A.e2_verification(rid, ep, d); print(time.strftime("%H:%M:%S"), rid, "ep", ep["epoch"], "valid", info["valid"], "val", info["validation"], "fleurs", info["fleurs"], flush=True); return info["valid"]
order = sorted(todo, key=lambda t: (-t[1]["epoch"], t[0]))
with ThreadPoolExecutor(2) as ex: ok = list(ex.map(one, order))
print("E2_VERIFY_COMPLETE valid", sum(ok), "of", len(ok))
