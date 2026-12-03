#!/usr/bin/env python3
"""Decode the 12 (model, split) jobs in the frozen order with 2 workers. Existing complete outputs are kept (resume). No metric is computed. usage: G4_SCRATCH=... python3 -I g5_decode_drive.py LH_PYTHON"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); G5 = os.path.dirname(HERE); LH = sys.argv[1]; LOG = os.path.join(G5, "results/decode_logs"); os.makedirs(LOG, exist_ok=True)
JOBS = [(m, s) for s in ("internal_test", "fleurs_test") for m in ("A0", "E3", "CSSVD_KBS", "E1", "CSSVD", "A1_LOW")]
def one(j):
    m, s = j
    if os.path.isfile(os.path.join(G5, "results/hyps", s, m + "_meta.json")): print("already done", s, m, flush=True); return True
    for stale in (os.path.join(G5, "results/hyps", s, m + ".jsonl"), os.path.join(G5, "results/hyps", s, m + ".jsonl.part")):
        assert not (os.path.isfile(stale) and stale.endswith(".jsonl")), "hypotheses without metadata: inspect before continuing: " + stale
    print(time.strftime("%H:%M:%S"), "START", s, m, flush=True)
    with open(os.path.join(LOG, "%s_%s.log" % (s, m)), "a") as f: rc = subprocess.run([LH, "-I", os.path.join(HERE, "g5_eval.py"), "decode", m, s], stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, G5_THREADS="4")).returncode
    meta = os.path.join(G5, "results/hyps", s, m + "_meta.json")
    print(time.strftime("%H:%M:%S"), "END", s, m, "rc", rc, json.load(open(meta))["decode_seconds"] if rc == 0 else "", flush=True); return rc == 0
with ThreadPoolExecutor(2) as ex: ok = list(ex.map(one, JOBS))
print("DECODE_ALL_DONE", sum(ok), "of", len(JOBS))
