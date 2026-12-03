#!/usr/bin/env python3
"""G4-E3 exactly as frozen: choose ONE E2 source by the pre-registered rule, interpolate it with the pretrained model at <= 4 alphas, decode, no refinement.
usage: G4_SCRATCH=... python3 -I e3_drive.py LH_PYTHON WORK      (E2 model files under checkpoints/g4/E2/)"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); G4 = os.path.dirname(HERE); REPO = os.path.dirname(os.path.dirname(os.path.dirname(G4))); sys.path.insert(0, HERE)
import g4_analyze as A, g4_eval as E
LH, WORK = sys.argv[1:3]
P = {k: r for k, r in A.pool().items() if r["origin"] != "E3"}; S = A.select(P); a0 = E.evaluate(*E.g3_hyps("A0"))[0]
best = S.get("max_feasible_kw") or -1.0
cands = {k: r for k, r in P.items() if r["origin"] == "E2" and not r["criteria"]["T2"] and r["kw_strict"]["recall"] > best}
ratio = lambda r: (r["kw_strict"]["recall"] - a0["kw_strict"]["recall"]) / (r["fleurs"]["wer"] - a0["fleurs"]["wer"])
info = {"best_feasible_kw_before_E3": best, "eligible_sources": {k: ratio(r) for k, r in cands.items()}}
if not cands:
    info["status"] = "E3_NOT_RUN: no E2 checkpoint violates T2 with keyword recall above the best feasible candidate (frozen condition)"; json.dump(info, open(os.path.join(G4, "results/e3_decision.json"), "w"), indent=1); print(json.dumps(info, indent=1)); sys.exit(0)
src = sorted(cands, key=lambda k: (-ratio(cands[k]), -cands[k]["kw_strict"]["recall"], k))[0]
astar = 0.5 / (cands[src]["fleurs"]["wer"] - a0["fleurs"]["wer"])
alphas = sorted({round(round((astar + d) / 0.05) * 0.05, 2) for d in (-0.10, 0.0, 0.10, 0.20)}); alphas = [a for a in alphas if 0 < a < 1]
info.update(status="E3_RUN", source=src, a_star=astar, alphas=alphas)
path = os.path.join(REPO, P[src]["checkpoint"]["file"])
import hashlib
assert hashlib.sha256(open(path, "rb").read()).hexdigest() == P[src]["checkpoint"]["sha256"], "E2 source checkpoint hash differs from the run record"
info["source_file"] = os.path.relpath(path, REPO); json.dump(info, open(os.path.join(G4, "results/e3_decision.json"), "w"), indent=1); print(json.dumps(info, indent=1), flush=True)
def point(a):
    cid = "interp-e3-a%03d" % int(round(a * 100)); env = dict(os.environ, G4_THREADS="4")
    for args in ([["make", WORK, "e3", str(a), path]] if not os.path.isfile(os.path.join(REPO, "checkpoints/g4/interp", cid + ".pt")) else []) + [["decode", WORK, os.path.join(REPO, "checkpoints/g4/interp", cid + ".pt"), cid]]:
        with open(os.path.join(WORK, cid + ".log"), "a") as f: subprocess.run([LH, "-I", os.path.join(HERE, "interp_run.py")] + args, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
    print("POINT DONE", cid, flush=True)
with ThreadPoolExecutor(2) as ex: list(ex.map(point, alphas))
print("E3_COMPLETE")
