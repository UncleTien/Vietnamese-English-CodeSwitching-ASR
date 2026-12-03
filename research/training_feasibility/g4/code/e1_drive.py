#!/usr/bin/env python3
"""Drive G4-E1 exactly as frozen: A0 environment check, 6 grid points, scoring, deterministic refinement (<= 2 points). Stops on the first failure.
usage: G4_SCRATCH=... python3 -I e1_drive.py LH_PYTHON WORK"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); G4 = os.path.dirname(HERE); TF = os.path.dirname(G4); REPO = os.path.dirname(os.path.dirname(TF))
sys.path.insert(0, HERE)
LH, WORK = sys.argv[1:3]; RES = os.path.join(G4, "results"); H = os.path.join(RES, "hyps"); PROTO = json.load(open(os.path.join(REPO, "audio_pipeline/config/g4_protocol_v1.json")))
import g4_eval as E

def sh(args, log):
    env = dict(os.environ, G4_THREADS="4")
    with open(log, "a") as f: rc = subprocess.run([LH, "-I", os.path.join(HERE, "interp_run.py")] + args, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if rc: raise RuntimeError("failed: %s (see %s)" % (args, log))

def point(fam, a):
    cid = "interp-%s-a%03d" % (fam, int(round(a * 100))); ck = os.path.join(REPO, "checkpoints/g4/interp", cid + ".pt")
    if not os.path.isfile(ck): sh(["make", WORK, fam, str(a), os.path.join(REPO, PROTO["E1"]["checkpoints"][fam]["path"])], os.path.join(WORK, cid + ".log"))
    if not os.path.isfile(os.path.join(H, cid + "_meta.json")): sh(["decode", WORK, ck, cid], os.path.join(WORK, cid + ".log"))
    print(time.strftime("%H:%M:%S"), "POINT DONE", cid, flush=True); return cid

a0r, a0p = E.evaluate(*E.g3_hyps("A0")); cr, cp = E.evaluate(*E.g3_hyps("g3b-C-u-s0"))
def score(v, f):
    res, p = E.evaluate(v, f); res["vs_A0"] = E.paired(p, a0p); res["vs_CSSVD_s0"] = E.paired(p, cp); res["criteria"] = E.criteria(res, res["vs_A0"], a0r); res["hyps"] = {"validation": os.path.relpath(v, REPO), "fleurs": os.path.relpath(f, REPO)}; return res
scored = lambda cid: score(os.path.join(H, cid + "_validation.jsonl"), os.path.join(H, cid + "_fleurs.jsonl"))
feasible = lambda r: r["criteria"]["T2"] and r["criteria"]["T3"]

# environment check: the pretrained model decoded here must equal the T4 hypotheses token for token
if not os.path.isfile(os.path.join(H, "A0local_meta.json")): sh(["decode", WORK, "A0", "A0local"], os.path.join(WORK, "A0local.log"))
for split, ref in zip(("validation", "fleurs"), E.g3_hyps("A0")):
    a = {r["id"]: r["tokens"] for r in E.jl(ref)}; b = {r["id"]: r["tokens"] for r in E.jl(os.path.join(H, "A0local_%s.jsonl" % split))}
    same = sum(a[i] == b[i] for i in a); print("ENV CHECK", split, same, "/", len(a), flush=True); assert same == len(a), "local decoding does not reproduce the T4 hypotheses of the pretrained model: stop"

grid = [(f, a) for f in ("lo", "hi") for a in PROTO["E1"]["grid"][f]]
with ThreadPoolExecutor(2) as ex: list(ex.map(lambda x: point(*x), grid))
R = {}
def add(fam, a, cid, res): res.update(family=fam, alpha=a); R[cid] = res; print("%-18s KW %.2f FL %.4f WER %.2f CER %.2f feasible %s" % (cid, res["kw_strict"]["recall"], res["fleurs"]["wer"], res["wer"], res["cer"], feasible(res)), flush=True)
for f, a in grid: cid = "interp-%s-a%03d" % (f, int(round(a * 100))); add(f, a, cid, scored(cid))
dump = lambda extra: json.dump(dict({"schema": "g4.e1/1", "data_role": "development / model selection", "points": R}, **extra), open(os.path.join(RES, "e1_metrics.json"), "w"), indent=1, ensure_ascii=False)
dump({"stage": "grid"})
# ---- frozen refinement rule
ends = {"lo": "g3b-A1sup-lrp00045-u-s0", "hi": "g3b-A1-u-s0"}
fam_pts = {}
for f, rid in ends.items():
    pts = {0.0: score(*E.g3_hyps("A0")), 1.0: score(*E.g3_hyps(rid))}
    pts.update({R[c]["alpha"]: R[c] for c in R if R[c]["family"] == f}); fam_pts[f] = pts
best = {f: max((r["kw_strict"]["recall"] for a, r in p.items() if a > 0 and feasible(r)), default=None) for f, p in fam_pts.items()}
if any(v is not None for v in best.values()): better = max(("lo", "hi"), key=lambda f: (best[f] if best[f] is not None else -1, f == "lo"))
else: better = max(("lo", "hi"), key=lambda f: (fam_pts[f][min(a for a, r in fam_pts[f].items() if not feasible(r))]["kw_strict"]["recall"], f == "lo"))
P = fam_pts[better]; af = max((a for a, r in P.items() if feasible(r)), default=0.0); bigger = [a for a, r in P.items() if a > af and not feasible(r)]
ref_pts = []
if bigger:
    ai = min(bigger)
    cand = [ai - 0.05, ai - 0.10] if af == 0.0 else [af + 0.05, af + 0.10]
    ref_pts = sorted({round(c, 2) for c in cand if (c > 1e-9 if af == 0.0 else c < ai - 1e-9) and all(abs(c - a) > 1e-9 for a in P)})[:2]
info = {"better_family": better, "largest_feasible_alpha": af, "smallest_infeasible_alpha_above": min(bigger) if bigger else None, "refinement_points": ref_pts, "best_feasible_kw_by_family_on_grid": best}
print("REFINEMENT", json.dumps(info), flush=True)
with ThreadPoolExecutor(2) as ex: list(ex.map(lambda a: point(better, a), ref_pts))
for a in ref_pts: cid = "interp-%s-a%03d" % (better, int(round(a * 100))); add(better, a, cid, scored(cid))
dump({"stage": "complete", "refinement": info})
print("E1_COMPLETE", flush=True)
