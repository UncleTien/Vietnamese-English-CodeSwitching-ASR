#!/usr/bin/env python3
"""Candidate pool, frozen selection rule, Pareto front and G4-A check. Everything on development data (validation + FLEURS dev).
usage: python3 -I g4_analyze.py            (uses whatever of E1 / E2 / E3 evidence exists and says what is missing)"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); G4 = os.path.dirname(HERE); TF = os.path.dirname(G4); REPO = os.path.dirname(os.path.dirname(TF)); RES = os.path.join(G4, "results")
sys.path.insert(0, HERE)
import g4_eval as E
PROTO = E.PROTO
a0r, a0p = E.evaluate(*E.g3_hyps("A0")); _, cp = E.evaluate(*E.g3_hyps("g3b-C-u-s0"))

def score(v, f):
    res, p = E.evaluate(v, f); res["vs_A0"] = E.paired(p, a0p); res["vs_CSSVD_s0"] = E.paired(p, cp); res["criteria"] = E.criteria(res, res["vs_A0"], a0r)
    res["hyps"] = {"validation": os.path.relpath(v, REPO), "fleurs": os.path.relpath(f, REPO)}; return res

def cached(key, v, f):
    d = os.path.join(RES, "scores"); os.makedirs(d, exist_ok=True); p = os.path.join(d, key + ".json"); h = [E.S.hashlib.sha256(open(x, "rb").read()).hexdigest() for x in (v, f)]
    if os.path.isfile(p):
        r = json.load(open(p))
        if r.get("input_sha256") == h: return r
    r = score(v, f); r["input_sha256"] = h; json.dump(r, open(p, "w"), indent=1); return r

def e2_runs():
    out = {}
    for rp in glob.glob(os.path.join(TF, "reports/kaggle_runs/g4-e2-layerwise-run*/extracted_*/runs/*/run.json")):
        r = json.load(open(rp)); out[r["run_id"]] = (r, os.path.dirname(rp))
    return out

def e2_local_path(rid, k):
    hits = glob.glob(os.path.join(REPO, "checkpoints/g4/E2", "**", rid, "epoch%d.pt" % k), recursive=True); return hits[0] if len(hits) == 1 else None

def e2_verification(rid, ep, d):
    k = ep["epoch"]; cid = "%s-ep%d" % (rid, k); mp = os.path.join(RES, "hyps", cid + "-local_meta.json"); path = e2_local_path(rid, k)
    if not os.path.isfile(mp) or path is None: return None
    meta = json.load(open(mp)); out = {"local_path": os.path.relpath(path, REPO), "sha256_matches_run_record": meta["checkpoint_sha256"] == ep["model_checkpoint"]["sha256"]}
    for split, short in (("validation", "val"), ("fleurs", "fleurs")):
        a = {r["id"]: r["tokens"] for r in E.jl(os.path.join(d, "hyps_%s_epoch%d.jsonl" % (short, k)))}; b = {r["id"]: r["tokens"] for r in E.jl(os.path.join(RES, "hyps", cid + "-local_%s.jsonl" % split))}
        assert set(a) == set(b); out[split] = {"compared": len(a), "identical": sum(a[i] == b[i] for i in a)}
    out["valid"] = out["sha256_matches_run_record"] and all(out[s]["identical"] >= 0.99 * out[s]["compared"] for s in ("validation", "fleurs")); return out

def pool():
    P = {}
    for rid, r in E.G3["runs"].items():
        if not rid.startswith(("g3a-", "g3b-")) or r["seed_index"] != 0: continue
        res = cached("G3_" + rid, *E.g3_hyps(rid)); res.update(origin="G3", order=(0, r["epochs_completed"]), trainable=r["trainable_params"]); P[rid] = res
    for meta in glob.glob(os.path.join(RES, "hyps", "interp-*_meta.json")):
        cid = os.path.basename(meta)[:-10]; v, f = (os.path.join(RES, "hyps", cid + "_%s.jsonl" % s) for s in ("validation", "fleurs"))
        info = json.load(open(os.path.join(REPO, "checkpoints/g4/interp", cid + ".json")))
        assert json.load(open(meta))["checkpoint_sha256"] == info["sha256"], cid
        res = cached(cid, v, f); res.update(origin="E3" if info["family"] == "e3" else "E1", alpha=info["alpha"], family=info["family"], order=(info["alpha"], 0), trainable=68625511, checkpoint={"path": info["file"], "sha256": info["sha256"]}); P[cid] = res
    for rid, (r, d) in e2_runs().items():
        for ep in r.get("epochs", []):
            k = ep["epoch"]; cid = "%s-ep%d" % (rid, k); info = e2_verification(rid, ep, d)
            if info is None or not info["valid"]: continue                  # amendment AM1-1: only checkpoints whose local reload decode reproduces the in-kernel hypotheses are candidates
            v, f = (os.path.join(RES, "hyps", cid + "-local_%s.jsonl" % s) for s in ("validation", "fleurs")); res = cached(cid, v, f)
            kern = ep.get("validation"); assert kern is None or abs(res["wer"] - kern["wer"]) < 0.1, ("local score of the reloaded checkpoint differs from the in-kernel score", cid, res["wer"], kern["wer"])
            res.update(origin="E2", run_id=rid, epoch=k, order=(0, k), trainable=r["trainable_params"], reload_verification=info, checkpoint={"sha256": ep["model_checkpoint"]["sha256"], "file": info["local_path"]}); P[cid] = res
    return P

def feasible(r): return r["criteria"]["T2"] and r["criteria"]["T3"]

def select(P):
    F = {k: r for k, r in P.items() if feasible(r)}
    if not F: return {"feasible": 0, "selected": None}
    top = max(r["kw_strict"]["recall"] for r in F.values())
    near = [k for k, r in F.items() if top - r["kw_strict"]["recall"] < 1.0]
    best = sorted(near, key=lambda k: (F[k]["fleurs"]["wer"], F[k]["order"], k))[0]
    return {"feasible": len(F), "max_feasible_kw": top, "within_1_point": sorted(near), "selected": best}

def pareto(P):
    pts = sorted(P, key=lambda k: (P[k]["fleurs"]["wer"], -P[k]["kw_strict"]["recall"], k)); front, best = [], -1.0
    for k in pts:
        if P[k]["kw_strict"]["recall"] > best + 1e-12: front.append(k); best = P[k]["kw_strict"]["recall"]
    return front

def g4a(r):
    c = r["vs_CSSVD_s0"]["kw_strict"]; return bool(all(r["criteria"][t] for t in ("T1", "T2", "T3")) and r["kw_strict"]["recall"] >= 41.55 and (c["ci95"][0] > 0 or c["ci95"][1] < 0) and c["diff"] > 0)

if __name__ == "__main__":
    P = pool(); S = select(P); fr = pareto(P)
    out = {"schema": "g4.selection/1", "data_role": "development / model selection: NOT independent confirmation", "pool_size": len(P), "by_origin": {o: sum(r["origin"] == o for r in P.values()) for o in ("G3", "E1", "E2", "E3")},
           "selection": S, "pareto_front": fr, "G4_A_met_by": sorted(k for k, r in P.items() if g4a(r)), "all_four_targets_met_by": sorted(k for k, r in P.items() if all(r["criteria"]["targets"].values())),
           "systems": {k: {x: r[x] for x in ("origin", "wer", "cer", "kw_strict", "kw_norm_recall", "kfp_rate", "fleurs", "criteria", "groups", "vs_A0", "vs_CSSVD_s0", "heuristic_token_accuracy", "S", "D", "I") if x in r} for k, r in P.items()}}
    json.dump(out, open(os.path.join(RES, "g4_selection.json"), "w"), indent=1)
    print("%-40s %-3s %6s %6s %6s %7s %5s %s" % ("candidate", "org", "WER", "CER", "KW", "FLEURS", "T123", "pareto"))
    for k in sorted(P, key=lambda k: (P[k]["origin"], k)):
        r = P[k]; print("%-40s %-3s %6.2f %6.2f %6.2f %7.3f %5s %s" % (k, r["origin"], r["wer"], r["cer"], r["kw_strict"]["recall"], r["fleurs"]["wer"], "".join("Y" if r["criteria"][t] else "n" for t in ("T1", "T2", "T3")), "*" if k in fr else ""))
    print("SELECTION", json.dumps(S)); print("G4-A met by:", out["G4_A_met_by"]); print("all four targets met by:", out["all_four_targets_met_by"])
