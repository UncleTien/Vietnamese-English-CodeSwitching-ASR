#!/usr/bin/env python3
"""Independent check of a returned G6 result ZIP. usage: g6_acceptance_check.py ZIP --criteria C.json --out OUT.json
PASS means: both arms ran all registered steps with the frozen plans, matched seed and learning rates. It is not a research result."""
import argparse, io, json, zipfile

ap = argparse.ArgumentParser(); ap.add_argument("zip"); ap.add_argument("--criteria", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
C = json.load(open(a.criteria)); R, A = C["recipe"], C["arms"]; items = []
def need(i, ok, detail=""): items.append({"id": i, "ok": bool(ok), "detail": str(detail)[:300]})
try:
    z = zipfile.ZipFile(a.zip); J = lambda n: json.loads(z.read(n)); names = set(z.namelist())
    st = J("stage_g6_train.json"); need("A0.stage_pass", st["status"] == "PASS" and not st["hard_failures"], st.get("hard_failures"))
    for cid in ("A1.pins", "A2.frozen_plans", "A3.data", "G30.A0_reproduces_G2", "G30.smoke_passed", "B1.both_arms_completed_all_steps"):
        need("S1." + cid, any(c["id"] == cid and c["ok"] is True for c in st["checks"]))
    logs = {}; init = {}
    for arm in ("control", "diverse"):
        d = "runs/g6-e6-%s-s1/" % arm; run = J(d + "run.json"); logs[arm] = [json.loads(l) for l in z.read(d + "train_log.jsonl").decode().splitlines() if l]
        need("V1.%s_complete" % arm, run["status"] == "COMPLETE" and run["steps_completed"] == R["steps"] and len(logs[arm]) == R["steps"], run.get("error"))
        init[arm] = run.get("initial_state_sha256")
        need("V2.%s_plan" % arm, run["plan_sha256"] == A[arm]["plan_sha256"])
        need("V3.%s_seed_lr" % arm, run["seed"] == R["seed"] and run["encoder_lr"] == R["encoder_lr"] and run["output_lr"] == R["output_lr"])
        need("V4.%s_checkpoints" % arm, [c["step"] for c in run["checkpoints"]] == R["checkpoint_steps"])
        need("V5.%s_finite" % arm, sum(not r["finite"] for r in logs[arm]) <= 0.01 * R["steps"])
        need("V6.%s_reload" % arm, run["reload_agreement"]["identical"] >= run["reload_agreement"]["compared"] - 1)
    need("V8.identical_initial_state", init["control"] is not None and init["control"] == init["diverse"], init)
    key = lambda rows: [(r.get("lr_encoder"), r.get("lr_output")) for r in rows if r["finite"]]
    need("V7.identical_lr_schedule", len(logs["control"]) == len(logs["diverse"]) and all(x.get("lr_encoder") == y.get("lr_encoder") and x.get("lr_output") == y.get("lr_output") for x, y in zip(logs["control"], logs["diverse"]) if x["finite"] and y["finite"]))
    overall = "PASS" if all(i["ok"] for i in items) else "FAIL"; reason = ",".join(i["id"] for i in items if not i["ok"]) or "all checks"
except Exception as e:
    overall, reason = "FAIL", "unreadable evidence: %r" % e; need("X.readable", False, reason)
json.dump({"overall": overall, "reason": reason, "integrity": items}, open(a.out, "w"), indent=1)
print(overall, reason)
