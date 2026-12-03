"""Local, metadata only: train near-duplicate components (from the accepted run-2 duplicates report, exported train ids) + a sanity check of the frozen KBS weights."""
import collections, glob, json, os, sys, random
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path[:0] = [os.path.join(REPO, "audio_pipeline/g3_src"), os.path.join(REPO, "audio_pipeline/src"), os.path.join(REPO, "research/training_feasibility/g2"), os.path.join(REPO, "research/training_feasibility/g14")]
from g3 import metrics as M, plan
import g2_score as S, keyword_policy_reference as K
HERE = os.path.dirname(os.path.abspath(__file__))
Mn, dup, dis = S.load_context(); train = {s: r for s, r in Mn.items() if r["_split"] == "train"}; assert len(train) == 12597
E = sorted(glob.glob(os.path.join(REPO, "research/training_feasibility/reports/kaggle_runs/g14-materialize-run2/extracted_*")))[-1]
pairs = [(x["a"], x["b"]) for x in json.load(open(os.path.join(E, "duplicates_report.json")))["near"]["matches"] if x["a"] in train and x["b"] in train]
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for a, b in pairs: par[find(a)] = find(b)
comp = collections.defaultdict(list)
for x in par: comp[find(x)].append(x)
clusters = sorted(sorted(c) for c in comp.values())
assert len(pairs) == 634 and len(clusters) == 542 and sum(map(len, clusters)) == 1144, (len(pairs), len(clusters))
json.dump(clusters, open(os.path.join(HERE, "train_neardup_clusters.json"), "w"))
# equality of the matcher with the APPROVED reference
rnd = random.Random(0); n = 0
for s, r in Mn.items():
    t = r["normalized_text"].split()
    for k in r["normalized_target_words"] + [" ".join(t[:2])]:
        assert M.count_strict(t, k) == K.count_strict(t, k) and M.count_normalized(t, k) == K.count_normalized(t, k); n += 1
rows = [{"sample_id": s, "num_samples": int(r["duration_sec"] * 16000), "text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"], "channel_id": r.get("channel_id")} for s, r in train.items()]
w, info = plan.keyword_weights(rows, clusters)
uni = [plan.uniform_epoch(rows, 20261128 + e, 30000) for e in range(4)]; kbs = [plan.kbs_epoch(rows, w, 20261128 + e, 30000, len(uni[e])) for e in range(4)]
out = {"matcher_equality_checks": n, "kbs": {k: v for k, v in info.items() if k not in ("strict", "f")}, "uniform": plan.exposure(rows, uni, info), "kbs_exposure": plan.exposure(rows, kbs, info), "note": "durations approximated from metadata; the kernel recomputes on exact sample counts"}
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(HERE, "kbs_local_sanity.json"), "w"), indent=1)
