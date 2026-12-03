"""T3 on the pretrained baseline (G2 greedy hypotheses), measured BEFORE any G3 training. Local metadata only."""
import glob, gzip, json, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path[:0] = [os.path.join(REPO, "audio_pipeline/g3_src"), os.path.join(REPO, "audio_pipeline/src"), os.path.join(REPO, "research/training_feasibility/g2")]
from g3 import metrics as M
import g2_score as S
Mn, dup, dis = S.load_context()
train = [{"text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"]} for r in Mn.values() if r["_split"] == "train"]
val = {s: r for s, r in Mn.items() if r["_split"] == "validation"}; assert len(train) == 12597 and len(val) == 1436
vocab = M.train_vocabulary(train)
H = glob.glob(os.path.join(REPO, "research/training_feasibility/reports/kaggle_runs/g2-baseline-run1/extracted_*/hyps_val_greedy.jsonl"))[-1]
hy = {r["id"]: " ".join(S.norm(r["text"])) for r in map(json.loads, open(H))}
q = M.quick_scores({s: r["normalized_text"] for s, r in val.items()}, hy, {s: r["normalized_target_words"] for s, r in val.items()}, M.by_first(vocab))
q["train_vocabulary_types"] = len(vocab)
print(json.dumps(q, indent=1)); json.dump(q, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t3_baseline_A0.json"), "w"), indent=1)
