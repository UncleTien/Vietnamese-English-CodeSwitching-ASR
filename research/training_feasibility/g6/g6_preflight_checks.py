"""Pre-upload checks: package integrity/scope and the full 1,134-step LR schedule with the pinned icefall Eden. usage: ... ICEFALL_DIR"""
import hashlib, json, sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; HERE = Path(__file__).resolve().parent
ice = sys.argv[1]; sys.path[:0] = [ice, ice + "/egs/librispeech/ASR/zipformer"]
import torch
from optim import Eden

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

rec = json.loads((HERE / "G6_upload_package.json").read_text()); P = ROOT / rec["folder"]
assert sha(P / "SHA256SUMS") == rec["sha256sums_sha256"]
sums = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in (P / "SHA256SUMS").read_text().splitlines() if l}
meta = json.loads((P / "dataset-metadata.json").read_text()); assert set(meta) == {"title", "id", "licenses"} and "isPrivate" not in meta
assert set(p.name for p in P.iterdir()) == set(sums) | {"SHA256SUMS", "dataset-metadata.json"} and all(sha(P / n) == h for n, h in sums.items())
rows = [json.loads(l) for l in (P / "train_manifest.jsonl").read_text().splitlines()]
want = {json.loads(l)["sample_id"] for l in (HERE / "train_new_qa_manifest_amendment1.jsonl").read_text().splitlines()}
ev = set((HERE / "confirmation_eval_ids_frozen.csv").read_text().split()[1:])
members = [n for p in sorted(P.glob("*.flacshard")) for n in zipfile.ZipFile(p).namelist()]
assert {r["sample_id"] for r in rows} == want and len(rows) == 23956 and sorted(members) == sorted(r["sample_id"] + ".flac" for r in rows) and not want & ev
assert set(rows[0]) == {"sample_id", "num_samples", "text", "normalized_target_words", "shard", "member", "flac_sha256"}

def schedule():
    p = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
    opt = torch.optim.SGD([{"params": [p[0]], "lr": 0.0045}, {"params": [p[1]], "lr": 0.00045}], lr=0.0045)
    s = Eden(opt, 100000.0, 100.0); out = []
    for i in range(1134):
        if i % 378 == 0: s.step_epoch(i // 378)
        s.step_batch(i + 1); out.append(tuple(g["lr"] for g in opt.param_groups))
    return out
a, b = schedule(), schedule()
assert a == b and all(abs(y / x - 0.1) < 1e-12 for x, y in a)
res = {"package": "PASS", "package_files": len(sums) + 2, "clips": len(rows), "lr_steps": len(a), "lr_first": a[0], "lr_step_500": a[499], "lr_last": a[-1], "lr_schedule_sha256": hashlib.sha256(json.dumps(a).encode()).hexdigest(),
       "note": "one schedule function drives both arms; the run logs are compared step by step by the acceptance check"}
(HERE / "G6_preflight_checks.json").write_text(json.dumps(res, indent=2) + "\n"); print(json.dumps(res))
