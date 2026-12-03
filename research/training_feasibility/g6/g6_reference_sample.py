"""Prepare a blinded human-QA worksheet from *already observed* G5 artifacts."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research/training_feasibility/g2"))
sys.path.insert(0, str(ROOT / "audio_pipeline/g3_src"))
import g2_score  # noqa: E402 — reuse frozen normalizer/context, never score new models
from g3.metrics import count_strict  # noqa: E402

EVAL = ROOT / "audio_pipeline/outputs/g5_test_data/eval/internal_test.jsonl"
HYPS = ROOT / "research/training_feasibility/g5/results/hyps/internal_test"
SALT = "G6-human-QA-v1-2026-12-01"


def rank(tag: str, sample_id: str) -> str:
    return hashlib.sha256((SALT + "|" + tag + "|" + sample_id).encode()).hexdigest()


def load_hyps(model: str) -> dict[str, str]:
    return {r["id"]: r["text"] for r in map(json.loads, (HYPS / (model + ".jsonl")).open())}


def main() -> None:
    context, _, _ = g2_score.load_context()
    freq = collections.Counter()
    for r in context.values():
        if r["_split"] != "train":
            continue
        toks = r["normalized_text"].split()
        for k, n in collections.Counter(r["normalized_target_words"]).items():
            freq[k] += min(n, count_strict(toks, k))
    refs = {r["sample_id"]: r for r in map(json.loads, EVAL.open()) if r["primary"]}
    a0, e3 = load_hyps("A0"), load_hyps("E3")
    assert len(refs) == 4577 and set(refs) <= set(a0) & set(e3)
    rare, unseen = set(), set()
    for sid, r in refs.items():
        toks, pred = r["normalized_text"].split(), g2_score.norm(e3[sid])
        for k, n in collections.Counter(r["normalized_target_words"]).items():
            den = min(n, count_strict(toks, k))
            if den and count_strict(pred, k) < den:
                if 1 <= freq[k] <= 4:
                    rare.add(sid)
                elif freq[k] == 0:
                    unseen.add(sid)
    chosen = []
    for tag, pool, target in (("random", set(refs), 50),
                              ("rare_error", rare, 30),
                              ("train_unseen_error", unseen, 30)):
        available = sorted(pool - {sid for _, sid in chosen}, key=lambda sid: rank(tag, sid))
        if len(available) < target:
            raise RuntimeError(f"insufficient {tag} cases: {len(available)} < {target}")
        chosen += [(tag, sid) for sid in available[:target]]
    assert len(chosen) == len({sid for _, sid in chosen}) == 110
    rows1, rows2, keys = [], [], []
    for tag, sid in chosen:
        r = refs[sid]
        audio = ROOT / "audio_pipeline/outputs/g5_test_data" / r["wav"]
        assert audio.is_file(), f"missing authorized G5 audio: {sid}"
        swap = int(rank("pred_order", sid), 16) % 2 == 1
        pa, pb = (e3[sid], a0[sid]) if swap else (a0[sid], e3[sid])
        base = {"audit_id": f"G6QA-{len(rows1)+1:03d}", "stratum": tag,
                "sample_id": sid, "audio_path": str(audio)}
        rows1.append({**base, "independent_transcript": "", "audio_intelligibility": "",
                      "english_keyword_spoken": "", "keyword_spelling": "", "uncertain": "", "annotator": "", "notes": ""})
        rows2.append({"audit_id": base["audit_id"], "prediction_A": pa, "prediction_B": pb,
                      "prediction_A_correct": "", "prediction_B_correct": "",
                      "reference_correct": "", "reference_ambiguity": "", "error_category": "", "adjudication_notes": ""})
        keys.append({"audit_id": base["audit_id"], "sample_id": sid,
                     "prediction_A_model": "E3" if swap else "A0", "prediction_B_model": "A0" if swap else "E3",
                     "machine_reference": r["normalized_text"], "machine_keywords": r["normalized_target_words"]})
    def write_csv(path, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_csv(HERE / "reference_audit_phase1.csv", rows1)
    write_csv(HERE / "reference_audit_phase2.csv", rows2)
    (HERE / "reference_audit_sealed_key.json").write_text(json.dumps(keys, ensure_ascii=False, indent=2)+"\n")
    info = {"status": "SAMPLING_PREPARED_HUMAN_QA_NOT_PERFORMED", "seed_material": SALT,
            "counts": dict(collections.Counter(t for t,_ in chosen)), "rare_error_candidates": len(rare),
            "unseen_error_candidates": len(unseen), "unique_selected": len(chosen),
            "phase1_sha256": hashlib.sha256((HERE / "reference_audit_phase1.csv").read_bytes()).hexdigest(),
            "phase2_sha256": hashlib.sha256((HERE / "reference_audit_phase2.csv").read_bytes()).hexdigest(),
            "sealed_key_sha256": hashlib.sha256((HERE / "reference_audit_sealed_key.json").read_bytes()).hexdigest()}
    (HERE / "reference_audit_sampling.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k: info[k] for k in ("counts", "rare_error_candidates", "unseen_error_candidates", "unique_selected")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
