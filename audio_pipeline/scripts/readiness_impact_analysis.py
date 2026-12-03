#!/usr/bin/env python3
"""CP1 §12: expected impact of two PROPOSED (not applied) experiment-1 policies on the master manifest. Read-only; no manifest is changed.
  P1: keep the 3,443 NEEDS_REVIEW records out of training candidates (the current candidate manifests already do this - verified here)
  P2: additionally route the MEDIUM-confidence number readings (variant spoken forms) to review
Usage: readiness_impact_analysis.py RUN_DIR -> reports/dataset_decision_impact.json"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(AP, "src"))
from prep_v2.util import read_jsonl_gz, write_json
M = os.path.join(sys.argv[1], "stages/manifest")
rows = read_jsonl_gz(os.path.join(M, "master_manifest.jsonl.gz")); N = len(rows)
A = {r["sample_id"] for r in rows if r["text_asr_eligibility"] == "NEEDS_REVIEW"}
B = {r["sample_id"] for r in rows if r["normalization_confidence_category"] == "MEDIUM"}
elig = {r["sample_id"] for r in rows if r["text_asr_eligibility"] == "ELIGIBLE"}
cand = set()
for k in ("train_candidate_manifest", "validation_candidate_manifest", "internal_test_candidate_manifest"):
    cand |= {r["sample_id"] for r in read_jsonl_gz(os.path.join(M, k + ".jsonl.gz"))}
gkw = collections.Counter(w.lower() for r in rows for w in r["target_words"]); rare = {k for k, v in gkw.items() if v <= 2}
def block(sel):
    by = {s: [r for r in rows if r["sample_id"] in sel and r["split"] == s] for s in ("train", "validation", "internal_test")}
    tk = {w.lower() for r in by["train"] for w in r["target_words"]}
    out = {"records": sum(len(v) for v in by.values()), "hours": round(sum(r["duration_sec"] for v in by.values() for r in v) / 3600, 3), "by_split": {}}
    allkw = collections.Counter(w.lower() for v in by.values() for r in v for w in r["target_words"])
    out["unique_keywords"] = len(allkw); out["rare_types_present(global freq<=2)"] = len(set(allkw) & rare); out["keyword_occurrences"] = sum(allkw.values())
    for s, v in by.items():
        kw = collections.Counter(w.lower() for r in v for w in r["target_words"])
        d = {"records": len(v), "hours": round(sum(r["duration_sec"] for r in v) / 3600, 3), "unique_keywords": len(kw), "rare_types_present": len(set(kw) & rare)}
        if s != "train":
            un = {k for k in kw if k not in tk}; d["unseen_vs_train_types"] = len(un); d["unseen_vs_train_occurrence_pct"] = round(100 * sum(kw[k] for k in un) / max(sum(kw.values()), 1), 3)
        out["by_split"][s] = d
    return out
res = {
  "sets": {"NEEDS_REVIEW": len(A), "MEDIUM_confidence_number_readings": len(B), "NEEDS_REVIEW_and_MEDIUM_intersection": len(A & B), "MEDIUM_inside_text_ELIGIBLE": len(B & elig),
           "note": "MEDIUM = all numbers converted but with spoken-variant risk. It can still be NEEDS_REVIEW for NON-number reasons (symbols / abnormal characters): %d records overlap, so P2 removes only %d additional records, not 492." % (len(A & B), len(B & elig))},
  "current_candidate_manifests_exclude_NEEDS_REVIEW": not (cand & A) and cand == elig,
  "P0_all_non_ineligible_(reference_only)": block({r["sample_id"] for r in rows if r["text_asr_eligibility"] != "INELIGIBLE"}),
  "P1_current_candidates(text-ELIGIBLE; NEEDS_REVIEW out)": block(elig),
  "P2_P1_plus_MEDIUM_to_review": block(elig - B),
  "delta_P2_vs_P1": {"records": -len(B & elig), "hours": round(-sum(r["duration_sec"] for r in rows if r["sample_id"] in (B & elig)) / 3600, 3)},
  "status": "PROPOSAL ONLY - no official manifest changed; audio not validated so these are text-level candidate counts, not training-ready counts"}
p1, p2 = res["P1_current_candidates(text-ELIGIBLE; NEEDS_REVIEW out)"], res["P2_P1_plus_MEDIUM_to_review"]
res["keyword_effect_P2_vs_P1"] = {"unique_keywords": [p1["unique_keywords"], p2["unique_keywords"]], "rare_types_present": [p1["rare_types_present(global freq<=2)"], p2["rare_types_present(global freq<=2)"]],
                                   "keyword_occurrences": [p1["keyword_occurrences"], p2["keyword_occurrences"]]}
write_json(os.path.join(AP, "reports", "dataset_decision_impact.json"), res); print(json.dumps(res, indent=1)[:4500])
