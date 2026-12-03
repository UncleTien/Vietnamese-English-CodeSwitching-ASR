#!/usr/bin/env python3
"""Cross-check numbers between CSV/JSON outputs. Exit code 1 if any assertion fails. Results -> outputs/consistency_check_results.json"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import csv, json
from common import *

def J(n): return json.load(open(os.path.join(OUT, n), encoding="utf-8"))
def C(n): return list(csv.DictReader(open(os.path.join(OUT, n), encoding="utf-8")))
checks = []
def chk(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})

snap = J("snapshot_manifest.json"); hub = J("hub_metadata.json"); q = J("dataset_quality_summary.json"); tk = J("tokenizer_coverage.json")
lk = J("leakage_check_results.json"); ms = J("old_new_matching_summary.json"); ov = J("old_manifest_verification.json"); au = J("audio_reuse_check.json")
N = snap["rows"]
chk("snapshot rows == Dataset Server num_rows", N == hub["datasets_server"]["num_rows"], f"{N} vs {hub['datasets_server']['num_rows']}")
chk("EDA rows == snapshot", q["snapshot_rows"] == N and q["D1_general"]["rows"] == N)
chk("tokenizer sample == snapshot", tk["sample_size"] == N)
chk("leakage rows == snapshot", lk["internal_current_dataset"]["rows"] == N)
chk("matching summary new_rows == snapshot", ms["new_rows"] == N)
kf = C("keyword_frequency.csv"); kt = C("keyword_tokenizer_coverage.csv")
chk("keyword_frequency rows == unique keywords (EDA)", len(kf) == q["D2_keywords"]["unique_keywords_lowercased"], len(kf))
chk("keyword_frequency sum(occ) == keyword occurrences (EDA)", sum(int(r["occurrences"]) for r in kf) == q["D2_keywords"]["keyword_occurrences"])
chk("tokenizer keyword csv rows == EDA unique keywords", len(kt) == len(kf))
chk("tokenizer keyword occ sum == EDA", sum(int(r["occurrences"]) for r in kt) == q["D2_keywords"]["keyword_occurrences"])
chk("tokenizer ALL occ == EDA", tk["keyword_coverage_train_norm"]["ALL"]["occurrences"] == q["D2_keywords"]["keyword_occurrences"])
chk("utterances with + without label == N", q["D2_keywords"]["utterances_with_keyword_label"] + q["D2_keywords"]["utterances_without_keyword_label"] == N)
chk("label_source counts sum == N", sum(v["n"] for v in q["D1_general"]["label_source"].values()) == N)
chk("old manifest 7800 / 6517 / 617 / 666", ov["split_counts_from_manifest_all"] == {"train": 6517, "validation": 617, "test": 666} and sum(ov["split_counts_from_manifest_all"].values()) == 7800)
mm = C("old_new_matching.csv")
chk("matching CSV rows == 7800", len(mm) == 7800)
chk("matching method counts sum == 7800", sum(ms["match_method_counts"].values()) == 7800)
chk("matched+ambiguous+unmatched == 7800", ms["matched_uniquely"] + ms["ambiguous"] + ms["unmatched_old_not_found"] == 7800)
chk("matching CSV matched rows == summary", sum(1 for r in mm if r["new_row_idx"] != "") == ms["matched_uniquely"])
chk("new rows unmatched == N - distinct matched", ms["new_rows_not_matched_to_any_old_row"] == N - len({r["new_row_idx"] for r in mm if r["new_row_idx"] != ""}))
chk("old split sizes consistent (leakage vs verification)", lk["internal_old_splits_v1"]["split_sizes"] == ov["split_counts_from_manifest_all"])
chk("audio reuse: 100 WAV and 100 report rows", au["wav_files"] == 100 and au["audio_report_rows"] == 100)
sa = au["sampled_audio_comparison"]
chk("sampled audio comparison executed", sa["requested"] == len(sa["results"]) and sa["requested"] > 0, sa["results"][:3])
chk("snapshot hash matches file", sha256_file(SNAPSHOT) == snap["snapshot_sha256"])
chk("Hub sha unchanged from first access", hub["hub_sha_at_access"] == CFG["expected_hub_sha_at_first_access"], hub["hub_sha_at_access"])
chk("tokenizer revision == notebook revision", hub["gipformer_model_repo"]["matches_notebook_revision"])
write_json("consistency_check_results.json", {"all_pass": all(c["pass"] for c in checks), "n_checks": len(checks), "checks": checks})
for c in checks: print("PASS" if c["pass"] else "FAIL", c["check"], c["detail"] if not c["pass"] else "")
_sys.exit(0 if all(c["pass"] for c in checks) else 1)
