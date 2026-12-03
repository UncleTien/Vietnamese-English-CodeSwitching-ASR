#!/usr/bin/env python3 -I
"""Read-only: hash frozen CP3.3 artifacts -> cp3_3_closure_manifest.json (no timestamps; deterministic)."""
import hashlib, json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
TF = "research/training_feasibility"
def sha(p):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, p), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def tree(d):
    out = []
    for r, _, fs in os.walk(os.path.join(ROOT, d)):
        for f in sorted(fs):
            out.append(os.path.relpath(os.path.join(r, f), ROOT))
    return sorted(out)
groups = {
 "executed_notebooks": ("FROZEN_READ_ONLY", [f"notebooks/Gipformer_CP3_3_{n}_Kaggle.ipynb" for n in ("Training_Feasibility","Rerun1","Rerun2","Rerun2b","Rerun2b_v2")],
   "Rerun2b (v1) superseded, never executed; Rerun2 = run_3 INVALID_EXECUTION"),
 "kaggle_zips": ("FROZEN_READ_ONLY", [f"{TF}/{z}" for z in ("cp3_3_reports.zip","cp3_3_reports_rerun1.zip","cp3_3_reports_rerun2.zip","cp3_3_reports_rerun2b_v2.zip")],
   "cp3_3_reports.zip now holds RERUN1 content (original run_1 ZIP overwritten by user); see reconstructed run_1"),
 "reconstructed_run1": ("RECONSTRUCTED_NOT_ORIGINAL", [f"{TF}/reports/run_1/cp3_3_reports_run1_RECONSTRUCTED_from_extracted.zip"], "built from extracted run_1 evidence; not the original download"),
 "criteria": ("FROZEN_READ_ONLY", [f"{TF}/acceptance_criteria.json", f"{TF}/acceptance_criteria_v1_frozen.json", f"{TF}/acceptance_criteria_v2_PROPOSED.json", f"{TF}/acceptance_criteria_v2_APPROVED.json", f"{TF}/dead_parameters_expected.json"], "v1 immutable; v2_APPROVED scope-limited amendment"),
 "acceptance_and_ledgers": ("RECORD", [f"{TF}/{x}" for x in ("cp3_3_acceptance_report.md","cp3_3_acceptance_summary.json","cp3_3_provenance.json","execution_ledger.json","criteria_amendment_review.md","remediation_log.md","blockers.md","optimizer_findings.md","spectral_analysis_report.md","ddp_findings.md","resource_analysis.md","resource_comparison.csv","storage_strategy.md","dataset_rights_status.md","component_readiness_matrix.csv")], "execution_ledger.json is updated at closure (hash here = state at manifest build)"),
 "checker_outputs": ("FROZEN_READ_ONLY", [p for p in tree(f"{TF}/reports") if p.endswith(".json") and "/extracted/" not in p and "source_snapshot" not in p], "official v1 checker outputs, combined acceptance, evidence-reuse reports"),
 "extracted_evidence": ("FROZEN_READ_ONLY", [p for r in ("run_1","run_2","run_3","run_4") for p in tree(f"{TF}/reports/{r}/extracted")], "ledgers, resource measurements, optimizer/spectral artifacts live here"),
 "source_snapshots": ("FROZEN_READ_ONLY", [p for r in ("run_1","run_2","run_3","run_4") for p in tree(f"{TF}/reports/{r}/source_snapshot")], "source packaged with each run"),
 "dataset_readiness_evidence": ("RECORD", [f"{TF}/reports/dataset_readiness_verification.json", f"{TF}/scripts/dataset_readiness_verify.py"], "text/metadata-level only"),
}
man = {"manifest_version": 1, "algorithm": "sha256", "note": "No timestamps. Hashes record state at closure; none of the frozen items was modified.", "groups": {}}
missing = []
for g, (status, files, note) in groups.items():
    ent = {}
    for p in files:
        if os.path.isfile(os.path.join(ROOT, p)): ent[p] = sha(p)
        else: missing.append(p)
    man["groups"][g] = {"status": status, "note": note, "count": len(ent), "files": ent}
man["missing"] = missing
out = os.path.join(ROOT, TF, "cp3_3_closure_manifest.json")
json.dump(man, open(out, "w"), indent=1, sort_keys=True)
print({g: v["count"] for g, v in man["groups"].items()}, "missing:", missing)
