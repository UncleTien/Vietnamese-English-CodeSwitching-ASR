#!/usr/bin/env python3
"""Build the CLEAN v4 pilot bundle from an ALLOWLIST (nothing is uploaded by this script; it REFUSES to write into an existing path, so it can never delete or overwrite evidence). Contents: the minimal manifest (policy fields for ALL rows; selection fields only for eligible train/validation; internal_test = identity/locator/split/policy
fields only; NO transcripts, labels or English spans), the exp1-p2-v1 policy, prep_v2.json, the Preflight3 attestation, the pinned metadata EVIDENCE (row-group table + report), SOURCE_MANIFEST.json and SHA256SUMS. The original master
manifest and the frozen membership are untouched. usage: build_pilot_bundle_v4.py [OUT_DIR]   (default audio_pipeline/dist/g13v4-pilot-bundle). The result is checked against prep_v2.bundle_resolver.REQUIRED_FILES: exactly those 8 files, no report ZIP, no logs, no audio, no credentials."""
import csv, gzip, hashlib, io, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE); REPO = os.path.dirname(AP); sys.path.insert(0, os.path.join(AP, "src"))
from prep_v2 import membership as MB, strict_pilot as SP, bundle_resolver as BR
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(AP, "dist", "g13v4-pilot-bundle")
EV = os.path.join(REPO, "research", "training_feasibility", "reports", "g13_hfmeta", "full_51"); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(OUT): raise SystemExit("refusing to write into an existing path (never overwrite or delete): %s" % OUT)
os.makedirs(os.path.join(OUT, "hf_metadata_evidence"))
master = [json.loads(l) for l in gzip.open(os.path.join(AP, "outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz"), "rt", encoding="utf-8")]; pol = json.load(open(os.path.join(AP, "outputs/experiment_candidates/exp1_p2_v1/policy.json")))
master.sort(key=lambda r: int(r["source_row_locator"].split("#")[1])); rows = SP.minimal_manifest_rows(master, pol); SP.assert_no_forbidden_fields(rows)
counts = MB.check_counts(MB.apply_policy(rows, pol)); assert counts == MB.EXPECTED, counts                               # frozen exp1-p2-v1: 36,590 / 4,592 / 4,617 = 45,799 reproduced from the minimal manifest
buf = io.BytesIO()
with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:
    for r in rows: g.write((json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
open(os.path.join(OUT, "pilot_manifest_min.jsonl.gz"), "wb").write(buf.getvalue())
shutil.copy(os.path.join(AP, "outputs/experiment_candidates/exp1_p2_v1/policy.json"), os.path.join(OUT, "exp1_p2_v1_policy.json")); shutil.copy(os.path.join(AP, "config/prep_v2.json"), OUT); shutil.copy(os.path.join(AP, "config/preflight3_acceptance_attestation.json"), OUT)
rep = json.load(open(os.path.join(EV, "hf_metadata_report.json"))); assert rep["all_pass"] and rep["shards_read"] == rep["shards_total"] == 51 and rep["pinned_revision"] == rep["hub_sha"] and rep["row_groups"]["count"] == 499 and rep["mapping"]["mode"] == "FULL" and rep["mapping"]["verified"]
for f in ("row_group_table.csv", "hf_metadata_report.json"): shutil.copy(os.path.join(EV, f), os.path.join(OUT, "hf_metadata_evidence", f))
tab = list(csv.DictReader(open(os.path.join(EV, "row_group_table.csv")))); assert len(tab) == 499 and sum(int(t["rows"]) for t in tab) == len(master)
src_files = {}
for dp, dn, fs in os.walk(os.path.join(AP, "src")):
    dn[:] = sorted(d for d in dn if d != "__pycache__")
    for f in sorted(fs):
        if f.endswith(".py"): p = os.path.join(dp, f); src_files[os.path.relpath(p, os.path.join(AP, "src"))] = sha(p)
man = {"schema": "g13v2.pilot_bundle_source_manifest/1", "source_files": src_files, "pilot_manifest_min_sha256": sha(os.path.join(OUT, "pilot_manifest_min.jsonl.gz")), "policy_sha256": sha(os.path.join(OUT, "exp1_p2_v1_policy.json")),
       "attestation_sha256": sha(os.path.join(OUT, "preflight3_acceptance_attestation.json")), "prep_v2_json_sha256": sha(os.path.join(OUT, "prep_v2.json")), "evidence": {f: sha(os.path.join(OUT, "hf_metadata_evidence", f)) for f in ("row_group_table.csv", "hf_metadata_report.json")},
       "membership": counts, "rows": len(rows), "contains_audio": False, "contains_credentials": False, "contains_transcripts_or_labels_or_spans": False, "internal_test_rows_carry_only": list(SP.POLICY_FIELDS)}
open(os.path.join(OUT, "SOURCE_MANIFEST.json"), "w").write(json.dumps(man, indent=1, sort_keys=True) + "\n"); sums = {}
for dp, _, fs in os.walk(OUT):
    for f in sorted(fs): p = os.path.join(dp, f); sums[os.path.relpath(p, OUT)] = sha(p)
open(os.path.join(OUT, "SHA256SUMS"), "w").write("".join("%s  %s\n" % (h, k) for k, h in sorted(sums.items())))
files_now, problems = BR.inventory(OUT); assert not problems and files_now == set(BR.REQUIRED_FILES), ("bundle inventory != allowlist", sorted(files_now ^ set(BR.REQUIRED_FILES)), problems)
assert set(sums) == set(BR.REQUIRED_FILES) - {"SHA256SUMS"}, sorted(set(sums) ^ (set(BR.REQUIRED_FILES) - {"SHA256SUMS"}))
print(json.dumps({k: os.path.getsize(os.path.join(OUT, k)) for k in sorted(sums)}, indent=1)); print("total bytes", sum(os.path.getsize(os.path.join(OUT, k)) for k in sums), "| manifest sha", man["pilot_manifest_min_sha256"])
