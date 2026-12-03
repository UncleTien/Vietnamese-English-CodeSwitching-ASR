#!/usr/bin/env python3
"""Build the CLEAN v5 pilot bundle (nothing is uploaded; it REFUSES to write into an existing path). The ONLY change vs the v4 bundle is the manifest: `pilot_manifest_min.jsonl.gz` is decompressed BYTE-EXACTLY (gzip -d; no regeneration from master,
no JSON re-serialisation, no whitespace/ordering/record change) into `pilot_manifest_min.jsonl`, after Kaggle was seen to decompress `.gz` uploads. The six other content files are copied byte-for-byte from the (frozen) v4 bundle; SOURCE_MANIFEST.json and
SHA256SUMS are regenerated. Size and SHA-256 of the decompressed manifest are checked against independently recorded constants BEFORE anything is written. usage: build_pilot_bundle_v5.py [OUT_DIR] [--source-bundle DIR]"""
import gzip, hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE); sys.path.insert(0, os.path.join(AP, "src"))
from prep_v2 import membership as MB, strict_pilot as SP, manifest_jsonl as MJ, bundle_resolver_v5 as BR
GZ_SHA256 = "5af91f4955b6fed5745b6e8d54309e6f357e339ccfb19866fd0db69546cf990e"; RAW_BYTES = 23796547; RAW_SHA256 = "683db46d2a980a7714e7fa4e8d478c913bf47e3a7045204030cf06b4c234a644"; ROWS = 49729
args = [a for a in sys.argv[1:]]; src_dir = os.path.join(AP, "dist", "g13v4-pilot-bundle")
if "--source-bundle" in args: i = args.index("--source-bundle"); src_dir = os.path.abspath(args[i + 1]); del args[i:i + 2]
OUT = os.path.abspath(args[0]) if args else os.path.join(AP, "dist", "g13v5-pilot-bundle"); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
if os.path.exists(OUT): raise SystemExit("refusing to write into an existing path (never overwrite or delete): %s" % OUT)
gz = open(os.path.join(src_dir, "pilot_manifest_min.jsonl.gz"), "rb").read(); assert hashlib.sha256(gz).hexdigest() == GZ_SHA256, "source gz is not the frozen v4 manifest"
raw = gzip.decompress(gz); assert len(raw) == RAW_BYTES and hashlib.sha256(raw).hexdigest() == RAW_SHA256, ("decompressed manifest differs from the recorded size/sha256", len(raw), hashlib.sha256(raw).hexdigest())
rows = MJ.parse_min_manifest(raw, ROWS); SP.assert_no_forbidden_fields(rows); pol = json.load(open(os.path.join(src_dir, "exp1_p2_v1_policy.json"))); counts = MB.check_counts(MB.apply_policy(rows, pol)); assert counts == MB.EXPECTED, counts
os.makedirs(os.path.join(OUT, "hf_metadata_evidence")); open(os.path.join(OUT, "pilot_manifest_min.jsonl"), "wb").write(raw)
for f in ("exp1_p2_v1_policy.json", "prep_v2.json", "preflight3_acceptance_attestation.json", "hf_metadata_evidence/row_group_table.csv", "hf_metadata_evidence/hf_metadata_report.json"):
    shutil.copyfile(os.path.join(src_dir, f), os.path.join(OUT, f)); assert sha(os.path.join(OUT, f)) == sha(os.path.join(src_dir, f))
src_files = {}
for dp, dn, fs in os.walk(os.path.join(AP, "src")):
    dn[:] = sorted(d for d in dn if d != "__pycache__")
    for f in sorted(fs):
        if f.endswith(".py"): p = os.path.join(dp, f); src_files[os.path.relpath(p, os.path.join(AP, "src"))] = sha(p)
man = {"schema": "g13v5.pilot_bundle_source_manifest/1", "source_files": src_files, "pilot_manifest_min_jsonl_sha256": sha(os.path.join(OUT, "pilot_manifest_min.jsonl")), "pilot_manifest_min_jsonl_bytes": len(raw),
       "pilot_manifest_derived_from": {"file": "pilot_manifest_min.jsonl.gz (frozen v4 bundle)", "gz_sha256": GZ_SHA256, "gz_bytes": len(gz), "method": "gzip decompression, byte-exact"},
       "policy_sha256": sha(os.path.join(OUT, "exp1_p2_v1_policy.json")), "attestation_sha256": sha(os.path.join(OUT, "preflight3_acceptance_attestation.json")), "prep_v2_json_sha256": sha(os.path.join(OUT, "prep_v2.json")),
       "evidence": {f: sha(os.path.join(OUT, "hf_metadata_evidence", f)) for f in ("row_group_table.csv", "hf_metadata_report.json")}, "membership": counts, "rows": len(rows), "contains_audio": False, "contains_credentials": False,
       "contains_transcripts_or_labels_or_spans": False, "internal_test_rows_carry_only": list(SP.POLICY_FIELDS)}
open(os.path.join(OUT, "SOURCE_MANIFEST.json"), "w").write(json.dumps(man, indent=1, sort_keys=True) + "\n"); sums = {}
for dp, _, fs in os.walk(OUT):
    for f in sorted(fs): p = os.path.join(dp, f); sums[os.path.relpath(p, OUT)] = sha(p)
open(os.path.join(OUT, "SHA256SUMS"), "w").write("".join("%s  %s\n" % (h, k) for k, h in sorted(sums.items())))
files_now, problems = BR.inventory(OUT); assert not problems and files_now == set(BR.REQUIRED_FILES), ("bundle inventory != allowlist", sorted(files_now ^ set(BR.REQUIRED_FILES)), problems)
assert set(sums) == set(BR.REQUIRED_FILES) - {"SHA256SUMS"}, sorted(set(sums) ^ (set(BR.REQUIRED_FILES) - {"SHA256SUMS"}))
print(json.dumps({k: os.path.getsize(os.path.join(OUT, k)) for k in sorted(sums)}, indent=1)); print("total bytes", sum(os.path.getsize(os.path.join(OUT, k)) for k in sums), "| manifest sha", man["pilot_manifest_min_jsonl_sha256"])
