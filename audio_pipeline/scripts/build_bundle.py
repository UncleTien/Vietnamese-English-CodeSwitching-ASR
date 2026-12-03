#!/usr/bin/env python3
"""Build the Kaggle upload bundle (a folder the USER uploads as a private Kaggle Dataset; nothing is published automatically):
   prep_v2_code.zip (src/prep_v2), master/candidate manifests (JSONL.gz), tokenizer_artifacts (bpe.model/tokens.txt/config.json), config, SHA256SUMS.
   Excludes audio. Deterministic zip (sorted, fixed timestamps)."""
import os, sys, zipfile, shutil, hashlib, json
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE); REPO = os.path.dirname(AP)
RUN = os.path.join(AP, "outputs/prep_v2_run1/stages/manifest"); OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(AP, "dist/codeswitch-om-prep-v2-bundle")   # optional output dir (tests build to a temp dir)
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
zp = os.path.join(OUT, "prep_v2_code.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for dp, dn, fs in os.walk(os.path.join(AP, "src")):
        dn[:] = sorted(d for d in dn if d != "__pycache__")
        for f in sorted(fs):
            if f.endswith(".py"):
                p = os.path.join(dp, f); zi = zipfile.ZipInfo(os.path.relpath(p, os.path.join(AP, "src")), (2026, 11, 25, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, open(p, "rb").read())
for f in ["master_manifest.jsonl.gz", "train_candidate_manifest.jsonl.gz", "validation_candidate_manifest.jsonl.gz", "internal_test_candidate_manifest.jsonl.gz", "review_manifest.jsonl.gz", "excluded_manifest.jsonl.gz", "master_manifest.schema.json", "MANIFEST_SCHEMA.md"]:
    shutil.copy(os.path.join(RUN, f), OUT)
shutil.copytree(os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts"), os.path.join(OUT, "tokenizer_artifacts"))
shutil.copy(os.path.join(AP, "config/prep_v2.json"), OUT)
shutil.copy(os.path.join(AP, "outputs/experiment_candidates/exp1_p2_v1/policy.json"), os.path.join(OUT, "exp1_p2_v1_policy.json"))   # membership policy (G1.2)
# SOURCE_MANIFEST.json: per-module SHA-256 of EVERY packaged source file + the zip + inputs; deterministic (no timestamps). Used by the stale-bundle test and the notebook preflight.
src_files = {}
for dp, dn, fs in os.walk(os.path.join(AP, "src")):
    dn[:] = sorted(d for d in dn if d != "__pycache__")
    for f in sorted(fs):
        if f.endswith(".py"):
            p_ = os.path.join(dp, f); src_files[os.path.relpath(p_, os.path.join(AP, "src"))] = hashlib.sha256(open(p_, "rb").read()).hexdigest()
man = {"schema": "prep_v2.bundle_source_manifest/1", "pipeline_version_file": "prep_v2/__init__.py", "source_files": src_files,
       "code_zip_sha256": hashlib.sha256(open(zp, "rb").read()).hexdigest(),
       "master_manifest_sha256": hashlib.sha256(open(os.path.join(OUT, "master_manifest.jsonl.gz"), "rb").read()).hexdigest(),
       "exp1_p2_v1_policy_sha256": hashlib.sha256(open(os.path.join(OUT, "exp1_p2_v1_policy.json"), "rb").read()).hexdigest(),
       "contains_audio": False, "contains_credentials": False}
open(os.path.join(OUT, "SOURCE_MANIFEST.json"), "w").write(json.dumps(man, indent=1, sort_keys=True) + "\n")
sums = {}
for dp, _, fs in os.walk(OUT):
    for f in sorted(fs):
        p = os.path.join(dp, f); sums[os.path.relpath(p, OUT)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
open(os.path.join(OUT, "SHA256SUMS"), "w").write("".join(f"{h}  {k}\n" for k, h in sorted(sums.items())))
print(json.dumps({k: os.path.getsize(os.path.join(OUT, k)) for k in sorted(sums)}, indent=1)); print("total MB", round(sum(os.path.getsize(os.path.join(OUT, k)) for k in sums) / 1e6, 1))
