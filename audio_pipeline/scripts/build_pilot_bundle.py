#!/usr/bin/env python3
"""Build the MINIMAL metadata bundle for the G1.3 pilot (a folder the USER may upload as a private Kaggle Dataset; nothing is uploaded by this script): master manifest (metadata/transcripts of all splits, needed
for the exact membership count check), exp1-p2-v1 policy, prep_v2.json, tokenizer artifacts, the Preflight3 acceptance attestation, SOURCE_MANIFEST.json (hashes) and SHA256SUMS. No audio, no code zip (the notebook embeds
and verifies its own sources), no candidate/review/excluded manifests. Deterministic. usage: build_pilot_bundle.py [OUT_DIR]"""
import hashlib, json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE); REPO = os.path.dirname(AP)
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(AP, "dist", "g13-pilot-bundle")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
shutil.copy(os.path.join(AP, "outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz"), OUT)
shutil.copy(os.path.join(AP, "outputs/experiment_candidates/exp1_p2_v1/policy.json"), os.path.join(OUT, "exp1_p2_v1_policy.json"))
shutil.copy(os.path.join(AP, "config/prep_v2.json"), OUT); shutil.copy(os.path.join(AP, "config/preflight3_acceptance_attestation.json"), OUT)
shutil.copytree(os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts"), os.path.join(OUT, "tokenizer_artifacts"))
src_files = {}
for dp, dn, fs in os.walk(os.path.join(AP, "src")):
    dn[:] = sorted(d for d in dn if d != "__pycache__")
    for f in sorted(fs):
        if f.endswith(".py"): p = os.path.join(dp, f); src_files[os.path.relpath(p, os.path.join(AP, "src"))] = sha(p)
man = {"schema": "g13.pilot_bundle_source_manifest/1", "source_files": src_files, "master_manifest_sha256": sha(os.path.join(OUT, "master_manifest.jsonl.gz")), "policy_sha256": sha(os.path.join(OUT, "exp1_p2_v1_policy.json")),
       "attestation_sha256": sha(os.path.join(OUT, "preflight3_acceptance_attestation.json")), "prep_v2_json_sha256": sha(os.path.join(OUT, "prep_v2.json")), "contains_audio": False, "contains_credentials": False,
       "note": "source_files records the prep_v2 sources this bundle was built with; the notebook compares them with its embedded sources"}
open(os.path.join(OUT, "SOURCE_MANIFEST.json"), "w").write(json.dumps(man, indent=1, sort_keys=True) + "\n")
sums = {}
for dp, _, fs in os.walk(OUT):
    for f in sorted(fs):
        p = os.path.join(dp, f); sums[os.path.relpath(p, OUT)] = sha(p)
open(os.path.join(OUT, "SHA256SUMS"), "w").write("".join("%s  %s\n" % (h, k) for k, h in sorted(sums.items())))
print(json.dumps({k: os.path.getsize(os.path.join(OUT, k)) for k in sorted(sums)}, indent=1)); print("total MB", round(sum(os.path.getsize(os.path.join(OUT, k)) for k in sums) / 1e6, 1))
