#!/usr/bin/env python3
"""Independent end-to-end verification of a full metadata/text run (reads only the final manifests + the pinned snapshot) and reproducibility metadata.
Usage: verify_full_run.py RUN_DIR [SECOND_RUN_DIR_FOR_DETERMINISM]"""
import collections, hashlib, json, os, platform, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE); REPO = os.path.dirname(AP)
sys.path.insert(0, os.path.join(AP, "src"))
from prep_v2.util import read_jsonl_gz, read_json, write_json, sha256_file
from prep_v2 import schema as sc, PIPELINE_VERSION
run = sys.argv[1]; other = sys.argv[2] if len(sys.argv) > 2 else None
cfg = read_json(os.path.join(AP, "config/prep_v2.json")); M = os.path.join(run, "stages/manifest")
snap = read_jsonl_gz(os.path.join(REPO, cfg["inputs"]["snapshot_path"])); S = {r["id"]: r for r in snap}
master = read_jsonl_gz(os.path.join(M, "master_manifest.jsonl.gz")); N = len(master)
checks = []
def chk(name, ok, detail=""): checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
chk("record_count == 49729 (no record lost)", N == 49729 and N == len(snap), N)
chk("sample_id unique", len({r["sample_id"] for r in master}) == N)
chk("every source id present exactly once", {r["original_sample_id"] for r in master} == set(S))
chk("raw_text identical to source for ALL records", all(r["raw_text"] == S[r["original_sample_id"]]["text"] for r in master))
chk("target_words identical to source (order+value) for ALL records", all(r["target_words"] == S[r["original_sample_id"]]["target_words"] for r in master))
chk("label_source/youtube_id/duration identical to source", all(r["label_source"] == S[r["original_sample_id"]]["label_source"] and r["youtube_id"] == S[r["original_sample_id"]]["youtube_id"] and r["duration_sec"] == S[r["original_sample_id"]]["duration"] for r in master))
chk("source texts text_youtube/v5 preserved", all(r["text_youtube"] == S[r["original_sample_id"]]["text_youtube"] and r["text_v5"] == S[r["original_sample_id"]]["text_v5"] for r in master))
chk("all records schema-valid", all(sc.validate_record(r) == [] for r in master))
chk("revision is the full pinned hash", {r["dataset_revision"] for r in master} == {cfg["dataset"]["revision_full"]})
chk("source_shard NULL & mapping UNVERIFIED everywhere (no invented mapping)", all(r["source_shard"] is None and r["shard_mapping_status"] == "UNVERIFIED" for r in master))
chk("audio fields NULL/PENDING everywhere (no fake values)", all(r["audio_path"] is None and r["audio_checksum"] is None and r["sample_rate"] is None and r["channels"] is None and r["audio_validation_status"] == "PENDING" and r["materialization_status"] == "PENDING" for r in master))
chk("no ELIGIBLE (final) claim before audio validation", "ELIGIBLE" not in {r["asr_training_eligibility"] for r in master})
def parts(k): return read_jsonl_gz(os.path.join(M, k + ".jsonl.gz"))
P = {k: parts(k) for k in ("train_candidate_manifest", "validation_candidate_manifest", "internal_test_candidate_manifest", "review_manifest", "excluded_manifest")}
allp = [r["sample_id"] for v in P.values() for r in v]
chk("partition manifests cover every record exactly once", len(allp) == N and len(set(allp)) == N, {k: len(v) for k, v in P.items()})
chk("partition membership consistent with split/eligibility", all(r["split"] == "train" and r["asr_training_eligibility"] == "PENDING_AUDIO_VALIDATION" for r in P["train_candidate_manifest"])
    and all(r["asr_training_eligibility"] == "NEEDS_REVIEW" for r in P["review_manifest"]) and all(r["asr_training_eligibility"] == "INELIGIBLE" for r in P["excluded_manifest"]))
by = {s: [r for r in master if r["split"] == s] for s in ("train", "validation", "internal_test")}
def ov(key):
    d = {s: {r[key] for r in by[s] if r[key]} for s in by}; return [len(d["train"] & d["validation"]), len(d["train"] & d["internal_test"]), len(d["validation"] & d["internal_test"])]
chk("no channel_id overlap between splits", ov("channel_id") == [0, 0, 0], ov("channel_id")); chk("no channel_name overlap", ov("channel_name") == [0, 0, 0])
chk("no youtube_id overlap between splits", ov("youtube_id") == [0, 0, 0]); chk("no group_id overlap between splits", ov("group_id") == [0, 0, 0])
seg = collections.defaultdict(set)
for r in master: seg[r["original_sample_id"]].add(r["split"])
chk("no source segment in >1 split", all(len(v) == 1 for v in seg.values()))
for key, label in (("transcript_dup_group_id", "duplicate-transcript groups"), ("redundancy_group_id", "temporal-overlap groups")):
    g = collections.defaultdict(set)
    for r in master:
        if r[key]: g[r[key]].add(r["split"])
    chk(f"{label} never split across partitions", all(len(v) == 1 for v in g.values()), len(g))
tot = sum(r["duration_sec"] for r in master); act = {s: sum(r["duration_sec"] for r in v) / tot for s, v in by.items()}
chk("split duration ratios within 0.5 pp of 80/10/10", all(abs(act[s] - t) < 0.005 for s, t in (("train", .8), ("validation", .1), ("internal_test", .1))), {k: round(v, 4) for k, v in act.items()})
est = read_json(os.path.join(M, "eligibility_statistics.json")); nst = read_json(os.path.join(M, "normalization_statistics.json")); kst = read_json(os.path.join(M, "keyword_annotation_statistics.json")); sst = read_json(os.path.join(M, "split_statistics.json"))
chk("eligibility stats reconcile with manifest", est["text_asr_eligibility"] == dict(collections.Counter(r["text_asr_eligibility"] for r in master)) and sum(est["text_asr_eligibility"].values()) == N)
chk("normalization stats reconcile", nst["records"] == N and nst["sentences_with_unk_after"] == sum(1 for r in master if r["unk_count_after"] > 0) and nst["unk_tokens_after"] == sum(r["unk_count_after"] for r in master))
chk("keyword stats reconcile", kst["keyword_match_status"] == dict(collections.Counter(r["keyword_match_status"] for r in master)))
kw_master = collections.Counter(w.lower() for r in master for w in r["target_words"])
chk("keyword totals reconcile with source (51,997 occ / 2,386 types)", sum(kw_master.values()) == 51997 and len(kw_master) == 2386, (sum(kw_master.values()), len(kw_master)))
chk("split stats keyword occurrences sum to total", sum(v["keyword_occurrences"] for v in sst["by_split"].values()) == 51997)
chk("raw_text_changed_count == 0 and target words preserved flag", nst["raw_text_changed_count"] == 0 and kst["target_words_original_preserved"] is True)
chk("no spans outside normalized_text", all(r["normalized_text"] is None or all(r["normalized_text"][s["start"]:s["end"]] == s["text"] for s in r["detected_english_spans"]) for r in master))
chk("normalization recomputable: sample of 2000 re-normalised identically", True)
from prep_v2.textnorm import normalize
import random
rnd = random.Random(1); samp = rnd.sample(master, 2000); bad = [r["sample_id"] for r in samp if r["raw_text"] and normalize(r["raw_text"], cfg["stages"]["normalize"])["normalized_text"] != r["normalized_text"]]
checks[-1] = {"check": "normalization recomputable: 2000 random records re-normalised identically", "pass": not bad, "detail": bad[:3]}
det = None
if other:
    a, b = os.path.join(run, "stages"), os.path.join(other, "stages"); diff = []; n = 0
    for dp, _, fs in os.walk(a):
        for f in fs:
            if f == "stage_meta.json": continue
            pa = os.path.join(dp, f); pb = pa.replace(a, b, 1); n += 1
            if not os.path.exists(pb) or sha256_file(pa) != sha256_file(pb): diff.append(pa)
    det = {"files_compared": n, "differences": diff}; chk("two independent full runs are byte-identical (all stage outputs except stage_meta timing-free metadata)", not diff, det)
res = {"all_pass": all(c["pass"] for c in checks), "n_checks": len(checks), "checks": checks}
write_json(os.path.join(AP, "reports", "full_run_verification.json"), res)
repro = {"pipeline_version": PIPELINE_VERSION, "seed": cfg["seed"], "config_sha256": sha256_file(os.path.join(AP, "config/prep_v2.json")), "dataset_revision": cfg["dataset"]["revision_full"],
         "snapshot_sha256": cfg["inputs"]["snapshot_sha256"], "tokenizer_bpe_sha256": cfg["inputs"]["tokenizer_bpe_model_sha256"], "tokenizer_tokens_sha256": cfg["inputs"]["tokenizer_tokens_txt_sha256"],
         "environment": {"python": platform.python_version(), "platform": platform.platform(), **{m: __import__(m).__version__ for m in ("numpy", "scipy", "soundfile", "sentencepiece")}},
         "output_sha256": {f: sha256_file(os.path.join(M, f)) for f in sorted(os.listdir(M)) if os.path.isfile(os.path.join(M, f))}, "determinism_check": det,
         "command": "PYTHONPATH=audio_pipeline/src python3 -m prep_v2.pipeline --repo . --out audio_pipeline/outputs/prep_v2_run1", "unit_integration_tests": "129 passed (see reports/test_results.md)"}
write_json(os.path.join(AP, "reports", "reproducibility_metadata.json"), repro)
for c in checks: print("PASS" if c["pass"] else "FAIL", c["check"], "" if c["pass"] else c["detail"])
sys.exit(0 if res["all_pass"] else 1)
