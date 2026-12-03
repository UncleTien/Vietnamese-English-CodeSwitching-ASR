#!/usr/bin/env python3
"""Read-only re-verification of the existing dataset-preparation artifacts from the ACTUAL files (stdlib + optional sentencepiece).
No audio, no network, no manifest is modified. Usage: dataset_readiness_verify.py REPO OUT.json"""
import collections
import csv
import gzip
import hashlib
import json
import os
import sys

repo, out = sys.argv[1:3]
P = lambda *a: os.path.join(repo, *a)
R = collections.OrderedDict()


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln in f:
            yield json.loads(ln)


def sha(path):
    h = hashlib.sha256()
    h.update(open(path, "rb").read())
    return h.hexdigest()


def chk(name, ok, detail):
    R.setdefault("checks", []).append(collections.OrderedDict(check=name, result="PASS" if ok else "FAIL", detail=detail))


PIN = "21beffb18c4974550a4bec66adb59c516cad1947"
mm = P("audio_pipeline", "outputs", "prep_v2_run1", "stages", "manifest", "master_manifest.jsonl.gz")
master = {}
dur = collections.defaultdict(float)
for r in rows(mm):
    master[r["sample_id"]] = r
R["master_manifest_sha256"] = sha(mm)
n = len(master)
chk("master records == 49729 and sample_id unique", n == 49729, n)
chk("every record pinned to revision 21beffb1…", all(r["dataset_revision"] == PIN for r in master.values()), PIN)
tot_h = sum(r["duration_sec"] for r in master.values()) / 3600
vids = {r["youtube_id"] for r in master.values()}
chs = {r["channel_id"] for r in master.values() if r["channel_id"]}
pv = collections.defaultdict(collections.Counter)
for r in master.values():
    pv[r["youtube_id"]][r["channel_id"]] += 1
modal = {c.most_common(1)[0][0] for c in pv.values()}
chk("total duration 118.575 h and 7873 videos", abs(tot_h - 118.575) < 0.001 and len(vids) == 7873, dict(hours=round(tot_h, 3), videos=len(vids)))
names_raw = {r["channel_name"] for r in master.values()}
R["channel_count_findings"] = dict(documented_in_reports=3072, channel_id_distinct_row_level=len(chs), channel_id_distinct_with_modal_id_per_video=len(modal), raw_channel_names=len(names_raw),
    videos_with_two_channel_ids=sum(1 for c in pv.values() if len(c) > 1),
    status="DISCREPANCY (documentation): the reports' 3,072 is not reproduced by any of these counts; splits are computed on channel-connected groups, so split disjointness is unaffected (checked below). Needs a one-line clarification, not a re-split.")
bysplit = collections.defaultdict(lambda: collections.Counter())
sp = collections.defaultdict(lambda: {"n": 0, "sec": 0.0, "videos": set(), "channels": set(), "groups": set()})
for r in master.values():
    s = sp[r["split"]]
    s["n"] += 1
    s["sec"] += r["duration_sec"]
    s["videos"].add(r["youtube_id"])
    s["channels"].add(r["channel_id"])
    s["groups"].add(r["group_id"])
R["master_split"] = {k: dict(records=v["n"], hours=round(v["sec"] / 3600, 3), videos=len(v["videos"]), channels=len(v["channels"]), groups=len(v["groups"])) for k, v in sp.items()}
names = list(sp)


def inter(key):
    return {"%s&%s" % (a, b): len(sp[a][key] & sp[b][key]) for i, a in enumerate(names) for b in names[i + 1:]}


chk("splits disjoint by video / channel / connected group (master)", all(v == 0 for k in ("videos", "channels", "groups") for v in inter(k).values()), {k: inter(k) for k in ("videos", "channels", "groups")})
# exact duplicate transcripts across splits (normalised duplicate groups)
dupg = collections.defaultdict(set)
for r in master.values():
    if r.get("transcript_dup_group_id"):
        dupg[r["transcript_dup_group_id"]].add(r["split"])
cross = sum(1 for v in dupg.values() if len(v) > 1)
chk("transcript-duplicate groups spanning splits == 0", cross == 0, dict(dup_groups=len(dupg), cross_split=cross))
ls = collections.Counter(r["label_source"] for r in master.values())
R["label_source_master"] = dict(ls)
chk("no audio materialised / validated (audio fields empty)", all(r["materialization_status"] == "PENDING" and r["audio_path"] is None and r["audio_checksum"] is None for r in master.values()), "materialization_status PENDING for all")
chk("source shard mapping UNVERIFIED for all (no audio read)", all(r["shard_mapping_status"] == "UNVERIFIED" and r["source_shard"] is None for r in master.values()), "source_shard NULL")
# exp1-p2-v1
base = P("audio_pipeline", "outputs", "experiment_candidates", "exp1_p2_v1")
pol = json.load(open(os.path.join(base, "policy.json")))
st = json.load(open(os.path.join(base, "statistics.json")))
cand = {}
for sname in ("train", "validation", "internal_test"):
    for r in rows(os.path.join(base, sname + "_candidate.jsonl.gz")):
        cand[r["sample_id"]] = (sname, r)
exp = {sid for sid, r in master.items() if r["text_asr_eligibility"] == "ELIGIBLE" and r["normalization_confidence_category"] != "MEDIUM"}
chk("exp1-p2-v1 membership == policy recomputed from master", set(cand) == exp, dict(candidates=len(cand), recomputed=len(exp)))
chk("candidate split == master split for every record", all(master[s]["split"] == sp_ for s, (sp_, _) in cand.items()), "no record moved")
cs = collections.defaultdict(lambda: [0, 0.0])
for s, (sp_, r) in cand.items():
    cs[sp_][0] += 1
    cs[sp_][1] += r["duration_sec"]
R["exp1_p2_v1"] = {k: dict(records=v[0], hours=round(v[1] / 3600, 3)) for k, v in cs.items()}
chk("exp1-p2-v1 counts 36590/4592/4617 and 109.062 h", (cs["train"][0], cs["validation"][0], cs["internal_test"][0]) == (36590, 4592, 4617) and abs(sum(v[1] for v in cs.values()) / 3600 - 109.062) < 0.001, R["exp1_p2_v1"])
exc = list(csv.DictReader(open(os.path.join(base, "excluded_by_policy.csv"))))
exr = collections.Counter(r["reason"] for r in exc)
chk("excluded == master − candidates (3930) with reasons 3443/485/2", {r["sample_id"] for r in exc} == set(master) - set(cand) and dict(exr) == {"TEXT_ASR_NEEDS_REVIEW": 3443, "NUMBER_READING_CONFIDENCE_MEDIUM": 485, "TEXT_ASR_INELIGIBLE": 2}, dict(exr))
chk("candidate stats file consistent with master sha", st["master_manifest_sha256"] == R["master_manifest_sha256"], st["master_manifest_sha256"][:12])
chk("candidates: UNK == 0 in stored counts, audio still PENDING_AUDIO_VALIDATION", all(r["unk_count_after"] == 0 and r["asr_training_eligibility"] == "PENDING_AUDIO_VALIDATION" for _, r in cand.values()), "text-level only")
lc = collections.Counter(r["label_source"] for _, r in cand.values())
R["label_source_candidates"] = dict(lc)
tw = collections.Counter(len(r["target_words"] or []) for _, r in cand.values())
R["target_words_per_utterance_candidates"] = dict(sorted(tw.items()))
R["heuristic_unlabelled_english_share_candidates"] = round(sum(1 for _, r in cand.values() if (r.get("heuristic_english_tokens_not_in_targets") or 0) > 0) / len(cand), 4)
ov = collections.Counter(r["overlap_class"] for _, r in cand.values())
R["overlap_class_candidates"] = dict(ov)
# candidate-level leakage: video/channel/group disjoint across candidate splits
cv = collections.defaultdict(lambda: collections.defaultdict(set))
for s, (sp_, r) in cand.items():
    for k in ("youtube_id", "channel_id", "group_id"):
        cv[sp_][k].add(r[k])
ok_dis = all(len(cv[a][k] & cv[b][k]) == 0 for k in ("youtube_id", "channel_id", "group_id") for i, a in enumerate(cv) for b in list(cv)[i + 1:])
chk("candidate splits disjoint by video/channel/group", ok_dis, "exp1-p2-v1")
# tokenizer
try:
    import sentencepiece as spm
    tk = P("research", "dataset_v2", "outputs", "tokenizer_artifacts", "bpe.model")
    sp_m = spm.SentencePieceProcessor(model_file=tk)
    unk = sp_m.unk_id()
    bad = 0
    for _, (_, r) in cand.items():
        if unk in sp_m.encode(r["normalized_text"]):
            bad += 1
    R["tokenizer"] = dict(vocab=sp_m.get_piece_size(), unk_id=unk, bpe_model_sha256=sha(tk), candidates_with_unk_on_reencode=bad)
    chk("re-encoding every candidate normalized_text with the Gipformer tokenizer: 0 utterances with <unk>", bad == 0, R["tokenizer"])
except Exception as e:  # noqa
    R["tokenizer"] = dict(error=repr(e))
    chk("tokenizer re-encode", False, repr(e))
hub = json.load(open(P("research", "dataset_v2", "outputs", "hub_metadata.json")))
R["hub_metadata_keys"] = list(hub)[:12]
lk = json.load(open(P("research", "dataset_v2", "outputs", "leakage_check_results.json")))
R["gipbench_text_leakage_previous"] = {k: (v if not isinstance(v, (dict, list)) else "…") for k, v in list(lk.items())[:12]}
hits = open(P("research", "dataset_v2", "outputs", "gipbench_overlap_hits.csv")).read().strip().splitlines()
chk("Gipbench overlap hits file empty (video-id/transcript/near-duplicate: previously verified; audio-level NOT checked)", len(hits) <= 1, len(hits))
R["all_pass"] = all(c["result"] == "PASS" for c in R["checks"])
json.dump(R, open(out, "w"), indent=2, default=str)
for c in R["checks"]:
    print(c["result"], c["check"][:110])
print("all_pass", R["all_pass"])
