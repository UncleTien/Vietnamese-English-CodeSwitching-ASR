#!/usr/bin/env python3
"""Task F: leakage risk assessment (metadata/text/provenance only; NO audio-level evidence).
Gipbench manifests are read ONLY to detect contamination (counts + ids). Nothing derived from them is written as vocabulary,
sampler, hotword list or training signal. Reports never claim 'leakage-free'."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import collections, csv, json, re
from common import *

rows = load_snapshot(); N = len(rows)
by_id = {r["id"]: r for r in rows}
old = load_old_manifest()["manifest_all.csv"]
match = {int(r["old__row_idx"]): r for r in csv.DictReader(open(os.path.join(OUT, "old_new_matching.csv"), encoding="utf-8"))}

def span(i):
    v, a, b = i.rsplit("_", 2); return v, int(a) / 1000, int(b) / 1000

# ---------- internal: whole current dataset ----------
vid_spans = collections.defaultdict(list)
for r in rows:
    v, a, b = span(r["id"]); vid_spans[v].append((a, b, r["id"]))
overlap_pairs = adj_pairs = 0; ov_len = []; ov_clips = set()
for v, sp in vid_spans.items():
    sp.sort()
    for (a1, b1, i1), (a2, b2, i2) in zip(sp, sp[1:]):
        if a2 < b1 - 0.05:
            overlap_pairs += 1; ov_len.append(min(b1, b2) - a2); ov_clips.update((i1, i2))
        elif a2 - b1 <= 1.0: adj_pairs += 1
ov_len.sort()
tx = collections.defaultdict(list)
for r in rows: tx[cmp_norm(r["text"])].append(r["id"])
dup_groups = {k: v for k, v in tx.items() if len(v) > 1}
dup_cross_video = sum(1 for v in dup_groups.values() if len({by_id[i]["youtube_id"] for i in v}) > 1)
internal_all = {
    "rows": N, "duplicate_ids": N - len(by_id),
    "duplicate_normalized_transcript_groups": len(dup_groups), "rows_in_duplicate_groups": sum(len(v) for v in dup_groups.values()),
    "duplicate_groups_spanning_multiple_videos": dup_cross_video,
    "overlapping_time_spans_within_same_video(pairs,>50ms)": overlap_pairs,
    "overlap_seconds_distribution(consecutive-by-start pairs)": {"n": len(ov_len), "median": round(ov_len[len(ov_len)//2], 3), "p90": round(ov_len[int(.9*len(ov_len))], 3), "max": round(ov_len[-1], 3),
                                                              "pairs_overlap_gt_1s": sum(1 for x in ov_len if x > 1), "pairs_overlap_gt_3s": sum(1 for x in ov_len if x > 3)},
    "clips_involved_in_an_overlap": len(ov_clips), "clips_involved_pct": pct(len(ov_clips), N),
    "adjacent_spans_within_1s_same_video(pairs)": adj_pairs,
    "videos": len(vid_spans), "channels(non-empty names)": len({r["channel"] for r in rows if r["channel"]}),
    "speaker_metadata": "NONE; same video/channel may contain the same speaker(s), different channels may share a speaker; speaker overlap is UNKNOWN",
    "official_splits": "single `train` split only (no official validation/test)",
}

# ---------- internal: old Data-Preparation-v1 splits ----------
splits = collections.defaultdict(list)
for o in old: splits[o["split"]].append(o)
vids = {s: {o["youtube_id"] for o in v} for s, v in splits.items()}
chs = {s: {o["channel"] for o in v} for s, v in splits.items()}
def inter(d, a, b): return len(d[a] & d[b])
old_new_id = {}
for o in old:
    m = match[int(o["_row_idx"])]
    if m["new_id"]: old_new_id[int(o["_row_idx"])] = m["new_id"]
# cross-split time overlap/adjacency among matched rows
by_vid = collections.defaultdict(list)
for o in old:
    ni = old_new_id.get(int(o["_row_idx"]))
    if ni:
        v, a, b = span(ni); by_vid[v].append((a, b, o["split"], o["_row_idx"]))
cross_overlap = cross_adj = 0; cross_pairs = collections.Counter()
for v, sp in by_vid.items():
    sp.sort()
    for (a1, b1, s1, _), (a2, b2, s2, _) in zip(sp, sp[1:]):
        if s1 == s2: continue
        if a2 < b1 - 0.05: cross_overlap += 1
        elif a2 - b1 <= 1.0: cross_adj += 1; cross_pairs[tuple(sorted((s1, s2)))] += 1
tx_old = collections.defaultdict(set)
for o in old: tx_old[cmp_norm(o["text"])].add(o["split"])
dup_cross_split = sum(1 for s in tx_old.values() if len(s) > 1)
kw = {s: {w.lower() for o in v for w in (parse_list_str(o["target_words"]) or [])} for s, v in splits.items()}
share_videos = {}
for s in ("validation", "test"):
    n_s = len(splits[s]); n_in = sum(1 for o in splits[s] if o["youtube_id"] in vids["train"])
    share_videos[s] = {"rows": n_s, "rows_whose_video_also_in_train": n_in, "pct": pct(n_in, n_s)}
kw_unseen = {}
for s in ("validation", "test"):
    occ = [w.lower() for o in splits[s] for w in (parse_list_str(o["target_words"]) or [])]
    unseen = [w for w in occ if w not in kw["train"]]
    kw_unseen[s] = {"keyword_types": len(kw[s]), "types_not_in_train": len(kw[s] - kw["train"]), "occurrences": len(occ), "occurrences_not_in_train": len(unseen),
                    "pct_occurrences_unseen_in_train": pct(len(unseen), len(occ))}
old_internal = {
    "split_sizes": {s: len(v) for s, v in splits.items()},
    "videos_per_split": {s: len(v) for s, v in vids.items()},
    "video_overlap(train&val, train&test, val&test)": [inter(vids, "train", "validation"), inter(vids, "train", "test"), inter(vids, "validation", "test")],
    "channel_overlap(train&val, train&test, val&test)": [inter(chs, "train", "validation"), inter(chs, "train", "test"), inter(chs, "validation", "test")],
    "rows_sharing_video_with_train": share_videos,
    "transcript_groups_spanning_splits(normalized exact)": dup_cross_split,
    "cross_split_overlapping_time_spans(matched rows; pairs)": cross_overlap,
    "cross_split_adjacent_spans_<=1s(matched rows; pairs)": cross_adj, "cross_split_adjacent_by_pair": {"+".join(k): v for k, v in cross_pairs.items()},
    "matched_rows_used_for_time_checks": len(old_new_id),
    "keyword_unseen_in_old_train": kw_unseen,
    "old_split_is_video_disjoint": inter(vids, "train", "validation") == 0 and inter(vids, "train", "test") == 0 and inter(vids, "validation", "test") == 0,
    "old_split_is_channel_disjoint": inter(chs, "train", "validation") == 0 and inter(chs, "train", "test") == 0 and inter(chs, "validation", "test") == 0,
    "interpretation": "Video-level separation is reported by the flags above; channel overlap (same channel may mean same speakers/style/topic) and unknown speaker "
                      "identity remain. Keyword 'unseen' here is split-level, not pretraining-level.",
}

# ---------- Gipbench contamination screening ----------
GB = os.path.join(REPO, "gipbench-bench-v1.1.2", "manifests")
tag = re.compile(r"</?en>")
def load_bm(name):
    out = []
    for l in open(os.path.join(GB, name + ".jsonl"), encoding="utf-8"):
        r = json.loads(l); r["_txt"] = tag.sub("", r.get("text_tagged") or r.get("text_orig") or ""); out.append(r)
    return out
def shingles(t, n=3):
    w = cmp_norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 0))}
om_norm = {cmp_norm(r["text"]): r["id"] for r in rows}
inv = collections.defaultdict(list)
om_sh = []
for i, r in enumerate(rows):
    sh = shingles(r["text"]); om_sh.append(sh)
    for s in sh: inv[s].append(i)
om_vids = {r["youtube_id"] for r in rows}
gb_report = {}; overlap_rows = []
for name, track in (("code_switch_v1", "C0"), ("cs_ggroup_v1", "C1"), ("general_v1", "G0")):
    bm = load_bm(name); exact = near = 0; src_overlap_rows = 0; src_vids = set()
    for b in bm:
        n = cmp_norm(b["_txt"])
        hit = None
        if n in om_norm: exact += 1; hit = ("exact", om_norm[n]);
        else:
            sh = shingles(b["_txt"])
            if len(sh) >= 3:
                cnt = collections.Counter(j for s in sh for j in inv.get(s, ()))
                for j, c in cnt.most_common(3):
                    jac = c / len(sh | om_sh[j]) if om_sh[j] else 0
                    if jac >= 0.8: near += 1; hit = ("near_jaccard3>=0.8", rows[j]["id"]); break
        src = str(b.get("source", ""))
        if src.startswith("youtube:"):
            v = src.split(":", 1)[1]
            if v in om_vids: src_overlap_rows += 1; src_vids.add(v)
        if hit: overlap_rows.append([track, b["id"], hit[0], hit[1]])
    gb_report[track] = {"manifest": f"gipbench-bench-v1.1.2/manifests/{name}.jsonl", "rows": len(bm),
                        "benchmark_sources_are_youtube": any(str(b.get("source", "")).startswith("youtube:") for b in bm),
                        "transcript_exact_overlap_with_CodeSwitch_OM": exact, "transcript_near_duplicate_overlap(3-gram Jaccard>=0.8)": near,
                        "rows_whose_youtube_video_also_in_CodeSwitch_OM": src_overlap_rows, "overlapping_videos": sorted(src_vids)[:20], "n_overlapping_videos": len(src_vids)}
write_csv("gipbench_overlap_hits.csv", ["track", "benchmark_id", "type", "codeswitch_om_id"], overlap_rows)
audio_levels = {
    "exact_audio_duplicate": "NOT CHECKED: no CodeSwitch_OM audio materialised and the Gipbench package ships no audio. Later: hash decoded 16k mono PCM16 samples and compare "
                             "with manifest audio_sha256 (note C0 audio_derivation=soxr_hq_16k_mono_pcm16, so derivation must match).",
    "near_duplicate_audio": "NOT CHECKED: needs audio fingerprinting/embedding after materialisation.",
    "source_overlap": "CHECKED for YouTube-sourced C0 via video id; C1/G0 sources (G-Group/Common Voice/VIVOS) are not YouTube so video-id overlap is not applicable, "
                      "but shared underlying content cannot be excluded.",
    "transcript_overlap": "CHECKED (exact + 3-gram near-duplicate) against all text of C0/C1/G0.",
}
out = {"revision_note": "snapshot of nhatminh/code_switch_OM; see dataset_version_report.json", "internal_current_dataset": internal_all, "internal_old_splits_v1": old_internal,
       "gipbench_v1.1.2_screening": gb_report, "audio_level_checks": audio_levels,
       "statement": "No claim of 'leakage-free'. Only the listed metadata/text checks were run. Gipbench pretraining/training-contamination of Gipformer is a separate "
                    "unresolved question (see Gipbench audit: NOT VERIFIED).",
       "e0_external_track": "OUT OF SCOPE"}
write_json("leakage_check_results.json", out)
print(json.dumps(out, ensure_ascii=False, indent=1)[:4500])
