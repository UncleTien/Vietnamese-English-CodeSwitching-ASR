#!/usr/bin/env python3
"""Task C: verify old manifest (data_preparation_v1.zip) and match it to the current dataset snapshot.
Matching never relies on `_row_idx` as an identifier. Evidence: (youtube_id, duration) then (youtube_id, text).
Metadata match is NOT evidence that audio content is identical."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import collections, json, statistics
from common import *

new = load_snapshot()
old = load_old_manifest()
man = old["manifest_all.csv"]

# ---- 1. verify old artifact numbers ----
split_counts = collections.Counter(r["split"] for r in man)
file_counts = {k: len(v) for k, v in old.items()}
split_files_consistent = all(
    sorted(r["_row_idx"] for r in old[f"{s}.csv"]) == sorted(r["_row_idx"] for r in man if r["split"] == s)
    for s in ["train", "validation", "test"])
vids_by_split = collections.defaultdict(set)
for r in man:
    vids_by_split[r["split"]].add(r["youtube_id"])
old_ver = {
    "artifact": CFG["old_manifest_zip"], "sha256": CFG["old_manifest_zip_sha256"],
    "file_row_counts": file_counts, "split_counts_from_manifest_all": dict(split_counts),
    "split_files_consistent_with_manifest_all": split_files_consistent,
    "columns": list(man[0].keys()),
    "unique__row_idx": len({r["_row_idx"] for r in man}),
    "row_idx_min": min(int(r["_row_idx"]) for r in man), "row_idx_max": max(int(r["_row_idx"]) for r in man),
    "unique_youtube_id": len({r["youtube_id"] for r in man}),
    "unique_channel": len({r["channel"] for r in man}),
    "total_duration_h_metadata": round(sum(float(r["duration_sec"]) for r in man) / 3600, 3),
    "label_source": dict(collections.Counter(r["label_source"] for r in man)),
    "all_keywords_match": dict(collections.Counter(r["all_keywords_match"] for r in man)),
    "youtube_id_overlap_train_val": len(vids_by_split["train"] & vids_by_split["validation"]),
    "youtube_id_overlap_train_test": len(vids_by_split["train"] & vids_by_split["test"]),
    "youtube_id_overlap_val_test": len(vids_by_split["validation"] & vids_by_split["test"]),
    "status": "VERIFIED (computed from ZIP bytes at run time)",
}
write_json("old_manifest_verification.json", old_ver)

# ---- 2. new revision facts ----
dur_new = [r["duration"] for r in new]
new_ver = {
    "rows": len(new), "unique_id": len({r["id"] for r in new}),
    "unique_youtube_id": len({r["youtube_id"] for r in new}),
    "unique_channel": len({r["channel"] for r in new}),
    "total_duration_h_metadata": round(sum(dur_new) / 3600, 3),
    "label_source": dict(collections.Counter(r["label_source"] for r in new)),
    "fields": sorted(new[0].keys()),
}

# ---- 3. matching ----
def dk(x): return round(float(x), 3)
by_vd = collections.defaultdict(list)
by_vt = collections.defaultdict(list)
by_vtn = collections.defaultdict(list)
for i, r in enumerate(new):
    by_vd[(r["youtube_id"], dk(r["duration"]))].append(i)
    by_vt[(r["youtube_id"], r["text"])].append(i)
    for fld in ("text", "text_youtube", "text_v5", "text_gemini"):
        if r.get(fld):
            by_vtn[(r["youtube_id"], cmp_norm(r[fld]))].append(i)

res = []
for o in man:
    idx = int(o["_row_idx"])
    vid, dur, txt = o["youtube_id"], dk(o["duration_sec"]), o["text"]
    method, cand = None, []
    c1 = by_vd.get((vid, dur), [])
    if len(c1) == 1:
        method, cand = "A_vid+duration_unique", c1
    elif len(c1) > 1:
        c = [i for i in c1 if new[i]["text"] == txt] or [i for i in c1 if cmp_norm(new[i]["text"]) == cmp_norm(txt)]
        if len(c) == 1:
            method, cand = "A2_vid+duration+text", c
        else:
            method, cand = "AMBIGUOUS_vid+duration", c1
    else:
        c2 = by_vt.get((vid, txt), [])
        if len(c2) == 1:
            method, cand = "B_vid+exact_text(duration_changed)", c2
        elif len(c2) > 1:
            method, cand = "AMBIGUOUS_vid+text", c2
        else:
            c3 = sorted(set(by_vtn.get((vid, cmp_norm(txt)), [])))
            if len(c3) == 1:
                method, cand = "C_vid+normalized_any_text_field", c3
            elif len(c3) > 1:
                method, cand = "AMBIGUOUS_vid+normtext", c3
            else:
                method, cand = "UNMATCHED", []
    row = {"old__row_idx": idx, "old_split": o["split"], "method": method, "n_candidates": len(cand)}
    if len(cand) == 1 and not method.startswith("AMBIG"):
        n = new[cand[0]]
        otw = parse_list_str(o["target_words"]) or []
        ntw = n["target_words"] or []
        row.update(
            new_row_idx=cand[0], new_id=n["id"],
            position_stable=(cand[0] == idx),
            text_identical=(n["text"] == txt),
            text_norm_identical=(cmp_norm(n["text"]) == cmp_norm(txt)),
            old_text_equals_text_youtube=(n["text_youtube"] == txt),
            old_text_equals_text_gemini=(n["text_gemini"] == txt),
            target_words_identical=(otw == ntw),
            target_words_set_identical=(set(map(str.lower, otw)) == set(map(str.lower, ntw))),
            channel_same=(n["channel"] == o["channel"]),
            label_source_same=(n["label_source"] == o["label_source"]),
            duration_same=(dk(n["duration"]) == dur),
        )
    else:
        row["new_row_idx"] = ""
        row["candidates"] = ";".join(str(i) for i in cand[:6])
    res.append(row)

keys = ["old__row_idx", "old_split", "method", "n_candidates", "new_row_idx", "new_id", "position_stable", "text_identical",
        "text_norm_identical", "old_text_equals_text_youtube", "old_text_equals_text_gemini", "target_words_identical",
        "target_words_set_identical", "channel_same", "label_source_same", "duration_same", "candidates"]
write_csv("old_new_matching.csv", keys, [[r.get(k, "") for k in keys] for r in res])

matched = [r for r in res if r.get("new_row_idx") != ""]
M = len(matched)
def cnt(k): return sum(1 for r in matched if r[k] is True)
used = collections.Counter(r["new_row_idx"] for r in matched)
multi_used = sum(1 for v in used.values() if v > 1)
mset = set(used)
unmatched_new = [i for i in range(len(new)) if i not in mset]
sel_by_ls = collections.Counter(new[i]["label_source"] for i in mset)
all_by_ls = collections.Counter(r["label_source"] for r in new)
summ = {
    "old_rows": len(man), "new_rows": len(new),
    "match_method_counts": dict(collections.Counter(r["method"] for r in res)),
    "matched_uniquely": M,
    "ambiguous": sum(1 for r in res if r["method"].startswith("AMBIG")),
    "unmatched_old_not_found": sum(1 for r in res if r["method"] == "UNMATCHED"),
    "new_rows_claimed_by_more_than_one_old_row": multi_used,
    "among_matched": {
        "position_stable (old _row_idx == new row index; diagnostic only)": cnt("position_stable"),
        "text_identical": cnt("text_identical"), "text_changed_only_by_normalisation": sum(1 for r in matched if not r["text_identical"] and r["text_norm_identical"]),
        "text_substantively_changed": sum(1 for r in matched if not r["text_norm_identical"]),
        "old_text_equals_new_text_youtube(i.e. old label may be YouTube caption)": cnt("old_text_equals_text_youtube"),
        "target_words_identical_ordered": cnt("target_words_identical"),
        "target_words_set_identical_case_insens": cnt("target_words_set_identical"),
        "target_words_changed": sum(1 for r in matched if not r["target_words_set_identical"]),
        "channel_same": cnt("channel_same"), "label_source_same": cnt("label_source_same"), "duration_same": cnt("duration_same"),
    },
    "new_rows_not_matched_to_any_old_row": len(unmatched_new),
    "old_subset_selection_rate_by_label_source": {k: {"selected": sel_by_ls.get(k, 0), "available_in_new": v, "rate_pct": pct(sel_by_ls.get(k, 0), v)} for k, v in all_by_ls.items()},
    "unique_videos_new_total": new_ver["unique_youtube_id"],
    "videos_in_old_manifest": len({r["youtube_id"] for r in man}),
    "videos_only_in_new": len({new[i]["youtube_id"] for i in unmatched_new} - {r["youtube_id"] for r in man}),
    "method_note": "Identifier = (youtube_id, duration rounded to 1 ms) with text tie-break; fallback (youtube_id, text). "
                   "No stable per-row ID exists in old manifest (the new `id` embeds start/end ms, absent in old). "
                   "Metadata match is NOT proof of identical audio; see audio_reuse_check for a sampled audio comparison.",
    "status": "VERIFIED for metadata matching; audio identity NOT VERIFIED except for sampled clips",
}
# INFERRED semantics of old `all_keywords_match` (cross-tab against our own token check on the matched current row)
def has_tok(w, ctext): return (" " + cmp_norm(w) + " ") in (" " + ctext + " ")
xt = collections.Counter()
old_by_idx = {int(o["_row_idx"]): o for o in man}
for r in matched:
    o = old_by_idx[r["old__row_idx"]]; n = new[r["new_row_idx"]]
    ct = cmp_norm(o["text"])
    ok_word = all(has_tok(w, ct) for w in (n["target_words"] or []))
    ok_surf = all(has_tok(t["word"], ct) or has_tok(t["surface"], ct) for t in n["targets"])
    xt[(o["all_keywords_match"], "word_tokens_all_in_text=" + str(ok_word), "word_or_surface_all_in_text=" + str(ok_surf))] += 1
summ["old_all_keywords_match_crosstab(INFERRED semantics)"] = {" | ".join(k): v for k, v in sorted(xt.items())}
# selection structure of the old subset: were whole videos selected?
new_by_vid = collections.Counter(r["youtube_id"] for r in new)
old_by_vid = collections.Counter(r["youtube_id"] for r in man)
full = sum(1 for v, c in old_by_vid.items() if new_by_vid[v] == c)
frac = sorted(c / new_by_vid[v] for v, c in old_by_vid.items())
summ["old_subset_structure"] = {
    "old_videos": len(old_by_vid), "old_videos_fully_included(all new rows of that video are in old manifest)": full,
    "share_of_new_rows_of_old_videos_that_are_in_old_manifest": {"min": round(frac[0], 3), "median": round(frac[len(frac) // 2], 3), "max": round(frac[-1], 3)},
    "new_rows_belonging_to_old_videos_but_not_in_old_manifest": sum(new_by_vid[v] - c for v, c in old_by_vid.items()),
    "old_rows_position_range_vs_new": [min(int(r["_row_idx"]) for r in man), max(int(r["_row_idx"]) for r in man), len(new) - 1],
    "interpretation": "Old manifest is a sub-sample of the current revision; the selection rule is NOT documented in any artifact (INFERRED only from the distribution above).",
}
dch = [r for r in matched if r["duration_same"] is not True]
summ["duration_changed_rows"] = [{"old__row_idx": r["old__row_idx"], "new_id": r["new_id"], "method": r["method"],
        "old_duration_sec": float(next(o["duration_sec"] for o in man if int(o["_row_idx"]) == r["old__row_idx"])),
        "new_duration": new[r["new_row_idx"]]["duration"]} for r in dch]
# examples of changes
ex = [r for r in matched if not r["text_norm_identical"]][:10]
summ["examples_text_substantively_changed"] = [
    {"old__row_idx": r["old__row_idx"], "old_text": next(o["text"] for o in man if int(o["_row_idx"]) == r["old__row_idx"]),
     "new_text": new[r["new_row_idx"]]["text"]} for r in ex]
write_json("old_new_matching_summary.json", summ)
write_json("dataset_version_new_summary.json", new_ver)
print(json.dumps({k: v for k, v in summ.items() if k != "examples_text_substantively_changed"}, ensure_ascii=False, indent=1))
