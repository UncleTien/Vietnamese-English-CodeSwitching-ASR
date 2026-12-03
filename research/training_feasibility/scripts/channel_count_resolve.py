#!/usr/bin/env python3 -I
"""Read-only: reproduce each channel count definition from the master manifest and test split independence under EVERY definition.
Usage: channel_count_resolve.py REPO OUT.json (no audio, no network, nothing modified)."""
import collections, gzip, json, sys, os, hashlib
repo, out = sys.argv[1:3]
mm = os.path.join(repo, "audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz")
R = [json.loads(l) for l in gzip.open(mm, "rt", encoding="utf-8")]
# --- definitions
names_row = {r["channel_name"] for r in R if r.get("channel_name")}
ids_row = {r["channel_id"] for r in R if r.get("channel_id")}
pv_name = collections.defaultdict(collections.Counter)      # first-seen order of master rows (sample_id order is not dataset order -> tie-break may differ)
for r in R:
    if r.get("channel_name"): pv_name[r["youtube_id"]][r["channel_name"]] += 1
modal_name = {v: c.most_common(1)[0][0] for v, c in pv_name.items()}
D = {"D1_distinct_raw_channel_names_row_level": len(names_row),
     "D2_distinct_channel_id_row_level": len(ids_row),
     "D3_distinct_modal_channel_name_per_video": len(set(modal_name.values())),
     "D4_distinct_channel_id_of_modal_name_per_video": len({r["channel_id"] for r in R if modal_name.get(r["youtube_id"]) == r.get("channel_name")}),
     "documented_audited_value": 3072}
# name -> id collisions (channel_key normalisation)
n2i = collections.defaultdict(set); i2n = collections.defaultdict(set)
for r in R:
    if r.get("channel_name") and r.get("channel_id"): n2i[r["channel_name"]].add(r["channel_id"]); i2n[r["channel_id"]].add(r["channel_name"])
D["names_mapping_to_>1_id"] = sum(1 for v in n2i.values() if len(v) > 1)
D["ids_covering_>1_raw_name(normalisation merges)"] = sum(1 for v in i2n.values() if len(v) > 1)
D["records_without_channel_name"] = sum(1 for r in R if not r.get("channel_name"))
D["videos_with_>1_channel_name"] = sum(1 for c in pv_name.values() if len(c) > 1)
# --- split independence under every definition
def spl(keyfn):
    s = collections.defaultdict(set)
    for r in R:
        k = keyfn(r)
        if k: s[k].add(r["split"])
    return sum(1 for v in s.values() if len(v) > 1)
I = {"raw_channel_name": spl(lambda r: r.get("channel_name")), "channel_id": spl(lambda r: r.get("channel_id")),
     "modal_name_of_video": spl(lambda r: modal_name.get(r["youtube_id"])), "youtube_id": spl(lambda r: r["youtube_id"]), "group_id": spl(lambda r: r["group_id"])}
# every name seen in a video must sit in the video's split (the grouping key unions ALL names of a video)
vs = collections.defaultdict(set)
for r in R: vs[r["youtube_id"]].add(r["split"])
I["videos_in_>1_split"] = sum(1 for v in vs.values() if len(v) > 1)
res = {"grouping_key_used_by_split_v1": "prep_v2.splitting.build_groups: union-find over video nodes ('v:'+youtube_id), channel nodes ('c:'+channel_id for EVERY channel name seen in the video, `_channel_ids_in_video`), and identical normalised transcripts. Gipbench never consulted.",
       "count_definitions": D, "cross_split_overlap_by_definition(0 = independent)": I,
       "all_independent": all(v == 0 for v in I.values())}
json.dump(res, open(out, "w"), indent=1, sort_keys=True); print(json.dumps(res, indent=1))
