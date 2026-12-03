#!/usr/bin/env python3
"""Consolidate Task C machine-readable report: outputs/dataset_version_report.json (from other outputs; no network)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import json
from common import *
def J(n): return json.load(open(os.path.join(OUT, n), encoding="utf-8"))
hub, snap, ov, ms = J("hub_metadata.json"), J("snapshot_manifest.json"), J("old_manifest_verification.json"), J("old_new_matching_summary.json")
q = J("dataset_quality_summary.json")["D1_general"]
old_cols = ov["columns"]; new_cols = ["id", "audio", "text", "target_words", "targets", "youtube_id", "youtube_url", "channel", "yt_start", "yt_end", "duration", "text_youtube", "text_v5", "text_gemini", "label_source"]
rep = {
    "dataset": {"repository_id": hub["repository_id"], "revision_sha": hub["hub_sha_at_access"], "last_modified": hub["hub_last_modified"], "created_at": hub["hub_created_at"],
                "access_date_utc": hub["access_date_utc"], "gated": hub["gated"], "private": hub["private"], "license": "NOT DECLARED in dataset card (audio from YouTube); usage/redistribution terms unknown",
                "splits": ["train (single split; 49,729 rows)"], "rows_verified": snap["rows"], "rows_server_reported": hub["datasets_server"]["num_rows"],
                "total_hours_from_metadata": q["total_hours_from_metadata"], "duration_sec_min_max": [q["duration_sec"]["min"], q["duration_sec"]["max"]],
                "data_shards": hub["data_shards"], "parquet_bytes_total": hub["data_total_bytes"], "audio_storage": "embedded in parquet shards (data/train-NNNNN.parquet; ~1,000 rows each), FLAC 16 kHz mono per dataset card; accessed here only as metadata and 10 sampled clips",
                "label_file": hub["labels_file"], "unique_youtube_id": q["unique_youtube_id"], "unique_channel_nonempty": q["unique_channel(non-empty, video-level map)"],
                "last_commits": hub["commit_history_main(newest first)"]},
    "schema": {"current_fields": new_cols, "old_manifest_fields": old_cols,
               "added_in_current": [c for c in new_cols if c not in old_cols and c != "audio"], "present_only_in_old_manifest": [c for c in old_cols if c not in new_cols],
               "renamed": {"duration_sec(old)": "duration(new)"}, "type_changes": {"target_words": "old: string repr of list; new: list<string>"},
               "transcript_field": "text (golden label since 2026-10-29; old text before that date is now `text_youtube`)",
               "keyword_fields": "target_words (list[str]); targets (list[{word, surface, start, end, align_score}])"},
    "change_timeline_from_card_and_hub": {"2026-10-14": "repository created", "2026-10-29": "golden-label commit: text = YouTube + v5 + Gemini merge; text_youtube/text_v5/text_gemini/label_source added; labels/golden_labels.parquet added",
                                          "note": "Old manifest already contains label_source (golden-era) and all 7,800 old `text` values equal current `text` -> old manifest was prepared from a golden-era revision."},
    "old_manifest": {k: ov[k] for k in ("sha256", "split_counts_from_manifest_all", "unique_youtube_id", "unique_channel", "label_source", "total_duration_h_metadata")},
    "old_vs_current": {k: ms[k] for k in ("matched_uniquely", "ambiguous", "unmatched_old_not_found", "new_rows_not_matched_to_any_old_row", "among_matched", "match_method_counts", "videos_in_old_manifest", "unique_videos_new_total", "videos_only_in_new")},
    "snapshot": {k: snap[k] for k in ("snapshot_file", "snapshot_sha256", "audio_included", "source")},
    "pipeline_impact": [
        "`_row_idx` equals the current dataset row position for all 7,800 old rows (diagnostic only); do not rely on position: new `id` (youtube_id_startms_endms) exists and is unique (49,729/49,729).",
        "Old notebook compares streaming `text` to manifest `text`; this still matches 7,800/7,800 on the current revision, but would fail silently on any future label commit -> pin revision SHA.",
        "Old manifest has no `id`, start/end ms or text_youtube/text_v5/text_gemini: cannot reproduce QA signals without joining to the new revision.",
        "Dataset grew from >=47,800 rows (old max _row_idx 47,799) to 49,729 rows; old manifest is a 15.7% sub-sample.",
    ],
}
write_json("dataset_version_report.json", rep)
print("written", len(json.dumps(rep)))
