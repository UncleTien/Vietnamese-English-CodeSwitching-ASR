"""Stage `hf_metadata` (METADATA-ONLY; needs no rights; does NOT read the audio column and never decodes audio). For every parquet shard of the pinned revision it fetches ONLY the exact footer and the id column
chunks with explicit HTTP Range requests (prep_v2.hf_meta), proves from the footer that no forbidden (audio) chunk is requested, verifies schema / shard identity / row-group layout and the id -> row
mapping against the pinned snapshot, and records exact application-layer bytes received. If the server ignores Range the stage stops (RangeNotHonored).
usage: g13_stage_hfmeta.py OUT.json EXEC_ID WORKDIR PREP_SRC BUNDLE_DIR [--fixture-dir DIR]"""
import json, os, sys

def main():
    out, exec_id, work, prep_src, bundle = sys.argv[1:6]; fx = sys.argv[sys.argv.index("--fixture-dir") + 1] if "--fixture-dir" in sys.argv else None
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, prep_src)
    from g12_common import Report
    from prep_v2 import hf_meta as H, rights_gate as RG, shards as SH
    from prep_v2.util import read_jsonl_gz
    R = Report("hf_metadata", exec_id, "REAL_AUDIO_PILOT", out); os.makedirs(work, exist_ok=True); PIN = RG.PINNED_REVISION; REPO = "nhatminh/code_switch_OM"
    try:
        master = read_jsonl_gz(os.path.join(bundle, "master_manifest.jsonl.gz"))
        if fx: units = sorted(os.path.relpath(os.path.join(r, f), fx) for r, _, fs in os.walk(os.path.join(fx, "data")) for f in fs if f.endswith(".parquet")); opener = H.LocalFileRangeOpener(fx); sha = PIN
        else:
            from huggingface_hub import HfApi
            api = HfApi(); sha = api.dataset_info(REPO, revision=PIN).sha; units = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset", revision=PIN) if f.startswith("data/train-") and f.endswith(".parquet")); opener = None
        R.add("H1.revision_matches_pin", sha == PIN, "hub sha %s" % sha, kind="REAL" if not fx else "FIXTURE")
        reports, srcs = {}, {}
        def reader(u):
            src = H.HttpRangeSource(H.hf_url(REPO, PIN, u), opener=opener); srcs[u] = src; per_rg, rep = H.read_ids(src); reports[u] = rep; return [i for rg in per_rg for i in rg]
        snap = sorted(({"id": r["original_sample_id"], "_row_idx": int(r["source_row_locator"].split("#")[1])} for r in master), key=lambda r: r["_row_idx"])
        mp = SH.validate_shard_mapping(units, reader, snap)
        R.add("H2.shard_mapping_verified", mp["verified"], "units=%d rows_in_units=%d snapshot_rows=%d mapped=%d issues=%d" % (mp["units"], mp["rows_in_units"], mp["snapshot_rows"], mp["mapped"], mp["n_issues"]), kind="REAL" if not fx else "FIXTURE")
        R.add("H3.schema_has_id_and_audio_leaves", all("id" in r["columns"] and any(c.startswith("audio") for c in r["columns"]) for r in reports.values()) and bool(reports), "columns of the first shard: %s" % (next(iter(reports.values()))["columns"] if reports else None))
        R.add("H4.no_audio_chunk_range_requested", all(r["audio_chunk_ranges_requested"] == 0 and r["audio_column_read"] is False for r in reports.values()), "audio_chunk_ranges_requested summed=%d" % sum(r["audio_chunk_ranges_requested"] for r in reports.values()))
        tot_http = sum(r["http_bytes_received"] for r in reports.values()); tot_file = sum(r["file_size"] for r in reports.values())
        R.add("H5.bytes_bounded_and_range_honoured", all(r["http_bytes_received"] <= 64 * 2 ** 20 for r in reports.values()) and tot_http < 0.05 * tot_file, "application-layer bytes received %d of %d shard bytes (%.4f%%)" % (tot_http, tot_file, 100.0 * tot_http / max(1, tot_file)))
        rgs = [(u, i, n, b) for u, r in reports.items() for i, (n, b) in enumerate(zip(r["rows_per_row_group"], r["audio_bytes_per_row_group"]))]
        R.extra["hf_io"] = {"units": len(units), "http_bytes_received": tot_http, "total_shard_bytes": tot_file, "http_requests": sum(r["http_requests"] for r in reports.values()), "retries": sum(s.stats["retries"] for s in srcs.values()),
                            "row_groups": len(rgs), "rows_per_row_group": {"min": min(x[2] for x in rgs), "max": max(x[2] for x in rgs)}, "audio_bytes_per_row_group": {"min": min(x[3] for x in rgs), "max": max(x[3] for x in rgs)},
                            "columns": next(iter(reports.values()))["columns"], "per_unit": {u: {k: r[k] for k in ("file_size", "num_row_groups", "num_rows", "footer_bytes_requested", "id_read_bytes_requested", "http_bytes_received")} for u, r in reports.items()},
                            "note": "audio column never requested; bytes are application-layer counts of the Range responses"}
        json.dump([{"unit": u, "row_group": i, "rows": n, "audio_bytes": b} for u, i, n, b in rgs], open(os.path.join(work, "row_group_table.json"), "w"))
    except Exception as e:
        import traceback; R.add("H.main", False, "EXCEPTION %r | %s" % (e, traceback.format_exc()[-600:]))
    R.finalize()

if __name__ == "__main__": main()
