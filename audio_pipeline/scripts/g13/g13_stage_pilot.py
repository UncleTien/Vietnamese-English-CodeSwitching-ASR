"""Stage `real_audio_pilot` (G1.3). Rights gate FIRST. Plans the pilot from metadata (row-group aware, deterministic, manifest written BEFORE any audio request), then materialises only the needed row groups
through the allowlisted range reader, verifies FLAC losslessness, builds bounded shards, measures native-Lhotse loader behaviour, same-session recovery, storage and feature agreement. It excludes nothing by quality.
usage: g13_stage_pilot.py OUT.json EXEC_ID WORKDIR PREP_SRC BUNDLE_DIR RIGHTS_JSON PILOT_JSON GATES_JSON [--fixture-dir DIR]"""
import json, os, sys

def main():
    out, exec_id, work, prep_src, bundle, rights_json, pilot_json, gates_json = sys.argv[1:9]; fx = sys.argv[sys.argv.index("--fixture-dir") + 1] if "--fixture-dir" in sys.argv else None
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, prep_src)
    from g12_common import Report
    from prep_v2 import rights_gate as RG
    R = Report("real_audio_pilot", exec_id, "REAL_AUDIO_PILOT", out)
    try:
        rights_cfg = json.loads(rights_json); RG.require_cleared(rights_cfg, "REAL_AUDIO_PILOT")                   # first statement of real work
        from prep_v2 import hf_meta as H, membership as MB, pilot as PL, pilot_measure as PM, shards as SH
        from prep_v2.util import read_jsonl_gz, write_json
        P = json.loads(pilot_json); G = json.loads(gates_json); rights = RG.from_project_config(rights_cfg); REPO = "nhatminh/code_switch_OM"; PIN = RG.PINNED_REVISION
        for k in ("shard_max_bytes", "shard_max_members", "cache_bytes", "max_download_bytes", "max_rowgroup_audio_bytes"):
            if P.get(k) is None: raise ValueError("pilot bound %r must be set explicitly" % k)
        os.makedirs(work, exist_ok=True); audio_cfg = dict(json.load(open(os.path.join(bundle, "prep_v2.json")))["audio"]); audio_cfg["min_free_gb"] = P.get("min_free_bytes", 5 * 2 ** 30) / 1e9
        master = read_jsonl_gz(os.path.join(bundle, "master_manifest.jsonl.gz")); pol = json.load(open(os.path.join(bundle, "exp1_p2_v1_policy.json")))
        expected = json.load(open(os.path.join(fx, "expected_counts.json"))) if fx else MB.EXPECTED      # real runs: the frozen 36,590/4,592/4,617 = 45,799
        exp1 = MB.apply_policy(master, pol); counts = MB.check_counts(exp1, expected); recs = MB.select_for_materialization(exp1)
        R.add("P0.gates_recorded", all(G.values()), json.dumps(G), kind="REAL" if not fx else "FIXTURE"); R.add("P1.membership_counts_exact", counts == expected, json.dumps(counts) + ("" if not fx else " (FIXTURE counts)"))
        if fx: units = sorted(os.path.relpath(os.path.join(r, f), fx) for r, _, fs in os.walk(os.path.join(fx, "data")) for f in fs if f.endswith(".parquet")); opener = H.LocalFileRangeOpener(fx)
        else:
            from huggingface_hub import HfApi
            units = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset", revision=PIN) if f.startswith("data/train-") and f.endswith(".parquet")); opener = None
        src = H.RangeParquetSource(units, lambda u: H.HttpRangeSource(H.hf_url(REPO, PIN, u), opener=opener), rights=rights, max_rowgroup_audio_bytes=P["max_rowgroup_audio_bytes"])
        snap = sorted(({"id": r["original_sample_id"], "_row_idx": int(r["source_row_locator"].split("#")[1])} for r in master), key=lambda r: r["_row_idx"])
        mp = SH.validate_shard_mapping(units, src.read_ids, snap); R.add("P2.shard_mapping_verified", mp["verified"], "mapped=%d issues=%d" % (mp["mapped"], mp["n_issues"]))
        if not mp["verified"]: raise RuntimeError("shard mapping not verified: the pilot does not start")
        rg_of, rg_bytes = {}, {}
        for u in units:
            rep = src.report(u); ids = [i for rg in src._ids[u] for i in rg]; k = 0
            for g, n in enumerate(rep["rows_per_row_group"]):
                for i in ids[k:k + n]: rg_of[i] = (u, g)
                rg_bytes[(u, g)] = rep["audio_bytes_per_row_group"][g]; k += n
        too_big = {k for k, b in rg_bytes.items() if b > P["max_rowgroup_audio_bytes"]}                      # a row group above the explicit cap is never fetched
        eligible = {k: b for k, b in rg_bytes.items() if k not in too_big}
        if not eligible: raise RuntimeError("no row group within max_rowgroup_audio_bytes=%d (smallest audio chunk %d): stopping" % (P["max_rowgroup_audio_bytes"], min(rg_bytes.values())))
        sel, man = PL.plan_pilot_fetch(recs, {k: v for k, v in rg_of.items() if v in eligible}, eligible, P["target_seconds"], P["seed"], P["max_download_bytes"], P.get("max_channel_share", 0.05))
        man["row_groups_excluded_by_rowgroup_cap"] = len(too_big)
        if not sel: raise RuntimeError("empty pilot selection (download cap %d too small for the row-group layout, or no candidates): stopping instead of producing a vacuous PASS" % P["max_download_bytes"])
        write_json(os.path.join(os.path.dirname(out), "pilot_manifest.json"), man)                                    # the manifest exists BEFORE any audio request
        R.add("P3.manifest_written_before_audio", os.path.exists(os.path.join(os.path.dirname(out), "pilot_manifest.json")) and src.audio_bytes_fetched == 0, "selected=%d planned_download=%d cap=%d" % (len(sel), man["planned_download_bytes"], P["max_download_bytes"]))
        R.add("P4.download_plan_within_cap", man["planned_download_bytes"] <= P["max_download_bytes"], "planned %d <= cap %d" % (man["planned_download_bytes"], P["max_download_bytes"]))
        R.add("P5.no_internal_test_selected", {r["split"] for r in sel} <= {"train", "validation"} and all(r["split"] != "internal_test" for r in sel), "splits=%s" % sorted({r["split"] for r in sel}))
        mapping = {oid: u for oid, (u, i) in mp["mapping"].items()}
        measure = lambda ctx: PM.measure_pilot(ctx, max_duration=P.get("loader_max_duration", 30.0))
        rep = PL.run_pilot(recs, src, rights, os.path.join(work, "pilot"), audio_cfg, mapping=mapping, target_seconds=P["target_seconds"], seed=P["seed"], shard_max_bytes=P["shard_max_bytes"], shard_max_members=P["shard_max_members"],
                           cache_bytes=P["cache_bytes"], wav_policy=P.get("wav_policy", "keep"), selected=sel, selection_info={k: v for k, v in man.items() if k not in ("samples",)}, measure=measure, min_free_bytes=P.get("min_free_bytes", 5 * 2 ** 30))
        rep["hf_io"] = {"audio_bytes_fetched": src.audio_bytes_fetched, "planned_download_bytes": man["planned_download_bytes"], "cap": P["max_download_bytes"]}; R.extra["pilot"] = rep
        for k, v in rep["hard_integrity"].items(): R.add("P." + k, v, "hard integrity gate", kind="REAL" if not fx else "FIXTURE")
        R.add("P.download_within_cap", src.audio_bytes_fetched <= P["max_download_bytes"], "fetched %d <= cap %d" % (src.audio_bytes_fetched, P["max_download_bytes"]))
        R.add("P.native_lhotse_executed", bool(rep.get("measurements", {}).get("real_B")) and all(v.get("coverage_each_sample_once") for v in rep["measurements"]["real_B"].values()), "native Lhotse loader ran for every worker setting and covered each sample once")
        R.add("P.ledger_accounts_for_every_selected", rep["materialize"]["status_counts"] and sum(rep["materialize"]["status_counts"].values()) == len(sel), "status counts %s for %d selected" % (rep["materialize"]["status_counts"], len(sel)))
    except Exception as e:
        import traceback; R.add("P.main", False, "EXCEPTION %r | %s" % (e, traceback.format_exc()[-700:]))
    R.finalize()

if __name__ == "__main__": main()
