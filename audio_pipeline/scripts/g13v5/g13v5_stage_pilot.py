"""Stage `real_audio_pilot` (G1.3 v5, STRICT internal_test isolation + SPLIT-AWARE selection; minimal manifest = UNCOMPRESSED pilot_manifest_min.jsonl loaded with its PINNED sha256). Rights gate FIRST. Re-reads the footers + id columns (metadata category, metered), verifies them against the pinned evidence, derives the FULL row-group
composition from the live ids (ALL internal_test rows), plans only over CLEAN row groups (deterministic; plan fingerprint pinned), writes the manifest BEFORE any audio request, re-checks isolation at the reader, meters audio bytes
against the cumulative cap, then materialises/FLAC/shards/measures with the existing pilot code. Nothing here relaxes a bound; the shortfall vs the (non-mandatory) target is reported.
usage: g13v5_stage_pilot.py OUT.json EXEC_ID WORKDIR PREP_SRC BUNDLE_DIR RIGHTS_JSON PILOT_JSON GATES_JSON PINS_JSON [--fixture-dir DIR]"""
import csv, hashlib, json, os, sys

def main():
    out, exec_id, work, prep_src, bundle, rights_json, pilot_json, gates_json, pins_json = sys.argv[1:10]; fx = sys.argv[sys.argv.index("--fixture-dir") + 1] if "--fixture-dir" in sys.argv else None
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, prep_src)
    from g12_common import Report
    from prep_v2 import rights_gate as RG
    R = Report("real_audio_pilot", exec_id, "REAL_AUDIO_PILOT", out); kind = "FIXTURE" if fx else "REAL"
    try:
        rights_cfg = json.loads(rights_json); RG.require_cleared(rights_cfg, "REAL_AUDIO_PILOT")                      # first statement of real work
        from prep_v2 import hf_meta as H, hf_strict as HS, membership as MB, pilot as PL, pilot_measure as PM, shards as SH, strict_pilot as SP, strict_pilot_v3 as S3, manifest_jsonl as MJ
        from prep_v2.util import write_json
        P = json.loads(pilot_json); G = json.loads(gates_json); PINS = json.loads(pins_json); rights = RG.from_project_config(rights_cfg); REPO = "nhatminh/code_switch_OM"; PIN = RG.PINNED_REVISION; MiB = 2 ** 20
        for k in ("shard_max_bytes", "shard_max_members", "cache_bytes", "max_download_bytes", "max_rowgroup_audio_bytes", "overshoot", "max_channel_share", "target_seconds", "seed"):
            if P.get(k) is None: raise ValueError("pilot bound %r must be set explicitly" % k)
        ST = P.get("split_targets")
        if not isinstance(ST, dict) or set(ST) != {"train", "validation"} or sum(ST.values()) != P["target_seconds"]: raise ValueError("split_targets must be {train, validation} summing to target_seconds (targets, not gates)")
        if fx: PINS = {**PINS, **json.load(open(os.path.join(fx, "fixture_pins.json")))}
        os.makedirs(work, exist_ok=True); rep_dir = os.path.dirname(out); audio_cfg = dict(json.load(open(os.path.join(bundle, "prep_v2.json")))["audio"]); audio_cfg["min_free_gb"] = P.get("min_free_bytes", 5 * 2 ** 30) / 1e9
        rows = MJ.load_min_manifest(os.path.join(bundle, "pilot_manifest_min.jsonl"), PINS["MIN_MANIFEST_SHA256"], PINS.get("EXPECTED_MANIFEST_ROWS")); SP.assert_no_forbidden_fields(rows); pol = json.load(open(os.path.join(bundle, "exp1_p2_v1_policy.json"))); split_of = {r["original_sample_id"]: r["split"] for r in rows}
        exp1 = MB.apply_policy(rows, pol); counts = MB.check_counts(exp1, PINS["EXPECTED_COUNTS"]); cand = MB.select_for_materialization(exp1)
        R.add("P0.gates_recorded", all(G.values()), json.dumps(G), kind=kind); R.add("P1.membership_counts_exact_and_no_transcripts", counts == PINS["EXPECTED_COUNTS"], json.dumps(counts), kind=kind)
        tab_path = os.path.join(bundle, "hf_metadata_evidence", "row_group_table.csv"); rep_path = os.path.join(bundle, "hf_metadata_evidence", "hf_metadata_report.json"); sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
        R.add("P2a.evidence_files_match_pinned_hashes", fx is not None or (sh(tab_path) == PINS["RG_TABLE_SHA256"] and sh(rep_path) == PINS["EVIDENCE_REPORT_SHA256"]), "row_group_table + hf_metadata_report sha256 pinned", kind=kind)
        evidence = list(csv.DictReader(open(tab_path))); expected_layout = {(t["unit"], int(t["row_group"])): (int(t["rows"]), int(t["audio_bytes"])) for t in evidence}; rg_bytes = {k: v[1] for k, v in expected_layout.items()}
        meter = HS.ByteMeter({"metadata": 64 * MiB, "audio": P["max_download_bytes"]}); inner = H.LocalFileRangeOpener(fx) if fx else None; mo, ao = HS.BudgetedOpener(meter, "metadata", inner), HS.BudgetedOpener(meter, "audio", inner)
        if fx: units = sorted(os.path.relpath(os.path.join(r, f), fx) for r, _, fs in os.walk(os.path.join(fx, "data")) for f in fs if f.endswith(".parquet"))
        else:
            import urllib.request
            meter.reserve("metadata", 1 << 20); req = urllib.request.Request("https://huggingface.co/api/datasets/%s/revision/%s" % (REPO, PIN), headers={"User-Agent": HS.BudgetedOpener.UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r: body = r.read((1 << 20) + 1)
            meter.add("metadata", len(body)); d = json.loads(body); R.add("P2b.hub_revision_matches_pin", d["sha"] == PIN, "hub sha " + d["sha"][:12]); units = sorted(s["rfilename"] for s in d.get("siblings", []) if s["rfilename"].startswith("data/train-") and s["rfilename"].endswith(".parquet"))
        R.add("P2c.shard_set_equals_evidence", set(units) == {k[0] for k in expected_layout}, "%d shards" % len(units), kind=kind)
        src = HS.StrictRangeParquetSource(units, lambda u: H.HttpRangeSource(H.hf_url(REPO, PIN, u), opener=mo), lambda u: H.HttpRangeSource(H.hf_url(REPO, PIN, u), opener=ao), rights, {}, set(), split_of, expected_layout, P["max_rowgroup_audio_bytes"])
        snap = sorted(({"id": r["original_sample_id"], "_row_idx": int(r["source_row_locator"].split("#")[1])} for r in rows), key=lambda r: r["_row_idx"]); mp = SH.validate_shard_mapping(units, src.read_ids, snap)
        R.add("P3.shard_mapping_verified", mp["verified"], "mapped=%d issues=%d" % (mp["mapped"], mp["n_issues"]), kind=kind)
        if not mp["verified"]: raise RuntimeError("shard mapping not verified: stopping")
        drift = [(u, g) for u in units for g, (n, b) in enumerate(zip(src.report(u)["rows_per_row_group"], src.report(u)["audio_bytes_per_row_group"])) if expected_layout.get((u, g)) != (n, b)]
        R.add("P2d.live_layout_equals_evidence", not drift and sum(src.report(u)["num_row_groups"] for u in units) == len(expected_layout), "%d row groups; drift=%d" % (len(expected_layout), len(drift)), kind=kind)
        if drift: raise SP.IsolationViolation("live row-group layout differs from the pinned evidence (%d row groups): stopping" % len(drift))
        ids_by_unit = {u: src._ids[u] for u in units}; comp = SP.composition_from_live_ids(ids_by_unit, split_of); clean = SP.clean_row_groups(comp)
        R.add("P4.composition_known_and_clean_pool_as_pinned", len(comp) == PINS["EXPECTED_ROW_GROUPS"] and len(clean) == PINS["EXPECTED_CLEAN_ROW_GROUPS"], "row groups %d, clean %d (ALL internal_test rows counted)" % (len(comp), len(clean)), kind=kind)
        rg_of = {i: (u, g) for u, rgs in ids_by_unit.items() for g, ids in enumerate(rgs) for i in ids}
        sel, man = S3.plan_split_aware(cand, rg_of, rg_bytes, comp, ST, P["seed"], P["max_download_bytes"], P["max_rowgroup_audio_bytes"], P["overshoot"], P["max_channel_share"])
        if not sel: raise RuntimeError("empty pilot selection: stopping")
        R.add("P5a.split_aware_channel_caps_respected", all(v["cap_respected"] for v in man["split_aware"]["channel_share"]["per_split"].values()) and man["split_aware"]["channel_share"]["whole_pilot"]["within_max_channel_share"], json.dumps(man["split_aware"]["channel_share"]["whole_pilot"]), kind=kind)
        R.add("P5.plan_fingerprint_equals_pinned", fx is not None or man["plan_fingerprint"] == PINS["PLAN_FINGERPRINT"], "plan fingerprint %s" % man["plan_fingerprint"][:16], kind=kind)
        if not fx and man["plan_fingerprint"] != PINS["PLAN_FINGERPRINT"]: raise RuntimeError("plan differs from the pinned deterministic plan: stopping")
        write_json(os.path.join(rep_dir, "pilot_manifest.json"), man); R.add("P6.manifest_written_before_any_audio_request", meter.used["audio"] == 0 and os.path.exists(os.path.join(rep_dir, "pilot_manifest.json")), "audio bytes so far: %d" % meter.used["audio"], kind=kind)
        R.add("P7.plan_within_caps_and_strictly_clean", man["planned_download_bytes"] <= P["max_download_bytes"] and man["isolation"]["internal_test_rows_in_needed_row_groups"] == 0 and man["isolation"]["unknown_rows"] == 0, "planned %d <= %d; internal_test rows in needed row groups: 0" % (man["planned_download_bytes"], P["max_download_bytes"]), kind=kind)
        src.comp, src.allowed = comp, {tuple(x) for x in man["row_groups_needed"]}; mapping = {oid: u for oid, (u, i) in mp["mapping"].items()}
        rep = PL.run_pilot(cand, src, rights, os.path.join(work, "pilot"), audio_cfg, mapping=mapping, target_seconds=P["target_seconds"], seed=P["seed"], shard_max_bytes=P["shard_max_bytes"], shard_max_members=P["shard_max_members"], cache_bytes=P["cache_bytes"],
                           wav_policy=P.get("wav_policy", "keep"), selected=sel, selection_info={k: v for k, v in man.items() if k not in ("samples", "isolation")}, measure=lambda ctx: PM.measure_pilot(ctx, max_duration=P.get("loader_max_duration", 30.0)), min_free_bytes=P.get("min_free_bytes", 5 * 2 ** 30))
        acc = HS.accounting(meter, [mo, ao], man["planned_download_bytes"]); rep["accounting"] = acc; rep["isolation"] = {**{k: v for k, v in man["isolation"].items() if k != "composition_of_needed"}, "row_groups_read": ["%s#%d" % k for k in src.rg_reads], "reader_level_checks_passed": src.isolation_checks}
        rep["hf_io"] = {"audio_bytes_fetched": acc["audio_bytes_received_application_layer"], "planned_download_bytes": man["planned_download_bytes"], "cap": P["max_download_bytes"]}; rep["pilot_target"] = man["pilot_target"]; R.extra["pilot"] = rep
        for k, v in rep["hard_integrity"].items(): R.add("P." + k, v, "hard integrity gate", kind=kind)
        R.add("P.reader_isolation_every_row_group_read_was_clean", bool(src.rg_reads) and all(k in set(clean) and k in src.allowed for k in src.rg_reads) and src.isolation_checks >= len(src.rg_reads), "%d row groups read, %d reader-level checks" % (len(src.rg_reads), src.isolation_checks), kind=kind)
        R.add("P.audio_bytes_within_cumulative_cap", acc["audio_bytes_received_application_layer"] <= P["max_download_bytes"] and acc["metadata_bytes_received_application_layer"] <= 64 * MiB and acc["all_206"], "audio %d <= %d; metadata %d" % (acc["audio_bytes_received_application_layer"], P["max_download_bytes"], acc["metadata_bytes_received_application_layer"]), kind=kind)
        R.add("P.native_lhotse_executed", bool(rep.get("measurements", {}).get("real_B")) and all(v.get("coverage_each_sample_once") for v in rep["measurements"]["real_B"].values()), "native Lhotse loader ran for every worker setting and covered each sample once", kind=kind)
        R.add("P.ledger_accounts_for_every_selected", bool(rep["materialize"]["status_counts"]) and sum(rep["materialize"]["status_counts"].values()) == len(sel), "status counts %s for %d selected" % (rep["materialize"]["status_counts"], len(sel)), kind=kind)
    except BaseException as e:
        import traceback; R.add("P.main", False, "EXCEPTION %s: %s | %s" % (type(e).__name__, str(e)[:300], traceback.format_exc()[-500:]))
    R.finalize()

if __name__ == "__main__": main()
