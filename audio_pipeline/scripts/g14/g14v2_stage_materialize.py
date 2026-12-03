"""Stage `g14_materialize`, criteria v2 (run 2). Differences from the run-1 stage: (1) exhaustive conversion self-test before any dataset request; (2) P3 replaced by P3A (bit-exact defined quantisation) and P3B (rail occupancy), per clip;
(3) evidence (transport, isolation, resources, timings, counts, audio QA, transcript statistics, per-clip conversion findings, duplicates) is written AS SOON AS it is measured, before the PCM16 decision, and flushed again if the stage fails.
Everything else is unchanged. Rights gate FIRST. Verifies source layout/isolation, reproduces the audited transcripts from LIVE text, materialises with the EXISTING Materializer, measures PCM24->PCM16,
detects duplicates, applies the frozen exclusion rules, writes FLAC shards + manifests into EXPORT_DIR and exercises the native Lhotse loader on the export. No training, no optimizer, no model, CPU only.
usage: g14v2_stage_materialize.py OUT.json EXEC_ID WORKDIR SRC_DIR BUNDLE_DIR RIGHTS_JSON G14_JSON GATES_JSON PINS_JSON EXPORT_DIR ASSETS_DIR [--fixture-dir DIR]"""
import collections, csv, hashlib, io, json, os, resource, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor

def _fp_one(args):
    sid, path = args
    import soundfile as sf
    from g14 import fingerprint as FPm
    x, sr = sf.read(path, dtype="int16"); return sid, FPm.fingerprint(x, sr)

def jl(path, rows):
    with open(path + ".part", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(path + ".part", path)

def jd(path, o):
    with open(path + ".part", "w", encoding="utf-8") as f: json.dump(o, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(path + ".part", path)

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def du(p): return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs if not os.path.islink(os.path.join(r, f)))

def dist(v):
    v = sorted(x for x in v if x is not None); n = len(v)
    if not n: return None
    q = lambda p: v[min(n - 1, int(round(p * (n - 1))))]
    return {"n": n, "min": v[0], "p1": q(.01), "p10": q(.1), "median": q(.5), "p90": q(.9), "p99": q(.99), "max": v[-1], "mean": sum(v) / n}

def main():
    out, exec_id, work, src_dir, bundle, rights_json, cfg_json, gates_json, pins_json, export, assets = sys.argv[1:12]
    fx = sys.argv[sys.argv.index("--fixture-dir") + 1] if "--fixture-dir" in sys.argv else None
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, src_dir)
    from g12_common import Report
    from prep_v2 import rights_gate as RG
    R = Report("g14_materialize", exec_id, "REAL_AUDIO_PILOT", out); kind = "FIXTURE" if fx else "REAL"; rep_dir = os.path.dirname(out); T0 = time.time(); timing = {}
    phases = []; flush = []                                                    # flush: callables that persist whatever has been measured so far (also on failure)
    def snapshot(name):
        ru, rc = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
        phases.append({"phase": name, "elapsed_s": round(time.time() - T0, 1), "max_rss_kb_self": ru.ru_maxrss, "max_rss_kb_largest_child": rc.ru_maxrss, "cpu_user_s": round(ru.ru_utime + rc.ru_utime, 1), "cpu_sys_s": round(ru.ru_stime + rc.ru_stime, 1)})
        for f in list(flush):
            try: f()
            except Exception as e: print("evidence flush failed:", repr(e), flush=True)
    def tick(name, t): timing[name] = round(time.time() - t, 2); print("[time]", name, timing[name], "s", flush=True); snapshot(name)
    try:
        rights_cfg = json.loads(rights_json); RG.require_cleared(rights_cfg, "G1.4 materialisation")
        from prep_v2 import hf_meta as H, hf_strict as HS, membership as MB, shards as SH, strict_pilot as SP, manifest_jsonl as MJ, audio_policy as AP, audio_dedup as D, flac_shards as F, textnorm, keywords as KW
        from prep_v2.materialize import Materializer
        from g14 import core as C, fingerprint as FPm, pcm_v2 as PV
        import numpy as np, soundfile as sf
        P = json.loads(cfg_json); G = json.loads(gates_json); PINS = json.loads(pins_json); rights = RG.from_project_config(rights_cfg); REPO = "nhatminh/code_switch_OM"; PIN = RG.PINNED_REVISION
        if fx: PINS = {**PINS, **json.load(open(os.path.join(fx, "fixture_pins.json")))}
        pilot_pcm = json.load(open(os.path.join(fx if fx else assets, "pilot_pcm_sha256.json"))); leak = json.load(open(os.path.join(assets, "leak_audit_ids.json"))); leak_excl = [e["sample_id"] for e in leak["our_exclusions"]]
        run_root = os.path.join(work, "prep"); wav_dir = os.path.join(run_root, "wav"); os.makedirs(wav_dir, exist_ok=True); os.makedirs(export, exist_ok=True)
        if os.listdir(export): raise RuntimeError("export directory is not empty: refusing to mix runs")
        free_obs = {"work": [shutil.disk_usage(work).free], "export": [shutil.disk_usage(export).free]}
        def sample_disk(): free_obs["work"].append(shutil.disk_usage(work).free); free_obs["export"].append(shutil.disk_usage(export).free)
        def flush_resources():
            sample_disk()
            jd(os.path.join(rep_dir, "resources.json"), {"phases": phases, "timing_seconds": timing, "disk_free_start": {k: v[0] for k, v in free_obs.items()}, "disk_free_min": {k: min(v) for k, v in free_obs.items()},
                                                         "disk_peak_used_during_stage_bytes": {k: v[0] - min(v) for k, v in free_obs.items()}, "bytes_wav_now": du(wav_dir), "bytes_export_now": du(export), "disk_sampling": "after every phase and every 200 clips; not a continuous peak", "cpu_count": os.cpu_count()})
        flush.append(flush_resources)
        # ---------------------------------------------------------------- conversion self-test with THIS runtime's libraries, before any dataset request
        t = time.time(); selftest = PV.conversion_selftest(); jd(os.path.join(rep_dir, "conversion_selftest.json"), selftest)
        R.add("P.P3A0_conversion_selftest", selftest["ok"], json.dumps(selftest), kind=kind)
        if not selftest["ok"]: raise RuntimeError("the runtime's conversion differs from the defined quantisation: stopping before any dataset request")
        tick("conversion_selftest", t)
        def disk(stage):
            a, b = shutil.disk_usage(work).free, shutil.disk_usage(export).free; free_obs["work"].append(a); free_obs["export"].append(b)
            if min(a, b) < P["min_free_bytes"]: raise RuntimeError("free disk below headroom after %s: work %d export %d" % (stage, a, b))
        # ---------------------------------------------------------------- pool, layout, isolation
        t = time.time()
        rows = MJ.load_min_manifest(os.path.join(bundle, "pilot_manifest_min.jsonl"), PINS["MIN_MANIFEST_SHA256"], PINS.get("EXPECTED_MANIFEST_ROWS")); SP.assert_no_forbidden_fields(rows)
        pol = json.load(open(os.path.join(bundle, "exp1_p2_v1_policy.json"))); split_of = {r["original_sample_id"]: r["split"] for r in rows}
        exp1 = MB.apply_policy(rows, pol); counts = MB.check_counts(exp1, PINS["EXPECTED_COUNTS"]); elig = MB.select_for_materialization(exp1)
        R.add("M01.gates_and_revision_pin", all(G.values()), json.dumps(G), kind=kind)
        tab_path = os.path.join(bundle, "hf_metadata_evidence", "row_group_table.csv")
        if not fx: assert sha_file(tab_path) == PINS["RG_TABLE_SHA256"], "row group table differs from pin"
        expected_layout = {(x["unit"], int(x["row_group"])): (int(x["rows"]), int(x["audio_bytes"])) for x in csv.DictReader(open(tab_path))}
        meter = HS.ByteMeter({"metadata": P["max_metadata_bytes"], "audio": P["max_audio_bytes"]}); inner = H.LocalFileRangeOpener(fx) if fx else None
        mo, ao = HS.BudgetedOpener(meter, "metadata", inner), HS.BudgetedOpener(meter, "audio", inner); mo.UA = ao.UA = "g14-prep/1 (public dataset; no token)"
        if fx: units = sorted(os.path.relpath(os.path.join(r, f), fx) for r, _, fs in os.walk(os.path.join(fx, "data")) for f in fs if f.endswith(".parquet"))
        else:
            import urllib.request
            meter.reserve("metadata", 1 << 20); req = urllib.request.Request("https://huggingface.co/api/datasets/%s/revision/%s" % (REPO, PIN), headers={"User-Agent": mo.UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r: body = r.read((1 << 20) + 1)
            meter.add("metadata", len(body)); d = json.loads(body)
            if d["sha"] != PIN: raise RuntimeError("live Hub revision differs from the pin")
            units = sorted(s["rfilename"] for s in d.get("siblings", []) if s["rfilename"].startswith("data/train-") and s["rfilename"].endswith(".parquet"))
        io_state = {"planned": 0}
        flush.append(lambda: jd(os.path.join(rep_dir, "io.json"), HS.accounting(meter, [mo, ao], io_state["planned"])))
        src = C.PoolSource(units, lambda u: H.HttpRangeSource(H.hf_url(REPO, PIN, u), opener=mo), lambda u: H.HttpRangeSource(H.hf_url(REPO, PIN, u), opener=ao), rights, {}, set(), split_of, expected_layout, P["max_rowgroup_audio_bytes"])
        snap = sorted(({"id": r["original_sample_id"], "_row_idx": int(r["source_row_locator"].split("#")[1])} for r in rows), key=lambda r: r["_row_idx"]); mp = SH.validate_shard_mapping(units, src.read_ids, snap)
        if not mp["verified"]: raise RuntimeError("shard mapping not verified (%d issues)" % mp["n_issues"])
        drift = [(u, g) for u in units for g, (n, b) in enumerate(zip(src.report(u)["rows_per_row_group"], src.report(u)["audio_bytes_per_row_group"])) if expected_layout.get((u, g)) != (n, b)]
        ids_by_unit = {u: src._ids[u] for u in units}; comp = SP.composition_from_live_ids(ids_by_unit, split_of); clean = set(SP.clean_row_groups(comp))
        R.add("M03.layout_and_mapping", mp["verified"] and not drift and len(comp) == PINS["EXPECTED_ROW_GROUPS"] and len(clean) == PINS["EXPECTED_CLEAN_ROW_GROUPS"], "shards %d, row groups %d, clean %d, drift %d, mapping issues %d" % (len(units), len(comp), len(clean), len(drift), mp["n_issues"]), kind=kind)
        if drift or len(comp) != PINS["EXPECTED_ROW_GROUPS"] or len(clean) != PINS["EXPECTED_CLEAN_ROW_GROUPS"]: raise RuntimeError("layout differs from evidence: stopping")
        rg_of = {i: (u, g) for u, rgs in ids_by_unit.items() for g, ids in enumerate(rgs) for i in ids}
        pool = sorted((r for r in elig if rg_of[r["original_sample_id"]] in clean), key=lambda r: r["sample_id"]); pdig = C.pool_digest((r["sample_id"], r["split"]) for r in pool); bs = collections.Counter(r["split"] for r in pool)
        R.add("M02.pool_identity", counts == PINS["EXPECTED_COUNTS"] and pdig == PINS["POOL_DIGEST"] and dict(bs) == PINS["POOL_BY_SPLIT"], "pool %s digest %s" % (dict(bs), pdig[:16]), kind=kind)
        if pdig != PINS["POOL_DIGEST"]: raise RuntimeError("pool differs from the audited pool A: stopping before any audio request")
        needed = {rg_of[r["original_sample_id"]] for r in pool}; planned = sum(expected_layout[k][1] for k in needed); assert needed <= clean
        if planned != PINS["PLANNED_AUDIO_BYTES"] or planned > P["max_audio_bytes"]: raise RuntimeError("planned audio %d differs from budget %d: stopping" % (planned, PINS["PLANNED_AUDIO_BYTES"]))
        src.comp, src.allowed = comp, needed; mapping = {oid: u for oid, (u, i) in mp["mapping"].items()}
        plan = {"schema": "g14.plan/1", "samples": [{"sample_id": r["sample_id"], "original_sample_id": r["original_sample_id"], "split": r["split"], "unit": rg_of[r["original_sample_id"]][0], "row_group": rg_of[r["original_sample_id"]][1]} for r in pool],
                "row_groups_needed": sorted(list(k) for k in needed), "planned_audio_bytes": planned, "pool_digest": pdig, "by_split": dict(bs)}
        jd(os.path.join(rep_dir, "g14_plan.json"), plan); io_state["planned"] = planned
        test_all = {r["original_sample_id"] for r in rows if r["split"] == "internal_test"}
        pre = {k: len({r[k] for r in pool if r["split"] == "train" and r.get(k)} & {r[k] for r in pool if r["split"] == "validation" and r.get(k)}) for k in ("sample_id", "youtube_id", "channel_id", "group_id")}
        pre["internal_test_ids_in_pool"] = sum(r["original_sample_id"] in test_all for r in pool)
        jd(os.path.join(rep_dir, "pool_isolation.json"), pre)
        R.add("M10a.pool_split_isolation_before_audio", not any(pre.values()), json.dumps(pre), kind=kind)
        if any(pre.values()): raise RuntimeError("pool split isolation violated: stopping before any audio request")
        if meter.used["audio"] != 0: raise RuntimeError("audio bytes before the plan was written")
        tick("layout_and_plan", t)
        # ---------------------------------------------------------------- transcripts from LIVE source text (before audio: a mismatch costs no audio)
        t = time.time(); by_oid = {r["original_sample_id"]: r for r in pool}; texts = {}
        for u in sorted({k[0] for k in needed}): texts.update(src.read_text(u, {o for o in by_oid if mapping[o] == u}))
        ncfg = json.load(open(os.path.join(assets, "normalize_cfg.json")))
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=os.path.join(assets, "tokenizer", "bpe.model")); assert sha_file(os.path.join(assets, "tokenizer", "bpe.model")) == PINS["BPE_SHA256"]
        tinfo, pin_rows = {}, []
        for r in pool:
            sid = r["sample_id"]; raw = texts.get(r["original_sample_id"])
            if raw is None: continue
            n = textnorm.normalize(raw, ncfg); tn = n["normalized_text"]; kws = KW.annotate(raw, n, r["target_words"], None)["normalized_target_words"]; ids = sp.encode(tn, out_type=int)
            import re, unicodedata
            tinfo[sid] = {"raw": raw, "text": tn, "keywords": kws, "tokens": len(ids), "unk": sum(i == sp.unk_id() for i in ids), "ids": ids, "raw_nonempty": bool(raw.strip()), "norm_nonempty": bool(tn.strip()),
                          "bad_alphabet": bool(re.search(r"\d|[^\w\s]|_", tn)) or tn != tn.upper() or tn != unicodedata.normalize("NFC", tn), "number_confidence": n["normalization_confidence_category"], "number_status": n["number_normalization_status"],
                          "keywords_present": [(" %s " % w) in (" %s " % tn) for w in kws]}
            pin_rows.append(C.text_pin_row(sid, raw, tn, kws))
        tpin = C.text_pin_digest(pin_rows)
        R.add("M06.transcript_reproducibility", len(tinfo) == len(pool) and tpin == PINS["TEXT_PIN"], "%d/%d texts; digest %s" % (len(tinfo), len(pool), tpin[:16]), kind=kind)
        if tpin != PINS["TEXT_PIN"] or len(tinfo) != len(pool): raise RuntimeError("live transcripts do not reproduce the audited values: stopping before any audio request")
        jd(os.path.join(rep_dir, "transcript_stats.json"), {"samples": len(tinfo), "pin": tpin, "tokens_total": sum(v["tokens"] for v in tinfo.values()), "unk_tokens": sum(v["unk"] for v in tinfo.values()), "empty": sum(not (v["raw_nonempty"] and v["norm_nonempty"]) for v in tinfo.values()),
                                                                "bad_alphabet": sum(v["bad_alphabet"] for v in tinfo.values()), "keyword_occurrences": sum(len(v["keywords"]) for v in tinfo.values()), "keyword_occurrences_present_in_text": sum(sum(v["keywords_present"]) for v in tinfo.values()), "token_count": dist([v["tokens"] for v in tinfo.values()])})
        tick("transcripts", t)
        # ---------------------------------------------------------------- materialise + PCM24/PCM16 measurements on the source bytes
        t = time.time(); from lhotse import Fbank, FbankConfig
        ex = Fbank(FbankConfig(num_mel_bins=80)); extract = lambda v: ex.extract(v, 16000)
        sub_by_rg = collections.defaultdict(list)
        for r in pool: sub_by_rg[rg_of[r["original_sample_id"]]].append(r["sample_id"])
        fb_ids = set(C.fbank_subset(sub_by_rg, 4)); pcm, fb_pairs, conv_rows = {}, {}, {}
        sid_of = {r["original_sample_id"]: r["sample_id"] for r in pool}
        def tap(oid, b):
            s = sid_of[oid]
            try:
                pcm[s] = C.pcm16_metrics(b); conv_rows[s] = PV.check_clip(b)
                if s in fb_ids: fb_pairs[s] = (C.source_float(b)[0], C.to_canonical_pcm16(b))
            except Exception as e: pcm.setdefault(s, {"error": "%s: %s" % (type(e).__name__, str(e)[:160])})
            if len(pcm) % 200 == 0: sample_disk()
        src.tap = tap
        split_by = {r["sample_id"]: r["split"] for r in pool}
        def flush_per_clip():
            jl(os.path.join(rep_dir, "pcm16_per_clip.jsonl"), [{"sample_id": s, "split": split_by[s], "metrics": {k: pcm.get(s, {}).get(k) for k in ("source_sha256", "pcm16_sha256", "max_abs_err_lsb16", "mean_err_lsb16", "rms_err_lsb16", "snr_db", "low8_nonzero_fraction", "error")}, "conversion": conv_rows.get(s)} for s in sorted(pcm)])
        flush.append(flush_per_clip)
        acfg = dict(json.load(open(os.path.join(bundle, "prep_v2.json")))["audio"]); acfg["min_free_gb"] = P["min_free_bytes"] / 1e9
        by_id = {r["sample_id"]: r for r in pool}
        m = Materializer(pool, src, wav_dir, acfg, mapping=mapping, rights=rights); summ = m.run(); led = m.ledger.state; src.tap = None; disk("materialize")
        st = collections.Counter(v["status"] for v in led.values())
        R.add("M07.every_sample_has_one_terminal_ledger_row", set(led) == {r["sample_id"] for r in pool} and all(v["status"] in ("VALID", "WARNING", "FAILED") for v in led.values()) and sum(st.values()) == len(pool), "status %s; unit errors %s" % (dict(st), summ.get("unit_errors")), kind=kind)
        failed = st.get("FAILED", 0); R.add("Q1.failed_fraction_within_bound", failed <= 0.005 * len(pool), "%d failed of %d" % (failed, len(pool)), kind=kind)
        if failed > 0.005 * len(pool): raise RuntimeError("too many failed clips (%d): stopping" % failed)
        ok = sorted(s for s, v in led.items() if v["status"] in ("VALID", "WARNING"))
        pm_bad = [s for s in ok if "error" in pcm.get(s, {"error": "missing"}) or pcm[s].get("pcm16_sha256") != led[s]["pcm_sha256"]]
        R.add("P0.measurements_describe_the_stored_audio", not pm_bad, "%d clips lack a measurement whose PCM16 hash equals the ledger" % len(pm_bad), kind=kind)
        pp = [s for s in pilot_pcm if s in led]; mism = [s for s in pp if led[s].get("pcm_sha256") != pilot_pcm[s]]
        R.add("M08.pilot_pcm_reproduced", len(pp) == len(pilot_pcm) and not mism, "%d/%d pilot samples compared, %d differ" % (len(pp), len(pilot_pcm), len(mism)), kind=kind)
        # transport and isolation are final here: no dataset request happens after materialisation
        io_rep = HS.accounting(meter, [mo, ao], planned); audio_reads = {tuple(k) for k in src.rg_reads}
        R.add("M05.range_transport_and_caps", io_rep["all_206"] and io_rep["audio_bytes_received_application_layer"] <= P["max_audio_bytes"] and io_rep["metadata_bytes_received_application_layer"] <= P["max_metadata_bytes"], json.dumps({k: io_rep[k] for k in ("audio_bytes_received_application_layer", "metadata_bytes_received_application_layer", "requests_audio", "all_206")}), kind=kind)
        iso_detail = {"row_groups_read_for_audio": sorted(list(k) for k in audio_reads), "row_groups_needed": len(needed), "reader_level_checks": src.isolation_checks, "non_train_validation_rows_in_read_row_groups": sum(split_of.get(i) not in ("train", "validation") for u, g in audio_reads for i in ids_by_unit[u][g])}
        jd(os.path.join(rep_dir, "read_isolation.json"), iso_detail)
        R.add("M04.strict_isolation_every_read_clean", bool(audio_reads) and audio_reads <= clean and audio_reads <= needed and iso_detail["non_train_validation_rows_in_read_row_groups"] == 0 and src.isolation_checks >= len(audio_reads),
              "%d row groups read for audio, %d reader-level checks; non train/validation rows in them: %d" % (len(audio_reads), src.isolation_checks, iso_detail["non_train_validation_rows_in_read_row_groups"]), kind=kind)
        effects = {s: AP.classify(led[s], acfg) for s in led}
        qa = {"ledger_status": dict(st), "policy_effects": dict(collections.Counter(v["effect"] for v in effects.values())), "flags": dict(collections.Counter(f for v in effects.values() for f in v["flags"])), "reasons": dict(collections.Counter(r for v in effects.values() for r in v["reasons"])),
              "duration_sec": dist([led[s]["duration_sec"] for s in ok]), "rms_dbfs": dist([led[s]["rms_dbfs"] for s in ok]), "silence_fraction": dist([led[s]["silence_fraction"] for s in ok]), "clipping_fraction": dist([led[s]["clipping_fraction"] for s in ok]),
              "silence_fraction_over_0_5": sum(led[s]["silence_fraction"] > 0.5 for s in ok), "abs_duration_minus_metadata_sec": dist([abs(led[s]["duration_sec"] - by_id[s]["duration_sec"]) for s in ok]),
              "tokens_per_second": dist([tinfo[s]["tokens"] / led[s]["duration_sec"] for s in ok]), "source_formats": dict(collections.Counter("%s/%s/%s/%sch" % (led[s]["source_format"], led[s]["source_subtype"], led[s]["converted"]["source_sample_rate"], led[s]["converted"]["source_channels"]) for s in ok))}
        counts_now = {"pool": len(pool), "ledger_status": dict(st), "materialised_by_split": dict(collections.Counter(split_by[s] for s in ok)), "materialised_seconds": round(sum(led[s]["duration_sec"] for s in ok), 2), "unit_errors": summ.get("unit_errors")}
        jd(os.path.join(rep_dir, "audio_qa.json"), qa); jd(os.path.join(rep_dir, "materialization_counts.json"), counts_now)
        tick("materialize", t)
        # ---------------------------------------------------------------- PCM16 decision
        t = time.time(); meas = {s: pcm[s] for s in ok if s not in pm_bad}; gates = C.pcm16_gates(meas)                  # P1, P2 (unchanged); its v1 P3 entry is kept as a diagnostic only
        conv = {s: conv_rows[s] for s in meas if s in conv_rows}; v2g = PV.gates(conv); covered = set(conv) == set(ok) and not pm_bad
        floor = C.quantisation_floor(extract); fbres = C.fbank_diff(extract, [(s, *fb_pairs[s]) for s in sorted(fb_pairs) if s in meas], floor); fb_pairs.clear()
        for k in ("P1_error_bound", "P2_sample_count"): R.add("P." + k, gates[k]["ok"] and covered, json.dumps(gates[k]), kind=kind)
        for k in ("P3A_bit_exact_quantisation", "P3B_rail_occupancy"): R.add("P." + k, v2g[k]["ok"] and covered, json.dumps(v2g[k]), kind=kind)
        R.add("P.P4_fbank_above_quantisation_floor", fbres["P4_ok"], json.dumps({k: fbres[k] for k in ("clips", "bins_above_floor", "fraction_bins_below_floor_plus_10db")}), kind=kind)
        pcm_adopted = bool(selftest["ok"] and covered and gates["P1_error_bound"]["ok"] and gates["P2_sample_count"]["ok"] and v2g["P3A_bit_exact_quantisation"]["ok"] and v2g["P3B_rail_occupancy"]["ok"] and fbres["P4_ok"])
        pcm_report = {"criteria": "g14.acceptance_criteria/2 (post-hoc correction of v1 P3)", "conversion": "y = floor(v/256) of the signed 24-bit source sample (libsndfile path with SFC_SET_CLIPPING); LOSSY", "adopted": pcm_adopted,
                      "gates": {"P1_error_bound": gates["P1_error_bound"], "P2_sample_count": gates["P2_sample_count"], "P3A_bit_exact_quantisation": v2g["P3A_bit_exact_quantisation"], "P3B_rail_occupancy": v2g["P3B_rail_occupancy"]},
                      "occupancy": v2g["occupancy"], "clips_with_source_rail": v2g["clips_with_source_rail"], "clips_with_induced_rail": v2g["clips_with_induced_rail"], "v1_P3_diagnostic_not_a_gate": v2g["v1_P3_diagnostic_not_a_gate"],
                      "fbank": fbres, "clips_measured": len(meas), "source_subtypes": dict(collections.Counter(v["source_subtype"] for v in meas.values())),
                      **{k: dist([v.get(k) for v in meas.values()]) for k in ("max_abs_err_lsb16", "mean_err_lsb16", "rms_err_lsb16", "snr_db", "low8_nonzero_fraction")},
                      "clipping_before_after": {k: sum(v.get(k, 0) for v in meas.values()) for k in ("source_near_full_scale", "pcm16_full_scale", "source_over_clip_threshold", "pcm16_over_clip_threshold")}}
        jd(os.path.join(rep_dir, "pcm16_report.json"), pcm_report); tick("pcm16_decision", t)
        # ---------------------------------------------------------------- duplicates
        t = time.time(); by = {r["sample_id"]: r for r in pool}; eg = D.exact_duplicate_groups(led); ed = D.resolve(by, eg)
        paths = [(s, os.path.join(wav_dir, led[s]["wav_rel"])) for s in ok]
        with ProcessPoolExecutor(max_workers=P["fingerprint_workers"]) as pool_ex: fps = dict(pool_ex.map(_fp_one, paths, chunksize=32))
        tick("fingerprints", t); t = time.time(); matches, mstats = FPm.find_matches(fps); mset = {(x["a"], x["b"]) for x in matches}
        def seg(s):
            v, a, b = s.rsplit("_", 2); return v, int(a) / 1000.0, int(b) / 1000.0
        def ov_sec(a, b):
            va, a0, a1 = seg(a); vb, b0, b1 = seg(b); return max(0.0, min(a1, b1) - max(a0, b0)) if va == vb else 0.0
        byvid = collections.defaultdict(list)
        for s in ok: byvid[seg(s)[0]].append(s)
        natural = [(a, b) for v in byvid.values() for i, a in enumerate(sorted(v)) for b in sorted(v)[i + 1:] if ov_sec(a, b) >= 4.0]
        sample = sorted(ok, key=C.sha_text)[:P["validation_clips"]]; pert = {}
        originals = {s: sf.read(os.path.join(wav_dir, led[s]["wav_rel"]), dtype="int16")[0] for s in sample}
        for name in ("gain_-6dB", "noise_snr_20dB", "leading_crop_1s", "roundtrip_8kHz"):
            mix = {("O|" + s): fps[s] for s in sample}
            for i, s in enumerate(sample): mix["P|" + s] = FPm.fingerprint(FPm.perturbations(originals[s], seed=i)[name])
            mm, _ = FPm.find_matches(mix); got = {(x["a"], x["b"]) for x in mm}
            long_enough = [s for s in sample if len(mix["P|" + s][0]) >= FPm.BLOCK]
            pert[name] = {"eligible": len(long_enough), "detected": sum(("O|" + s, "P|" + s) in got for s in long_enough), "other_matches_among_unrelated": sum(1 for a, b in got if a[2:] != b[2:] and ov_sec(a[2:], b[2:]) == 0.0)}
        rng = np.random.default_rng(0); neg = []
        while len(neg) < P["negative_pairs"] and len(ok) > 1:
            a, b = (ok[int(i)] for i in rng.integers(0, len(ok), 2))
            if by[a].get("channel_id") == by[b].get("channel_id"): continue
            ber, _ = FPm.block_ber(*fps[a], *fps[b], 0)
            if ber is not None: neg.append(ber)
        cat = collections.Counter()
        for x in matches:
            a, b = x["a"], x["b"]; x["same_video"] = seg(a)[0] == seg(b)[0]; x["time_overlap_sec"] = round(ov_sec(a, b), 3); x["cross_split"] = by[a]["split"] != by[b]["split"]
            cat["same_video_time_overlap" if x["time_overlap_sec"] > 0 else "same_video_no_time_overlap" if x["same_video"] else "different_video"] += 1; cat["cross_split"] += x["cross_split"]
        dup = {"exact": {"groups": len(eg), "decisions": dict(collections.Counter(v["decision"] for v in ed.values())), "rows": ed},
               "near": {"method": "Haitsma-Kalker sub-fingerprint, block BER < 0.35", "parameters": {"min_hits": FPm.MIN_HITS, "max_bucket": FPm.MAX_BUCKET, "block": FPm.BLOCK, "min_valid_fraction": FPm.MIN_VALID},
                        "search_stats": mstats, "matched_pairs": len(matches), "categories": dict(cat), "matches": matches,
                        "validation": {"perturbations": pert, "natural_same_video_overlap_ge_4s": {"pairs": len(natural), "detected": sum((a, b) in mset or (b, a) in mset for a, b in natural)},
                                       "random_unrelated_pairs_aligned_at_offset_0": {"n": len(neg), "ber": dist(neg), "below_threshold": sum(v < FPm.THRESHOLD for v in neg)}}}}
        jd(os.path.join(rep_dir, "duplicates_report.json"), dup); del fps, originals; tick("duplicate_search_and_validation", t)
        # ---------------------------------------------------------------- export decisions
        why = C.decide(pool, led, effects, tinfo, ed, [(x["a"], x["b"]) for x in matches], leak_excl)
        inc = {sp_: sorted(s for s, v in why.items() if not v and by[s]["split"] == sp_) for sp_ in ("train", "validation")}; excl = sorted(s for s, v in why.items() if v)
        if not pcm_adopted: raise RuntimeError("PCM16 NOT ADOPTED by the frozen decision rule: the export is not produced")
        # ---------------------------------------------------------------- shards
        t = time.time(); flacs, lossless = {}, 0
        for s in ok:
            x, sr_ = sf.read(os.path.join(wav_dir, led[s]["wav_rel"]), dtype="int16"); b, h = F.encode_flac(x, sr_); lossless += bool(F.verify_lossless(b, h) and h == led[s]["pcm_sha256"]); flacs[s] = (b, h, len(x) / sr_, len(x))
        store = os.path.join(run_root, "store"); fp = C.sha_text(pdig + PIN); where, index, deep_ok = {}, {}, 0
        groups = {"train": inc["train"], "validation": inc["validation"], "excluded": [s for s in excl if s in flacs]}
        for g, ids in groups.items():
            if not ids: continue
            pl = F.plan_shards([(s, len(flacs[s][0]), by[s]["group_id"]) for s in ids], P["shard_max_bytes"], P["shard_max_members"])
            for name, members in sorted(pl["shards"].items()):
                full = "%s_%s" % (g, name); side = F.write_shard(store, full, {s: flacs[s][:3] for s in members}, fp)
                good = F.verify_shard(store, full, fp)[0]; zp, jp = F.shard_paths(store, full); dst = os.path.join(export, full + ".flacshard"); shutil.copyfile(zp, dst); shutil.copyfile(jp, os.path.join(export, full + ".shard.json"))
                deep_ok += bool(good and sha_file(dst) == side["zip_sha256"]); index[full] = {"group": g, "members": len(members), "bytes": side["zip_bytes"], "sha256": side["zip_sha256"], "file": full + ".flacshard"}
                for s in members: where[s] = full
            disk("shards_" + g)
        R.add("M09.flac_lossless_and_shards_verify", lossless == len(ok) and deep_ok == len(index) and set(where) == set(flacs), "%d/%d lossless vs ledger PCM; %d/%d shards verified after copy" % (lossless, len(ok), deep_ok, len(index)), kind=kind)
        tick("flac_and_shards", t)
        def mrow(s):
            r, v, ti = by[s], led[s], tinfo[s]
            return {"sample_id": s, "original_sample_id": r["original_sample_id"], "split": r["split"], "shard": where.get(s), "member": (s + ".flac") if s in where else None, "num_samples": flacs[s][3] if s in flacs else None,
                    "duration_sec": round(flacs[s][3] / 16000, 5) if s in flacs else None, "sampling_rate": 16000, "flac_sha256": hashlib.sha256(flacs[s][0]).hexdigest() if s in flacs else None, "pcm16_sha256": v.get("pcm_sha256"),
                    "source_audio_sha256": pcm.get(s, {}).get("source_sha256"), "wav_sha256": v.get("sha256"), "text": ti["text"], "raw_text": ti["raw"], "normalized_target_words": ti["keywords"], "target_words": r["target_words"],
                    "keyword_present_in_text": ti["keywords_present"], "num_tokens": ti["tokens"], "youtube_id": r["youtube_id"], "channel_id": r.get("channel_id"), "group_id": r["group_id"], "label_source": r.get("label_source"),
                    "overlap_class": r.get("overlap_class"), "keyword_confidence": r.get("keyword_annotation_confidence_category"), "audio_status": v["status"], "audio_flags": effects[s]["flags"], "exclusion_reasons": why[s]}
        for g, name in (("train", "train_manifest.jsonl"), ("validation", "validation_manifest.jsonl")): jl(os.path.join(export, name), [mrow(s) for s in inc[g]])
        jl(os.path.join(export, "excluded_manifest.jsonl"), [mrow(s) for s in excl])
        jl(os.path.join(export, "sample_ledger.jsonl"), [{**led[s], "pcm16_conversion": pcm.get(s)} for s in sorted(led)])
        jd(os.path.join(export, "shard_index.json"), index)
        # split isolation of the export
        inter = {}
        for key in ("sample_id", "youtube_id", "channel_id", "group_id"):
            a, b = ({by[s][key] for s in inc[g] if by[s].get(key)} for g in ("train", "validation")); inter[key] = len(a & b)
        test_ids = {r["original_sample_id"] for r in rows if r["split"] == "internal_test"}
        n_test = sum(by[s]["original_sample_id"] in test_ids for s in flacs)
        R.add("M10.export_split_isolation", not any(inter.values()) and n_test == 0, "intersections %s; internal_test ids in export %d" % (inter, n_test), kind=kind)
        final = {s: by[s]["split"] for g in inc for s in inc[g]}
        cross_near = [x for x in matches if x["a"] in final and x["b"] in final and final[x["a"]] != final[x["b"]]]
        cross_exact = [h for h, ids in eg.items() if len({final[i] for i in ids if i in final}) > 1]
        R.add("M11.leak_and_duplicate_rules_applied", not cross_near and not cross_exact and not (set(leak_excl) & set(final)), "cross-split near %d, exact %d, leak ids left %d" % (len(cross_near), len(cross_exact), len(set(leak_excl) & set(final))), kind=kind)
        R.add("Q2.frozen_audio_policy_applied", all(effects[s]["effect"] == "OK" for s in final), "REVIEW/EXCLUDE clips are not in train/validation manifests", kind=kind)
        exp_rows = [mrow(s) for g in inc for s in inc[g]]
        R.add("T1.no_empty_transcript", all(r["text"].strip() and r["raw_text"].strip() for r in exp_rows), "%d exported rows" % len(exp_rows), kind=kind)
        R.add("T2.normalised_alphabet", not any(tinfo[r["sample_id"]]["bad_alphabet"] for r in exp_rows), "", kind=kind)
        R.add("T3.no_unk", not any(tinfo[r["sample_id"]]["unk"] for r in exp_rows), "", kind=kind)
        R.add("T4.no_unresolved_numbers", not any(tinfo[r["sample_id"]]["number_confidence"] in ("MEDIUM", "REVIEW_REQUIRED") for r in exp_rows), "", kind=kind)
        # ---------------------------------------------------------------- native loader on the export (real audio, real text)
        t = time.time()
        from g14 import loader as L
        view = L.make_view(export, os.path.join(work, "view"))
        man = {g: [mrow(s) for s in inc[g]] for g in ("train", "validation")}
        loaders = {}
        for g in ("train", "validation"):
            loaders[g + "_workers2_full"] = L.epoch(view, man[g], os.path.join(run_root, "cache_m2"), P["cache_bytes"], 2, P["loader_max_duration"], P["seed"], sp, extract_check=True)
        first = sorted({r["shard"] for r in man["train"]})[:2]
        loaders["train_workers0_subset"] = L.epoch(view, [r for r in man["train"] if r["shard"] in first], os.path.join(run_root, "cache_m0"), P["cache_bytes"], 0, P["loader_max_duration"], P["seed"], sp, extract_check=True)
        R.add("C1.native_lhotse_cutsets", all(v["num_samples_mismatch"] == 0 and v["cuts"] == v["expected"] for v in loaders.values()), json.dumps({k: [v["cuts"], v["expected"]] for k, v in loaders.items()}), kind=kind)
        R.add("C2.sampler_covers_each_cut_once", all(v["coverage_each_sample_once"] for v in loaders.values()), "", kind=kind)
        R.add("C3.fbank_finite_and_consistent", all(v["nonfinite_batches"] == 0 and v["frame_mismatch"] == 0 for v in loaders.values()), "", kind=kind)
        R.add("C4.targets_valid_and_not_longer_than_encoder_output", all(v["bad_token_ids"] == 0 and v["target_longer_than_encoder"] == 0 for v in loaders.values()), "", kind=kind)
        det = L.determinism_and_resume(man["train"], P["loader_max_duration"], P["seed"])
        R.add("C5.deterministic_and_resumable_sampler", det["same_seed_identical"] and det["resume_identical"] and det["coverage_each_sample_once"], json.dumps(det), kind=kind)
        inval = L.invalid_samples(os.path.join(work, "invalid"))
        R.add("C6.invalid_samples_raise", all(inval.values()), json.dumps(inval), kind=kind)
        tick("loader", t); disk("loader")
        # ---------------------------------------------------------------- reports inside the export
        def hours(ids): return sum(flacs[s][3] for s in ids if s in flacs) / 16000 / 3600
        stats = {"before_filtering": {sp_: {"samples": sum(r["split"] == sp_ for r in pool), "hours_metadata": sum(r["duration_sec"] for r in pool if r["split"] == sp_) / 3600} for sp_ in ("train", "validation")},
                 "materialised": {sp_: {"samples": sum(by[s]["split"] == sp_ for s in ok), "hours": hours([s for s in ok if by[s]["split"] == sp_])} for sp_ in ("train", "validation")},
                 "exported": {sp_: {"samples": len(inc[sp_]), "hours": hours(inc[sp_]), "tokens": sum(tinfo[s]["tokens"] for s in inc[sp_]), "keyword_occurrences": sum(len(tinfo[s]["keywords"]) for s in inc[sp_]),
                                    "keyword_occurrences_present_in_text": sum(sum(tinfo[s]["keywords_present"]) for s in inc[sp_]), "keyword_types": len({w for s in inc[sp_] for w in tinfo[s]["keywords"]})} for sp_ in ("train", "validation")},
                 "excluded": {"samples": len(excl), "by_reason": dict(collections.Counter(r for s in excl for r in why[s])), "by_split": dict(collections.Counter(by[s]["split"] for s in excl))}}
        quality = {"statistics": stats, "audio_qa": qa, "loader": loaders, "determinism": det, "invalid_samples": inval, "text": {"tokens": dist([tinfo[s]["tokens"] for s in ok]), "pin": tpin}}
        jd(os.path.join(export, "quality_report.json"), {**quality, "pcm16": pcm_report, "duplicates": {k: (v if k != "near" else {a: b for a, b in v.items() if a != "matches"}) for k, v in dup.items() if k == "near"}, "exact_duplicates": {k: v for k, v in dup["exact"].items() if k != "rows"}, "human_qa": "NOT_DONE"})
        jd(os.path.join(export, "decontamination_report.json"), {"identifier_audit": {k: v for k, v in leak.items()}, "applied_exclusions": sorted(set(leak_excl) & set(by)), "audio_hash_audit": "PENDING_LOCAL_POST_RUN (uses source_audio_sha256 / wav_sha256 / flac_sha256 of the manifests)", "canonical_pcm_hash_audit": "NOT_ASSESSABLE: no benchmark PCM hashes"})
        jd(os.path.join(export, "duplicates_report.json"), dup)
        jd(os.path.join(export, "processing_config.json"), {"g14": P, "audio_cfg": acfg, "normalize": ncfg, "tokenizer_bpe_sha256": PINS["BPE_SHA256"], "conversion": pcm_report["conversion"]})
        jd(os.path.join(export, "provenance.json"), {"dataset": REPO, "source_revision": PIN, "pool": "A = eligible train/validation rows in clean row groups (zero internal_test rows)", "pool_digest": pdig, "text_pin_sha256": tpin, "membership_policy": "exp1-p2-v1",
                                                      "exec_id": exec_id, "rights": "USER_ATTESTATION (no public dataset licence); private storage only; no redistribution", "status": "PREPARED_PENDING_HUMAN_QA (not TRAINING_DATA_READY)"})
        allowed = (".flacshard", ".shard.json", ".jsonl", ".json")
        files = sorted(os.listdir(export)); bad_files = [f for f in files if not f.endswith(allowed) or os.path.isdir(os.path.join(export, f))]
        with open(os.path.join(export, "SHA256SUMS"), "w") as f: f.write("".join("%s  %s\n" % (sha_file(os.path.join(export, n)), n) for n in files))
        manhash = all(json.load(open(os.path.join(export, v["file"].replace(".flacshard", ".shard.json"))))["members"][r["sample_id"]]["pcm_sha256"] == r["pcm16_sha256"] == led[r["sample_id"]]["pcm_sha256"] for r in exp_rows for v in [index[r["shard"]]]) if len(exp_rows) <= 2000 else None
        if manhash is None:
            sides = {n: json.load(open(os.path.join(export, n + ".shard.json")))["members"] for n in index}
            manhash = all(sides[r["shard"]][r["sample_id"]]["pcm_sha256"] == r["pcm16_sha256"] == led[r["sample_id"]]["pcm_sha256"] and sides[r["shard"]][r["sample_id"]]["sha256"] == r["flac_sha256"] for r in exp_rows)
        R.add("M09b.manifest_hashes_equal_ledger_and_shards", manhash, "%d exported rows" % len(exp_rows), kind=kind)
        R.add("M12a.export_holds_only_allowed_files", not bad_files and not any(f.lower().endswith((".wav", ".parquet", ".zip", ".gz")) for f in files), "%d files; disallowed %s" % (len(files), bad_files[:5]), kind=kind)
        low = min(min(v) for v in free_obs.values()); R.add("M13.storage_headroom_held", low >= P["min_free_bytes"], "minimum free %d B" % low, kind=kind)
        ru, rc = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
        resources = {"stage_seconds": round(time.time() - T0, 1), "timing_seconds": timing, "max_rss_kb_self": ru.ru_maxrss, "max_rss_kb_largest_child": rc.ru_maxrss, "cpu_user_s": round(ru.ru_utime + rc.ru_utime, 1), "cpu_sys_s": round(ru.ru_stime + rc.ru_stime, 1), "cpu_count": os.cpu_count(),
                     "disk_free_min_work": min(free_obs["work"]), "disk_free_min_export": min(free_obs["export"]), "disk_free_start_work": free_obs["work"][0], "bytes_wav_transient": du(wav_dir), "bytes_export": du(export), "bytes_shards": sum(v["bytes"] for v in index.values()), "shards": len(index), "export_files": len(files) + 1,
                     "materialize_unit_errors": summ.get("unit_errors")}
        jd(os.path.join(rep_dir, "export_statistics.json"), stats)
        # evidence copies (no transcript text, no audio)
        jd(os.path.join(rep_dir, "g14_summary.json"), {"statistics": stats, "audio_qa": qa, "loader": loaders, "determinism": det, "invalid_samples": inval, "io": io_rep, "resources": resources, "export": {"files": len(files) + 1, "SHA256SUMS_sha256": sha_file(os.path.join(export, "SHA256SUMS")), "pool_digest": pdig, "text_pin_sha256": tpin}})
        shutil.copyfile(os.path.join(export, "SHA256SUMS"), os.path.join(rep_dir, "export_SHA256SUMS.txt"))
        R.extra["pool"] = dict(bs)
    except BaseException as e:
        import traceback; R.add("X.stage_exception", False, "EXCEPTION %s: %s | %s" % (type(e).__name__, str(e)[:400], traceback.format_exc()[-900:]), kind=kind)
    snapshot("end")                                                             # flushes every piece of evidence once more, after success or failure
    R.finalize()

if __name__ == "__main__":
    main()
    # The report and all evidence are on disk. Skip interpreter teardown: native thread pools (pyarrow) combined with forked workers can deadlock in library destructors at exit (observed on macOS in an older stage's test),
    # which would burn the stage timeout after a finished run.
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
