"""Metadata/text stages of Dataset Preparation v2 (stage-by-stage, config-hashed, resumable, deterministic).

  verify -> metadata -> normalize -> keywords -> quality -> split -> manifest

Each stage reads the previous stage's `records.jsonl.gz`, writes `stages/<stage>/records.jsonl.gz` + `stage_meta.json`
(config hash, input/output sha256, counts). A stage is skipped when its inputs, config and code version are unchanged unless --force.
Raw inputs (snapshot, tokenizer) are read-only. Data files contain no timestamps (determinism); timing lives in run.log only."""
import argparse, collections, hashlib, json, math, os, sys, time
from . import PIPELINE_VERSION, NORMALIZATION_VERSION, KEYWORD_ANNOTATION_VERSION, SPLIT_VERSION, MANIFEST_SCHEMA_VERSION
from .util import *
from . import ids as idm, textnorm, keywords as kw, quality as ql, splitting as sp, schema as sc
from .tokenizer_check import TokenizerCheck

STAGES = ["verify", "metadata", "normalize", "keywords", "quality", "split", "manifest"]

class Ctx:
    def __init__(self, repo_root, cfg_path, out_override=None):
        self.repo = repo_root
        self.cfg_path = cfg_path
        self.cfg = read_json(cfg_path)
        self.out = os.path.join(repo_root, out_override or self.cfg["output_root"])
        self.log = get_logger("prep_v2", os.path.join(self.out, "run.log"))
        self._tok = None
    def p(self, rel): return os.path.join(self.repo, rel)
    def stage_dir(self, s):
        d = os.path.join(self.out, "stages", s); os.makedirs(d, exist_ok=True); return d
    def tok(self):
        if self._tok is None:
            i, e = self.cfg["inputs"], self.cfg["expected"]["tokenizer"]
            self._tok = TokenizerCheck(self.p(i["tokenizer_dir"]), e, {"bpe": i["tokenizer_bpe_model_sha256"], "tokens": i["tokenizer_tokens_txt_sha256"]})
        return self._tok

_SECTION_ORDER = ["metadata_validate", "normalize", "keywords", "quality", "split", "manifest"]
_STAGE_SECTION = {"verify": None, "metadata": "metadata_validate", "normalize": "normalize", "keywords": "keywords", "quality": "quality", "split": "split", "manifest": "manifest"}

def _cfg_hash(ctx, name):
    """Hash of this stage's config section AND every upstream section (a change anywhere upstream invalidates downstream stages)."""
    sec = _STAGE_SECTION[name]
    upto = _SECTION_ORDER[: _SECTION_ORDER.index(sec) + 1] if sec else []
    return sha256_obj({"stages": {k: ctx.cfg["stages"].get(k, {}) for k in upto}, "dataset": ctx.cfg["dataset"], "seed": ctx.cfg["seed"], "v": PIPELINE_VERSION})

def _run_stage(ctx, name, input_files, fn, force=False):
    d = ctx.stage_dir(name)
    meta_p = os.path.join(d, "stage_meta.json")
    in_hash = {os.path.relpath(f, ctx.out) if f.startswith(ctx.out) else f: sha256_file(f) for f in input_files}
    ch = _cfg_hash(ctx, name)
    if not force and os.path.exists(meta_p):
        m = read_json(meta_p)
        outs = m.get("outputs", {})
        if (m.get("config_hash") == ch and m.get("inputs") == in_hash and m.get("pipeline_version") == PIPELINE_VERSION and outs
                and all(os.path.exists(os.path.join(d, k)) and sha256_file(os.path.join(d, k)) == v for k, v in outs.items())):
            ctx.log.info("stage %s: up-to-date, skipped", name); return m
    t0 = time.time(); ctx.log.info("stage %s: start", name)
    counts = fn(d) or {}
    outs = {fn_: sha256_file(os.path.join(d, fn_)) for fn_ in sorted(os.listdir(d)) if fn_ != "stage_meta.json" and os.path.isfile(os.path.join(d, fn_))}
    meta = {"stage": name, "pipeline_version": PIPELINE_VERSION, "config_hash": ch, "inputs": in_hash, "outputs": outs, "counts": counts}
    write_json(meta_p, meta)
    ctx.log.info("stage %s: done in %.1fs %s", name, time.time() - t0, json.dumps(counts, ensure_ascii=False)[:300])
    return meta

# ---------------------------------------------------------------- verify
def stage_verify(ctx, force=False):
    cfg = ctx.cfg; inp = cfg["inputs"]; exp = cfg["expected"]
    snap_p = ctx.p(inp["snapshot_path"])
    def fn(d):
        checks = {}
        def chk(k, ok, detail=""): checks[k] = {"pass": bool(ok), "detail": str(detail)}
        rev = cfg["dataset"]["revision_full"]
        chk("revision_is_full_40_hex", len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), rev)
        chk("revision_has_audited_prefix", rev.startswith(cfg["dataset"]["revision_prefix_audited"]), cfg["dataset"]["revision_prefix_audited"])
        sha = sha256_file(snap_p)
        chk("snapshot_sha256_matches_config", sha == inp["snapshot_sha256"], sha)
        man = read_json(ctx.p(inp["snapshot_manifest_path"]))
        chk("snapshot_manifest_sha_matches", man.get("snapshot_sha256") == sha, man.get("snapshot_sha256"))
        chk("snapshot_manifest_revision_matches", man.get("hub_sha_expected") == rev, man.get("hub_sha_expected"))
        chk("snapshot_has_no_audio", man.get("audio_included") is False)
        rows = read_jsonl_gz(snap_p)
        chk("record_count", len(rows) == exp["records"], len(rows))
        chk("official_id_unique", len({r["id"] for r in rows}) == len(rows))
        chk("row_index_contiguous", [r["_row_idx"] for r in rows] == list(range(len(rows))))
        hrs = sum(r["duration"] for r in rows) / 3600
        chk("hours_approx", abs(hrs - exp["hours_approx"]) <= exp["hours_tolerance"], round(hrs, 3))
        chk("videos", len({r["youtube_id"] for r in rows}) == exp["videos"], len({r["youtube_id"] for r in rows}))
        vmap, _ = _video_channel(rows)
        chk("channels_nonempty(video-level modal name)", len(set(vmap.values())) == exp["channels_nonempty"], len(set(vmap.values())))
        chk("single_source_split(card-declared train)", exp["source_splits"] == ["train"])
        tc = ctx.tok().verify_artifacts()
        chk("tokenizer_artifacts_pinned", tc.get("bpe_model_sha256_matches") and tc.get("tokens_txt_sha256_matches") and tc.get("tokens_txt_matches_model") and tc.get("ids_match_expected"), tc)
        chk("license_status_recorded", cfg["dataset"]["license_status"] == "LICENSE_UNRESOLVED", cfg["dataset"]["license_status"])
        raw_names = len({r["channel"] for r in rows if r.get("channel")})
        report = {"distinct_raw_channel_names": raw_names, "all_pass": all(c["pass"] for c in checks.values()), "hours": round(hrs, 4), "checks": checks, "revision": rev, "license_status": cfg["dataset"]["license_status"]}
        write_json(os.path.join(d, "verify.json"), report)
        if not report["all_pass"]:
            raise SystemExit("snapshot verification failed: " + ", ".join(k for k, v in checks.items() if not v["pass"]))
        return {"records": len(rows), "all_pass": True}
    return _run_stage(ctx, "verify", [snap_p, ctx.p(inp["snapshot_manifest_path"])], fn, force)

def _video_channel(rows):
    """video -> modal non-empty channel name (ties -> first seen in dataset order; reproduces the audited 3,072), and video -> all names."""
    c = collections.defaultdict(collections.Counter)
    for r in rows:
        if r.get("channel"):
            c[r["youtube_id"]][r["channel"]] += 1          # Counter keeps first-seen order for ties
    vmap = {v: cc.most_common(1)[0][0] for v, cc in c.items()}
    return vmap, {v: sorted(cc) for v, cc in c.items()}

# ---------------------------------------------------------------- metadata
def stage_metadata(ctx, force=False):
    snap_p = ctx.p(ctx.cfg["inputs"]["snapshot_path"]); mcfg = ctx.cfg["stages"]["metadata_validate"]
    prev = os.path.join(ctx.stage_dir("verify"), "verify.json")
    def fn(d):
        rows = read_jsonl_gz(snap_p)
        vmap, vnames = _video_channel(rows)
        sids = idm.assign_sample_ids(rows)
        out = []
        for (sid, src, idflags), r in zip(sids, rows):
            flags = list(idflags)
            own = r.get("channel") or ""
            vname = vmap.get(r["youtube_id"])
            if not own and vname: flags.append("CHANNEL_INHERITED_FROM_VIDEO")
            elif not own and not vname: flags.append("MISSING_CHANNEL")
            if len(vnames.get(r["youtube_id"], [])) > 1: flags.append("CHANNEL_NAME_INCONSISTENT_IN_VIDEO")
            cname = own or vname      # own name is kept when present (source data not altered)
            rec = {
                "sample_id": sid, "original_sample_id": r.get("id"), "id_source": src,
                "dataset_repo": ctx.cfg["dataset"]["repo_id"], "dataset_revision": ctx.cfg["dataset"]["revision_full"],
                "source_split": ctx.cfg["dataset"]["source_split"], "youtube_id": r.get("youtube_id"),
                "channel_id": idm.channel_id_from_name(cname), "channel_name": cname,
                "source_shard": None, "source_row_locator": f"{ctx.cfg['dataset']['source_split']}#{r['_row_idx']}", "shard_mapping_status": "UNVERIFIED",
                "yt_start": r.get("yt_start"), "yt_end": r.get("yt_end"), "youtube_url": r.get("youtube_url"),
                "metadata_checksum": sha256_obj({k: v for k, v in r.items()}), "processing_version": PIPELINE_VERSION,
                "duration_sec": r.get("duration"), "audio_path": None, "audio_checksum": None, "sample_rate": None, "channels": None,
                "audio_validation_status": "PENDING", "materialization_status": "PENDING",
                "raw_text": r.get("text"), "text_youtube": r.get("text_youtube"), "text_v5": r.get("text_v5"), "text_gemini": r.get("text_gemini") or None,
                "target_words": list(r.get("target_words") or []), "_targets_src": r.get("targets") or [], "label_source": r.get("label_source"),
                "_channel_ids_in_video": sorted({idm.channel_id_from_name(n) for n in vnames.get(r["youtube_id"], [])} - {None}),
            }
            rec["quality_flags"] = flags
            rec["quality_flags"] += ql.metadata_flags({**rec, "raw_text": r.get("text")}, mcfg)
            out.append(rec)
        write_jsonl_gz(os.path.join(d, "records.jsonl.gz"), out)
        return {"records": len(out), "flag_counts": dict(collections.Counter(f for r in out for f in r["quality_flags"]))}
    return _run_stage(ctx, "metadata", [snap_p, prev], fn, force)

def _load(ctx, stage):
    return read_jsonl_gz(os.path.join(ctx.stage_dir(stage), "records.jsonl.gz"))

# ---------------------------------------------------------------- normalize
def stage_normalize(ctx, force=False):
    inp = os.path.join(ctx.stage_dir("metadata"), "records.jsonl.gz"); ncfg = ctx.cfg["stages"]["normalize"]
    def fn(d):
        recs = _load(ctx, "metadata"); tk = ctx.tok()
        stat = collections.Counter()
        for r in recs:
            raw = r["raw_text"]
            if raw is None or not str(raw).strip():
                r.update(normalized_text=None, candidate_normalized_text=None, normalization_status="EMPTY", normalization_rules_applied=[],
                         normalization_version=NORMALIZATION_VERSION, contains_number=False, number_type=[], number_normalization_status="NO_NUMBER",
                         normalization_confidence_category="NOT_APPLICABLE", normalization_notes=[], unk_count_before=0, unk_count_after=0, _norm_flags=[])
                stat["empty"] += 1; continue
            n = textnorm.normalize(raw, ncfg)
            ub = tk.unk_count(textnorm.baseline_notebook_norm(raw)); ua = tk.unk_count(n["normalized_text"])
            fl = list(n["flags"])
            if n["numbers_needing_review"]: fl.append("NUMBER_NEEDS_REVIEW")
            if n["normalization_confidence_category"] == "MEDIUM": fl.append("NUMBER_VARIANT_READING_RISK")
            if ua > 0: fl.append("REMAINING_UNK")
            if not n["normalized_text"]: fl.append("EMPTY_AFTER_NORMALIZATION")
            status = "EMPTY" if not n["normalized_text"] else ("NEEDS_REVIEW" if set(fl) & ql.TEXT_ASR_REVIEW else "NORMALIZED")
            r.update(normalized_text=n["normalized_text"], candidate_normalized_text=n["candidate_text"], normalization_status=status,
                     normalization_rules_applied=n["normalization_rules_applied"], normalization_version=n["normalization_version"],
                     contains_number=n["contains_number"], number_type=n["number_type"], number_normalization_status=n["number_normalization_status"],
                     normalization_confidence_category=n["normalization_confidence_category"], normalization_notes=n["normalization_notes"],
                     unk_count_before=ub, unk_count_after=ua, _norm_flags=sorted(fl))
            r["quality_flags"] = sorted(set(r["quality_flags"]) | set(fl))
        write_jsonl_gz(os.path.join(d, "records.jsonl.gz"), recs)
        return {"records": len(recs), **dict(stat)}
    return _run_stage(ctx, "normalize", [inp], fn, force)

# ---------------------------------------------------------------- keywords
def stage_keywords(ctx, force=False):
    inp = os.path.join(ctx.stage_dir("normalize"), "records.jsonl.gz")
    def fn(d):
        recs = _load(ctx, "normalize"); st = collections.Counter()
        for r in recs:
            raw = r["raw_text"] or ""
            n = textnorm.normalize(raw, ctx.cfg["stages"]["normalize"]) if raw.strip() else {"normalized_text": "", "segments": []}
            a = kw.annotate(raw, n, r["target_words"], r.get("_targets_src"))
            r.update({k: a[k] for k in ("normalized_target_words", "detected_english_words", "detected_english_spans", "target_word_matches", "keyword_match_status",
                                        "keyword_annotation_method", "keyword_annotation_version", "keyword_annotation_confidence_category",
                                        "heuristic_english_tokens_not_in_targets")})
            st[a["keyword_match_status"]] += 1
            flag = {"NO_MATCH": "KEYWORD_NO_MATCH", "PARTIAL_MATCH": "KEYWORD_PARTIAL_MATCH", "AMBIGUOUS": "KEYWORD_AMBIGUOUS", "MISSING_LABEL": "KEYWORD_MISSING_LABEL"}.get(a["keyword_match_status"])
            if flag: r["quality_flags"] = sorted(set(r["quality_flags"]) | {flag})
        write_jsonl_gz(os.path.join(d, "records.jsonl.gz"), recs)
        return {"records": len(recs), **dict(st)}
    return _run_stage(ctx, "keywords", [inp], fn, force)

# ---------------------------------------------------------------- quality
def stage_quality(ctx, force=False):
    inp = os.path.join(ctx.stage_dir("keywords"), "records.jsonl.gz"); qcfg = ctx.cfg["stages"]["quality"]; ncfg = ctx.cfg["stages"]["normalize"]
    def fn(d):
        recs = _load(ctx, "keywords")
        ov = ql.overlap_analysis(recs, qcfg["overlap_min_seconds"], qcfg["overlap_major_ratio"])
        raw_c = collections.Counter(r["raw_text"] for r in recs if r["raw_text"])
        norm_c = collections.Counter(r["normalized_text"] for r in recs if r["normalized_text"])
        seg_seen = {}
        for r in recs:
            f = set(r["quality_flags"])
            if r["raw_text"] and raw_c[r["raw_text"]] > 1: f.add("TRANSCRIPT_DUP_EXACT")
            nt = r["normalized_text"]
            if nt and norm_c[nt] > 1:
                f.add("TRANSCRIPT_DUP_NORMALIZED"); r["transcript_dup_group_id"] = "td_" + hashlib.sha1(nt.encode("utf-8")).hexdigest()[:12]
            else: r["transcript_dup_group_id"] = None
            o = ov.get(r["sample_id"], {"overlap_class": "NONE", "redundancy_group": None})
            r["overlap_class"] = o["overlap_class"]; r["redundancy_group_id"] = o["redundancy_group"]
            if o["overlap_class"] != "NONE": f.add(o["overlap_class"])
            key = (r["youtube_id"], r["yt_start"], r["yt_end"])
            if key in seg_seen: f.add("DUPLICATE_SOURCE_SEGMENT")
            seg_seen.setdefault(key, r["sample_id"])
            if r["label_source"] in qcfg["fallback_label_sources"]: f.add("LABEL_SOURCE_FALLBACK")
            r["quality_flags"] = sorted(f)
            ql.classify(r, qcfg, ncfg)
        write_jsonl_gz(os.path.join(d, "records.jsonl.gz"), recs)
        return {"records": len(recs), "asr": dict(collections.Counter(r["text_asr_eligibility"] for r in recs)), "kw": dict(collections.Counter(r["text_keyword_eligibility"] for r in recs))}
    return _run_stage(ctx, "quality", [inp], fn, force)

# ---------------------------------------------------------------- split
def stage_split(ctx, force=False):
    inp = os.path.join(ctx.stage_dir("quality"), "records.jsonl.gz"); scfg = ctx.cfg["stages"]["split"]
    def fn(d):
        recs = _load(ctx, "quality")
        gid = sp.build_groups(recs)
        gs = collections.defaultdict(lambda: {"duration": 0.0, "n": 0})
        for r in recs:
            g = gid[r["sample_id"]]; gs[g]["duration"] += r["duration_sec"] or 0.0; gs[g]["n"] += 1
        asg = sp.assign_splits(dict(gs), scfg["ratios"], ctx.cfg["seed"])
        for r in recs:
            r["group_id"] = gid[r["sample_id"]]; r["split"] = asg[r["group_id"]]; r["split_version"] = scfg["split_version"]
        write_jsonl_gz(os.path.join(d, "records.jsonl.gz"), recs)
        return {"records": len(recs), "groups": len(gs), "split_records": dict(collections.Counter(r["split"] for r in recs))}
    return _run_stage(ctx, "split", [inp], fn, force)

# ---------------------------------------------------------------- manifest + statistics
def _stat_block(rows, rare_types, train_kw=None):
    kwc = collections.Counter(w.lower() for r in rows for w in r["target_words"])
    out = {"records": len(rows), "hours": round(sum(r["duration_sec"] or 0 for r in rows) / 3600, 3),
           "channels": len({r["channel_id"] for r in rows if r["channel_id"]}), "videos": len({r["youtube_id"] for r in rows}),
           "keyword_occurrences": sum(kwc.values()), "unique_keywords": len(kwc), "rare_keyword_types_present": len(set(kwc) & rare_types),
           "label_source": dict(collections.Counter(r["label_source"] for r in rows)),
           "asr_training_eligibility": dict(collections.Counter(r["asr_training_eligibility"] for r in rows)),
           "text_asr_eligibility": dict(collections.Counter(r["text_asr_eligibility"] for r in rows))}
    if train_kw is not None:
        un = {k for k in kwc if k not in train_kw}
        out["unseen_keyword_types_vs_train"] = len(un); out["unseen_keyword_occurrences_vs_train"] = sum(kwc[k] for k in un)
        out["unseen_keyword_occurrence_pct_vs_train"] = pct(sum(kwc[k] for k in un), sum(kwc.values()))
    return out

def pct(a, b): return round(100.0 * a / b, 3) if b else None

def stage_manifest(ctx, force=False):
    inp = os.path.join(ctx.stage_dir("split"), "records.jsonl.gz"); mcfg = ctx.cfg["stages"]["manifest"]
    snap_p = ctx.p(ctx.cfg["inputs"]["snapshot_path"])
    def fn(d):
        recs = _load(ctx, "split"); N = len(recs)
        src = {r["id"]: r for r in read_jsonl_gz(snap_p)}
        raw_changed = sum(1 for r in recs if r["raw_text"] != src[r["original_sample_id"]]["text"])
        tw_changed = sum(1 for r in recs if r["target_words"] != src[r["original_sample_id"]]["target_words"])
        final = []
        for r in recs:
            r["asr_training_eligibility"] = ql.combine_with_audio(r["text_asr_eligibility"], r["audio_validation_status"])
            r["keyword_sampling_eligibility"] = ql.combine_with_audio(r["text_keyword_eligibility"], r["audio_validation_status"])
            f = {k: r.get(k) for k in sc.NAMES}
            final.append(f)
        errs = [(f["sample_id"], e) for f in final for e in sc.validate_record(f)]
        assert not errs, errs[:5]
        final.sort(key=lambda f: f["sample_id"])
        write_jsonl_gz(os.path.join(d, "master_manifest.jsonl.gz"), final)
        flat_cols = ["sample_id", "split", "group_id", "youtube_id", "channel_id", "duration_sec", "label_source", "keyword_match_status", "asr_training_eligibility",
                     "keyword_sampling_eligibility", "text_asr_eligibility", "text_keyword_eligibility", "normalization_status", "number_normalization_status", "unk_count_before",
                     "unk_count_after", "overlap_class", "audio_validation_status", "materialization_status"]
        def flat(f): return [f[c] for c in flat_cols]
        write_csv(os.path.join(d, "master_manifest_summary.csv"), flat_cols, [flat(f) for f in final])
        tr = lambda f: f["asr_training_eligibility"] in ("PENDING_AUDIO_VALIDATION", "ELIGIBLE")
        parts = {
            "train_candidate_manifest": [f for f in final if f["split"] == "train" and tr(f)],
            "validation_candidate_manifest": [f for f in final if f["split"] == "validation" and tr(f)],
            "internal_test_candidate_manifest": [f for f in final if f["split"] == "internal_test" and tr(f)],
            "review_manifest": [f for f in final if f["asr_training_eligibility"] == "NEEDS_REVIEW"],
            "excluded_manifest": [f for f in final if f["asr_training_eligibility"] == "INELIGIBLE"],
        }
        for k, v in parts.items():
            write_jsonl_gz(os.path.join(d, k + ".jsonl.gz"), v)
            write_csv(os.path.join(d, k + "_summary.csv"), flat_cols, [flat(f) for f in v])
        pq = "skipped"
        if mcfg.get("write_parquet_if_available"):
            try:
                import pyarrow as pa, pyarrow.parquet as pq_
                for k, v in {"master_manifest": final, **parts}.items():
                    pq_.write_table(pa.Table.from_pylist(v), os.path.join(d, k + ".parquet"))
                pq = "written"
            except ImportError:
                pq = "pyarrow_not_installed_locally(JSONL.gz written; parquet is produced on Kaggle by the notebook export cell)"
        write_json(os.path.join(d, "master_manifest.schema.json"), sc.json_schema())
        atomic_write_bytes(os.path.join(d, "MANIFEST_SCHEMA.md"), sc.schema_markdown().encode("utf-8"))
        # -------- statistics
        gkw = collections.Counter(w.lower() for f in final for w in f["target_words"])
        rare = {k for k, v in gkw.items() if v <= 2}
        by = {s: [f for f in final if f["split"] == s] for s in ("train", "validation", "internal_test")}
        train_kw = {w.lower() for f in by["train"] for w in f["target_words"]}
        split_stats = {"split_version": mcfg and ctx.cfg["stages"]["split"]["split_version"], "ratios_target": ctx.cfg["stages"]["split"]["ratios"], "balance_on": "duration_sec",
                       "groups": len({f["group_id"] for f in final}),
                       "ratios_actual_duration": {s: pct(sum(f["duration_sec"] for f in by[s]), sum(f["duration_sec"] for f in final)) for s in by},
                       "ratios_actual_records": {s: pct(len(by[s]), N) for s in by},
                       "by_split": {s: _stat_block(by[s], rare, None if s == "train" else train_kw) for s in by},
                       "rare_keyword_types_global(freq<=2)": len(rare), "rare_note": "global frequency, descriptive only; train-only statistics must be recomputed for sampling",
                       "speaker_disjoint": "NOT CLAIMED (no speaker metadata)"}
        # leakage checks
        def sets(key): return {s: {f[key] for f in by[s] if f[key]} for s in by}
        ch, vd, gp = sets("channel_id"), sets("youtube_id"), sets("group_id")
        def ov(x): return {"train&validation": len(x["train"] & x["validation"]), "train&internal_test": len(x["train"] & x["internal_test"]), "validation&internal_test": len(x["validation"] & x["internal_test"])}
        seg_split = collections.defaultdict(set); td_split = collections.defaultdict(set); rg_split = collections.defaultdict(set); name_split = collections.defaultdict(set)
        for f in final:
            seg_split[(f["youtube_id"], f["original_sample_id"])].add(f["split"])
            if f["transcript_dup_group_id"]: td_split[f["transcript_dup_group_id"]].add(f["split"])
            if f["redundancy_group_id"]: rg_split[f["redundancy_group_id"]].add(f["split"])
            name_split[f["channel_name"]].add(f["split"])
        split_stats["leakage_checks"] = {
            "channel_id_overlap": ov(ch), "youtube_id_overlap": ov(vd), "group_id_overlap": ov(gp),
            "channel_name_in_multiple_splits": sum(1 for v in name_split.values() if len(v) > 1),
            "source_segments_in_multiple_splits": sum(1 for v in seg_split.values() if len(v) > 1),
            "transcript_duplicate_groups_in_multiple_splits": sum(1 for v in td_split.values() if len(v) > 1),
            "overlap_redundancy_groups_in_multiple_splits": sum(1 for v in rg_split.values() if len(v) > 1),
            "sample_ids_with_multiple_split_assignments": N - len({f["sample_id"] for f in final}) + sum(1 for c in collections.Counter(f["sample_id"] for f in final).values() if c > 1),
        }
        write_json(os.path.join(d, "split_statistics.json"), split_stats)
        nstat = {"records": N, "normalization_status": dict(collections.Counter(f["normalization_status"] for f in final)),
                 "records_with_number": sum(f["contains_number"] for f in final), "number_normalization_status": dict(collections.Counter(f["number_normalization_status"] for f in final)),
                 "number_type_record_counts": dict(collections.Counter(t for f in final for t in f["number_type"])),
                 "confidence_category": dict(collections.Counter(f["normalization_confidence_category"] for f in final)),
                 "rules_applied_record_counts": dict(collections.Counter(r_ for f in final for r_ in f["normalization_rules_applied"])),
                 "sentences_with_unk_before": sum(1 for f in final if f["unk_count_before"] > 0), "sentences_with_unk_after": sum(1 for f in final if f["unk_count_after"] > 0),
                 "unk_tokens_before": sum(f["unk_count_before"] for f in final), "unk_tokens_after": sum(f["unk_count_after"] for f in final),
                 "recovered_by_normalization(unk_before>0, unk_after==0)": sum(1 for f in final if f["unk_count_before"] > 0 and f["unk_count_after"] == 0),
                 "still_unk_after": sum(1 for f in final if f["unk_count_after"] > 0),
                 "still_unk_after_by_flag": dict(collections.Counter(fl for f in final if f["unk_count_after"] > 0 for fl in f["quality_flags"] if fl in ("NUMBER_NEEDS_REVIEW", "SYMBOL_UNHANDLED", "ABNORMAL_CHAR"))),
                 "raw_text_changed_count": raw_changed, "target_words_changed_count": tw_changed, "variant_reading_policy": ctx.cfg["stages"]["normalize"]["variant_reading_policy"]}
        write_json(os.path.join(d, "normalization_statistics.json"), nstat)
        kstat = {"records": N, "keyword_match_status": dict(collections.Counter(f["keyword_match_status"] for f in final)),
                 "annotation_confidence_category": dict(collections.Counter(f["keyword_annotation_confidence_category"] for f in final)),
                 "records_with_detected_english": sum(1 for f in final if f["detected_english_words"]),
                 "records_with_unlabelled_heuristic_english": sum(1 for f in final if f["heuristic_english_tokens_not_in_targets"] > 0),
                 "detected_english_spans_total": sum(len(f["detected_english_spans"]) for f in final),
                 "multiword_spans(n_tokens>=2)": sum(1 for f in final for s in f["detected_english_spans"] if s["n_tokens"] >= 2),
                 "acronym_spans": sum(1 for f in final for s in f["detected_english_spans"] if s["kind"] == "ACRONYM"),
                 "spans_possible_proper_name": sum(1 for f in final for s in f["detected_english_spans"] if s["proper_name_possible"]),
                 "target_words_original_preserved": tw_changed == 0, "human_verified": False}
        write_json(os.path.join(d, "keyword_annotation_statistics.json"), kstat)
        reason_c = collections.Counter(c for f in final for c in f["exclusion_reason"])
        kreason_c = collections.Counter(c for f in final for c in f["keyword_exclusion_reasons"])
        def dur(rs): return round(sum(f["duration_sec"] or 0 for f in rs) / 3600, 3)
        kept_text = [f for f in final if f["text_asr_eligibility"] == "ELIGIBLE"]
        kw_all = collections.Counter(w.lower() for f in final for w in f["target_words"])
        kw_kept = collections.Counter(w.lower() for f in kept_text for w in f["target_words"])
        est = {"raw_records": N, "raw_hours": dur(final),
               "asr_training_eligibility(current, includes audio gate)": dict(collections.Counter(f["asr_training_eligibility"] for f in final)),
               "text_asr_eligibility": dict(collections.Counter(f["text_asr_eligibility"] for f in final)),
               "text_keyword_eligibility": dict(collections.Counter(f["text_keyword_eligibility"] for f in final)),
               "hours_by_text_asr_eligibility": {s: dur([f for f in final if f["text_asr_eligibility"] == s]) for s in ("ELIGIBLE", "NEEDS_REVIEW", "INELIGIBLE")},
               "asr_reason_code_counts": dict(reason_c.most_common()), "keyword_reason_code_counts": dict(kreason_c.most_common()),
               "quality_flag_counts": dict(collections.Counter(fl for f in final for fl in f["quality_flags"]).most_common()),
               "by_label_source": {ls: dict(collections.Counter(f["text_asr_eligibility"] for f in final if f["label_source"] == ls)) for ls in sorted({f["label_source"] for f in final})},
               "keyword_coverage": {"unique_keywords_all": len(kw_all), "unique_keywords_in_text_eligible": len(kw_kept),
                                    "keywords_lost_if_only_text_eligible": len(set(kw_all) - set(kw_kept)),
                                    "rare_types_all": sum(1 for v in kw_all.values() if v <= 2), "rare_types_kept_text_eligible": sum(1 for k, v in kw_all.items() if v <= 2 and kw_kept.get(k)),
                                    "occurrences_all": sum(kw_all.values()), "occurrences_text_eligible": sum(kw_kept.values())},
               "pending_audio_validation_records": sum(1 for f in final if f["asr_training_eligibility"] == "PENDING_AUDIO_VALIDATION"),
               "final_training_ready_count": "NOT REPORTED: audio not materialised/validated",
               "redundancy_options": {"overlap_class_counts": dict(collections.Counter(f["overlap_class"] for f in final)),
                                      "A_keep_all": N, "B_drop_one_per_redundancy_group(keep longest)": N - sum(max(0, len(v) - 1) for v in _rg_members(final).values()),
                                      "C_drop_only_exact_segment_duplicates": N - sum(max(0, len(v) - 1) for v in _exact_members(final).values()),
                                      "note": "options are counts only; nothing was removed; temporal overlap != duplicate audio"}}
        write_json(os.path.join(d, "eligibility_statistics.json"), est)
        return {"records": N, "parquet": pq, "partition_sizes": {k: len(v) for k, v in parts.items()}}
    return _run_stage(ctx, "manifest", [inp, snap_p], fn, force)

def _rg_members(final):
    m = collections.defaultdict(list)
    for f in final:
        if f["redundancy_group_id"]: m[f["redundancy_group_id"]].append(f)
    return m

def _exact_members(final):
    m = collections.defaultdict(list)
    for f in final:
        if f["overlap_class"] == "EXACT_SEGMENT_DUPLICATE": m[(f["youtube_id"], f["redundancy_group_id"])].append(f)
    return m

RUNNERS = {"verify": stage_verify, "metadata": stage_metadata, "normalize": stage_normalize, "keywords": stage_keywords, "quality": stage_quality, "split": stage_split, "manifest": stage_manifest}

def run(repo_root, cfg_path, stages=None, force=False, out=None):
    ctx = Ctx(repo_root, cfg_path, out)
    metas = {}
    for s in (stages or STAGES):
        metas[s] = RUNNERS[s](ctx, force)
    return ctx, metas

def main(argv=None):
    ap = argparse.ArgumentParser(description="prep_v2 metadata/text stages")
    ap.add_argument("--repo", default=os.getcwd()); ap.add_argument("--config", default="audio_pipeline/config/prep_v2.json")
    ap.add_argument("--stages", default="all"); ap.add_argument("--force", action="store_true"); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    st = None if a.stages == "all" else a.stages.split(",")
    ctx, metas = run(a.repo, os.path.join(a.repo, a.config), st, a.force, a.out)
    print(json.dumps({k: v["counts"] for k, v in metas.items()}, ensure_ascii=False, indent=1)[:3000])

if __name__ == "__main__":
    main()
