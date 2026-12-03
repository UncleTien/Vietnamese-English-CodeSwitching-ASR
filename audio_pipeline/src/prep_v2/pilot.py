"""REAL_AUDIO_PILOT library (~1 h of train/validation audio). Written and exercised ONLY with synthetic fixtures + mock authorisation at this checkpoint; it has never
touched real audio. It composes existing parts (membership, Materializer + rights gate, audio QA/policy, FLAC shards, ShardCache) and applies NO quality
threshold: it measures and reports. Hard INTEGRITY gates (a violation means the pilot output is unusable) are separated from PROPOSED quality thresholds (not applied, not approved)."""
import collections, hashlib, json, os, resource, shutil, time
import numpy as np
from . import flac_shards as F, membership as MB, audio_dedup as D, audio_policy as AP, rights_gate as RG
from .materialize import Materializer
from .util import sha256_obj, read_json

def select_pilot(records, target_seconds, seed, splits=("train", "validation")):
    """Deterministic, GROUP-wise (group_id never split), proportional to each split's duration share; independent of any benchmark. Returns (selected, info)."""
    if "internal_test" in splits: raise MB.MembershipError("internal_test is not selectable")
    recs = [r for r in records if r["split"] in splits]; tot = sum(r["duration_sec"] for r in recs); sel = []
    for sp in splits:
        rs = [r for r in recs if r["split"] == sp]; share = sum(r["duration_sec"] for r in rs) / tot if tot else 0; need = target_seconds * share
        groups = collections.defaultdict(list)
        for r in rs: groups[r["group_id"]].append(r)
        got = 0.0
        for g in sorted(groups, key=lambda g: hashlib.sha256(f"{seed}|{sp}|{g}".encode()).hexdigest()):
            if got >= need: break
            sel += groups[g]; got += sum(r["duration_sec"] for r in groups[g])
    sel.sort(key=lambda r: r["sample_id"])
    info = {"seed": seed, "target_seconds": target_seconds, "selected": len(sel), "seconds": round(sum(r["duration_sec"] for r in sel), 2), "by_split": dict(collections.Counter(r["split"] for r in sel)),
            "groups": len({r["group_id"] for r in sel}), "videos": len({r["youtube_id"] for r in sel}), "fingerprint": sha256_obj([r["sample_id"] for r in sel]),
            "duration_bins": dict(collections.Counter(("<4s" if r["duration_sec"] < 4 else "4-8s" if r["duration_sec"] < 8 else "8-12s" if r["duration_sec"] < 12 else ">=12s") for r in sel)),
            "selection_rule": "group-wise by seeded SHA-256 order, per-split proportional to duration share; uses no benchmark information"}
    return sel, info

def _du(p):
    t = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try: t += os.path.getsize(os.path.join(r, f))
            except OSError: pass
    return t

class StorageSafetyError(RuntimeError): pass

def run_pilot(records, source, rights, workdir, audio_cfg, mapping=None, target_seconds=3600, seed=0, shard_max_bytes=None, shard_max_members=None, cache_bytes=None,
              interrupt_drill=True, wav_policy="keep", selected=None, selection_info=None, measure=None, min_free_bytes=5 * 2 ** 30):
    RG.require_cleared(rights, "REAL_AUDIO_PILOT")                      # first statement: nothing below runs without the gate
    if shard_max_bytes is None or shard_max_members is None or cache_bytes is None:
        raise ValueError("shard size / member bound / cache bound are NOT defaulted: choose them explicitly (they must come from measurements, not synthetic data)")
    t_start = time.time(); ru0 = resource.getrusage(resource.RUSAGE_SELF); os.makedirs(workdir, exist_ok=True)
    if selected is not None: sel, info = list(selected), dict(selection_info or {"selected": len(selected), "fingerprint": sha256_obj([r["sample_id"] for r in selected]), "by_split": dict(collections.Counter(r["split"] for r in selected))})
    else: sel, info = select_pilot(records, target_seconds, seed)
    free0 = shutil.disk_usage(workdir).free; wav_dir = os.path.join(workdir, "wav"); rep = {"selection": info}; free_obs = [free0]
    def safety(stage):
        f = shutil.disk_usage(workdir).free; free_obs.append(f)
        if f < min_free_bytes: raise StorageSafetyError("free disk %d B < required headroom %d B after stage %r: stopping" % (f, min_free_bytes, stage))
    if free0 < min_free_bytes: raise StorageSafetyError("free disk %d B < required headroom %d B before starting" % (free0, min_free_bytes))
    m = Materializer(sel, source, wav_dir, audio_cfg, mapping=mapping, rights=rights); t = time.time(); summ = m.run(); rep["materialize"] = {"seconds": round(time.time() - t, 3), "status_counts": summ["status_counts"], "unit_errors": summ.get("unit_errors")}
    safety("materialize"); led = m.ledger.state; pol = {sid: AP.classify(row, audio_cfg) for sid, row in led.items()}
    rep["audio_qa"] = {"policy_effects": dict(collections.Counter(v["effect"] for v in pol.values())), "flags": dict(collections.Counter(f for v in pol.values() for f in v["flags"])),
                       "reasons": dict(collections.Counter(r for v in pol.values() for r in v["reasons"]))}
    by = {r["sample_id"]: r for r in sel}; groups = D.exact_duplicate_groups(led); rep["exact_duplicates"] = {"groups": len(groups), "decisions": dict(collections.Counter(v["decision"] for v in D.resolve(by, groups).values()))}
    ok_ids = sorted(s for s, row in led.items() if row["status"] in ("VALID", "WARNING"))
    import soundfile as sf
    if not ok_ids: raise RuntimeError("0 clips materialised (status counts %s, unit_errors %s): stopping" % (rep["materialize"]["status_counts"], rep["materialize"].get("unit_errors")))
    flacs, ratios, lossless = {}, [], 0
    for sid in ok_ids:
        row = led[sid]; wp = os.path.join(wav_dir, row["wav_rel"]); x, sr = sf.read(wp, dtype="int16"); b, h = F.encode_flac(x, sr)
        lossless += bool(F.verify_lossless(b, h)); flacs[sid] = (b, h, len(x) / sr); ratios.append(len(b) / max(1, os.path.getsize(wp)))
    rep["flac"] = {"clips": len(ok_ids), "lossless_verified": lossless, "ratio_flac_over_wav": {"n": len(ratios), "median": float(np.median(ratios)) if ratios else None,
                   "p10": float(np.percentile(ratios, 10)) if ratios else None, "p90": float(np.percentile(ratios, 90)) if ratios else None}, "note": "ratio of the audio processed by THIS run: a real-speech measurement only if the run is a real pilot (fixtures/synthetic runs are not)"}
    safety("flac"); plan = F.plan_shards([(s, len(flacs[s][0]), by[s]["group_id"]) for s in ok_ids], shard_max_bytes, shard_max_members); store = os.path.join(workdir, "store"); fp = sha256_obj({"sel": info["fingerprint"], "plan": plan["plan_sha256"]})
    t = time.time(); b1 = F.build_store(store, plan, lambda s: flacs[s], fp); rep["shards"] = {"count": len(plan["shards"]), "build_seconds": round(time.time() - t, 3), "flags": plan["flags"],
                   "verified": sum(F.verify_shard(store, n, fp)[0] for n in plan["shards"]), "bytes": _du(store)}
    members = [(n, s) for n, v in sorted(plan["shards"].items()) for s in v]; t = time.time(); [F.read_member(store, n, s) for n, s in members]; seq = time.time() - t
    order = np.random.default_rng(seed).permutation(len(members)); t = time.time(); [F.read_member(store, *members[i]) for i in order]; rnd = time.time() - t
    cache = F.ShardCache(store, os.path.join(workdir, "cache"), cache_bytes); hits = {"acquire": 0, "extract": 0}
    for n, s in members:
        hits["acquire"] += 1; hits["extract"] += (n not in cache.size); cache.acquire(n); assert cache.used() <= cache.max
    rep["access"] = {"sequential_seconds": round(seq, 4), "random_seconds": round(rnd, 4), "members": len(members), "cache_extractions": hits["extract"], "cache_acquires": hits["acquire"], "cache_bound": cache_bytes}
    safety("shards"); rep["cache"] = {"hits": cache.hits, "misses": cache.misses, "evictions": cache.evictions, "peak_bytes": cache.peak_bytes, "bound": cache_bytes}
    if measure is not None: rep["measurements"] = measure({"workdir": workdir, "store": store, "plan": plan, "selection": sel, "by": by, "cache_bytes": cache_bytes, "seed": seed, "fp": fp})
    if interrupt_drill:
        s2 = os.path.join(workdir, "store_drill"); r1 = F.build_store(s2, plan, lambda s: flacs[s], fp, stop_after=1); r2 = F.build_store(s2, plan, lambda s: flacs[s], fp)
        rep["resume_drill_local_session"] = {"interrupted": r1["interrupted"], "skipped_after_resume": len(r2["skipped"]), "built_after_resume": len(r2["built"]),
                                              "scope": "LOCAL SESSION ONLY; cross-session durable resume is NOT exercised (no persistent backend approved)"}
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    rep["resources"] = {"wall_seconds": round(time.time() - t_start, 2), "cpu_user_s": round(ru1.ru_utime - ru0.ru_utime, 2), "cpu_sys_s": round(ru1.ru_stime - ru0.ru_stime, 2), "max_rss_kb": ru1.ru_maxrss,
                        "block_in": ru1.ru_inblock - ru0.ru_inblock, "block_out": ru1.ru_oublock - ru0.ru_oublock, "disk_free_before": free0, "disk_free_after": shutil.disk_usage(workdir).free, "disk_free_min_observed": min(free_obs), "min_free_required": min_free_bytes,
                        "bytes_wav": _du(wav_dir), "bytes_store": _du(store)}
    sel_splits = {r["split"] for r in sel}
    rep["hard_integrity"] = {"only_train_validation": sel_splits <= {"train", "validation"}, "every_selected_has_terminal_ledger_row": all(r["sample_id"] in led for r in sel),
                             "flac_lossless_all": lossless == len(ok_ids), "all_shards_verify": rep["shards"]["verified"] == len(plan["shards"]), "cache_bound_held": cache.peak_bytes <= cache_bytes, "storage_headroom_held": min(free_obs) >= min_free_bytes}
    rep["proposed_quality_thresholds"] = {"status": "NOT APPLIED / NOT APPROVED: no record is excluded and no threshold is chosen by the pilot; the numbers above are inputs to the user's decision"}
    rep["label_review_sample"] = {"status": "TO_BE_DONE_BY_HUMAN", "ids": [s for s in ok_ids[:: max(1, len(ok_ids) // 40)]][:40], "note": "deterministic spread sample for listening; size is the mentor's decision"}
    if wav_policy == "delete": shutil.rmtree(wav_dir, ignore_errors=True)
    return rep


def run_real_pilot(bundle_dir, rights_cfg, pilot_cfg, workdir, audio_cfg, source_factory, expected_counts=None):
    """Wires the REAL pilot: bundle (master manifest + exp1-p2-v1 policy) -> membership (strict counts) -> train/validation only -> VERIFIED shard mapping (metadata-only id reads)
    -> run_pilot. `source_factory(rights)` is injected (HFParquetSource on Kaggle, a fixture in tests). Rights are checked FIRST; nothing is read from the bundle before that."""
    rights = RG.from_project_config(rights_cfg); RG.require_cleared(rights, "REAL_AUDIO_PILOT")
    from .util import read_jsonl_gz
    from . import shards as SH
    master = read_jsonl_gz(os.path.join(bundle_dir, "master_manifest.jsonl.gz")); pol = json.load(open(os.path.join(bundle_dir, "exp1_p2_v1_policy.json")))
    exp1 = MB.apply_policy(master, pol); MB.check_counts(exp1, expected_counts or MB.EXPECTED); recs = MB.select_for_materialization(exp1)
    src = source_factory(rights); units = src.list_units()
    snap = sorted(({"id": r["original_sample_id"], "_row_idx": int(r["source_row_locator"].split("#")[1])} for r in master), key=lambda r: r["_row_idx"])
    mp = SH.validate_shard_mapping(units, src.read_ids, snap)
    if not mp["verified"]: raise RuntimeError("shard mapping NOT verified (%s issues); the pilot does not start" % mp["n_issues"])
    mapping = {oid: u for oid, (u, i) in mp["mapping"].items()}
    kw = {k: pilot_cfg[k] for k in ("target_seconds", "seed", "shard_max_bytes", "shard_max_members", "cache_bytes") if k in pilot_cfg}
    rep = run_pilot(recs, src, rights, workdir, audio_cfg, mapping=mapping, **kw); rep["shard_mapping"] = {k: v for k, v in mp.items() if k not in ("mapping", "rows_per_unit")}
    return rep


# ----------------------------------------------------------------------------------------------- G1.3: row-group-aware, diversity-aware selection
def _kw(r): return [w for w in (r.get("target_words") or []) if w]

def coverage_stats(rows):
    """Descriptive distributions only (no thresholds): duration bins, channels/videos, keyword frequency (single vs multi-word), metadata groups."""
    n = len(rows) or 1; kw = [w for r in rows for w in _kw(r)]
    top = collections.Counter(kw).most_common(5)
    return {"n": len(rows), "seconds": round(sum(r["duration_sec"] for r in rows), 2), "channels": len({r.get("channel_id") for r in rows}), "videos": len({r["youtube_id"] for r in rows}),
            "duration_bins": dict(collections.Counter(("<4s" if r["duration_sec"] < 4 else "4-8s" if r["duration_sec"] < 8 else "8-12s" if r["duration_sec"] < 12 else ">=12s") for r in rows)),
            "with_keyword_fraction": round(sum(1 for r in rows if _kw(r)) / n, 4), "keyword_tokens": len(kw), "distinct_keywords": len(set(kw)), "single_word_keywords": sum(1 for w in kw if " " not in w.strip()),
            "multi_word_keywords": sum(1 for w in kw if " " in w.strip()), "top_keywords": top,
            "label_source": dict(collections.Counter(str(r.get("label_source")) for r in rows)), "overlap_class": dict(collections.Counter(str(r.get("overlap_class")) for r in rows)),
            "keyword_confidence": dict(collections.Counter(str(r.get("keyword_annotation_confidence_category")) for r in rows)), "normalization_confidence": dict(collections.Counter(str(r.get("normalization_confidence_category")) for r in rows))}

def select_pilot_v2(candidates, target_seconds, seed, max_channel_share=0.05, splits=("train", "validation")):
    """Deterministic (seeded SHA-256 order), GROUP-wise, per-split proportional to duration share, with a per-channel cap (diversity). Never uses benchmark information; never internal_test.
    Returns (selected, info). If the cap prevents reaching the target the shortfall is REPORTED, never silently relaxed."""
    if "internal_test" in splits: raise MB.MembershipError("internal_test is not selectable")
    recs = [r for r in candidates if r["split"] in splits]; tot = sum(r["duration_sec"] for r in recs); sel = []; short = {}
    for sp in splits:
        rs = [r for r in recs if r["split"] == sp]; need = target_seconds * (sum(r["duration_sec"] for r in rs) / tot if tot else 0); cap = max(1.0, need * max_channel_share); per_ch = collections.Counter(); got = 0.0
        groups = collections.defaultdict(list)
        for r in rs: groups[r["group_id"]].append(r)
        for g in sorted(groups, key=lambda g: hashlib.sha256(f"{seed}|{sp}|{g}".encode()).hexdigest()):
            if got >= need: break
            gd = sum(r["duration_sec"] for r in groups[g]); ch = collections.Counter()
            for r in groups[g]: ch[r.get("channel_id")] += r["duration_sec"]
            if any(per_ch[c] + d > cap for c, d in ch.items()): continue
            sel += groups[g]; got += gd; per_ch.update(ch)
        short[sp] = round(max(0.0, need - got), 2)
    sel.sort(key=lambda r: r["sample_id"])
    info = {"seed": seed, "target_seconds": target_seconds, "max_channel_share": max_channel_share, "selected": len(sel), "by_split": dict(collections.Counter(r["split"] for r in sel)), "shortfall_seconds_by_split": short,
            "fingerprint": sha256_obj([r["sample_id"] for r in sel]), "coverage_selected": coverage_stats(sel), "coverage_candidates": coverage_stats(recs),
            "selection_rule": "seeded SHA-256 group order, per-split proportional to duration share, per-channel cap; no benchmark information; train/validation only"}
    return sel, info

def plan_pilot_fetch(records, rg_of, rg_bytes, target_seconds, seed, max_download_bytes, max_channel_share=0.05, overshoot=1.5):
    """Row-group-bounded selection. rg_of: {original_sample_id: (unit, row_group)}; rg_bytes: {(unit, rg): audio_bytes}. Picks row groups in seeded order until the eligible duration inside them reaches
    target*overshoot or the explicit download cap would be exceeded (a row group is never partially fetched), then selects inside them. Returns (selected, manifest). max_download_bytes REQUIRED."""
    if max_download_bytes is None: raise ValueError("max_download_bytes must be set explicitly (no default)")
    by_rg = collections.defaultdict(list)
    for r in records:
        k = rg_of.get(r["original_sample_id"])
        if k is not None: by_rg[k].append(r)
    order = sorted(by_rg, key=lambda k: hashlib.sha256(f"{seed}|{k[0]}|{k[1]}".encode()).hexdigest()); chosen, dur, spent = [], 0.0, 0
    for k in order:
        b = rg_bytes[k]
        if spent + b > max_download_bytes: continue
        chosen.append(k); spent += b; dur += sum(r["duration_sec"] for r in by_rg[k])
        if dur >= target_seconds * overshoot: break
    cand = [r for k in chosen for r in by_rg[k]]; sel, info = select_pilot_v2(cand, target_seconds, seed, max_channel_share)
    needed = {rg_of[r["original_sample_id"]] for r in sel}
    man = {"schema": "prep_v2.pilot_manifest/1", **info, "row_groups_chosen": [{"unit": u, "row_group": g, "audio_bytes": rg_bytes[(u, g)]} for u, g in chosen], "row_groups_needed": sorted([list(k) for k in needed]),
           "download_cap_bytes": max_download_bytes, "planned_download_bytes": sum(rg_bytes[k] for k in needed), "candidate_row_groups": len(by_rg), "chosen_row_groups": len(chosen),
           "samples": [{"sample_id": r["sample_id"], "original_sample_id": r["original_sample_id"], "split": r["split"], "group_id": r["group_id"], "channel_id": r.get("channel_id"), "youtube_id": r["youtube_id"],
                        "duration_sec": r["duration_sec"], "unit": rg_of[r["original_sample_id"]][0], "row_group": rg_of[r["original_sample_id"]][1]} for r in sel],
           "limitations": ["a pilot subset: NOT statistically representative of the dataset; row groups are chosen before diversity is considered, so channel/keyword coverage is bounded by the chosen row groups",
                           "if the target is not reached inside the download cap the shortfall is reported, not relaxed", "no quality threshold is applied: nothing is excluded by QA at selection time"]}
    return sel, man
