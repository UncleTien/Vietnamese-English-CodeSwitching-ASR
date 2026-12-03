"""Split-aware STRICT pilot planner (G1.3 v3). Targeted addition on top of strict_pilot/pilot (those modules are unchanged): the row-group stage is aware of the per-split duration targets
(train/validation) so validation coverage is no longer left to chance. Constraints are NEVER relaxed: only CLEAN row groups (0 internal_test, 0 unknown), download cap, per-row-group cap, overshoot,
per-channel cap (per split = split_target * max_channel_share; channels are disjoint across splits because groups are channel-connected, so the whole-pilot share of any channel is <= max_channel_share),
group-wise selection (existing semantics), determinism. Duration targets are TARGETS, not minimum gates: shortfall is reported."""
import collections, hashlib
from . import pilot as PL
from .strict_pilot import IsolationViolation, unknown_total, clean_row_groups, is_clean
from .util import sha256_obj

SPLITS = ("train", "validation")

def _rg_order(keys, seed):
    return sorted(keys, key=lambda k: hashlib.sha256(f"{seed}|{k[0]}|{k[1]}".encode()).hexdigest())

def channel_share_report(sel, split_targets, max_channel_share):
    """Explicit semantics: per-split share = channel seconds / that split's selected seconds; per-split CAP = split_target * max_channel_share seconds; whole-pilot share = channel seconds / total selected seconds."""
    tot = sum(r["duration_sec"] for r in sel) or 1.0; out = {"semantics": "per-split cap = split_target_seconds * max_channel_share (seconds per channel inside that split); whole-pilot share is reported separately; channels never span splits", "per_split": {}}
    ch_all = collections.Counter()
    for sp in SPLITS:
        rows = [r for r in sel if r["split"] == sp]; s = sum(r["duration_sec"] for r in rows); ch = collections.Counter()
        for r in rows: ch[r.get("channel_id")] += r["duration_sec"]; ch_all[r.get("channel_id")] += r["duration_sec"]
        cap = max(1.0, split_targets[sp] * max_channel_share)
        out["per_split"][sp] = {"selected_seconds": round(s, 1), "channels": len(ch), "cap_seconds_per_channel": round(cap, 2), "max_channel_seconds": round(max(ch.values()), 1) if ch else 0.0,
                                "max_channel_share_of_split": round(max(ch.values()) / s, 4) if s else 0.0, "cap_respected": all(v <= cap + 1e-9 for v in ch.values())}
    out["whole_pilot"] = {"selected_seconds": round(tot, 1), "max_channel_seconds": round(max(ch_all.values()), 1) if ch_all else 0.0, "max_channel_share": round(max(ch_all.values()) / tot, 4) if ch_all else 0.0,
                          "within_max_channel_share": (max(ch_all.values()) / tot <= max_channel_share + 1e-9) if ch_all else True}
    return out

def plan_split_aware(cand_records, rg_of, rg_bytes, comp, split_targets, seed, max_download_bytes, max_rowgroup_audio_bytes, overshoot, max_channel_share):
    """Returns (selected, manifest) with the same manifest schema as strict_pilot.plan_strict (+ split_aware section). split_targets = {"train": s, "validation": s}."""
    if set(split_targets) != set(SPLITS): raise ValueError("split_targets must have exactly train and validation")
    if max_download_bytes is None: raise ValueError("max_download_bytes must be set explicitly (no default)")
    if unknown_total(comp): raise IsolationViolation("composition contains unknown rows")
    clean = set(clean_row_groups(comp)); eligible = {k: b for k, b in rg_bytes.items() if k in clean and b <= max_rowgroup_audio_bytes}
    if not eligible: raise IsolationViolation("no clean row group within max_rowgroup_audio_bytes")
    by_rg = collections.defaultdict(list)
    for r in cand_records:
        k = rg_of.get(r["original_sample_id"])
        if k in eligible: by_rg[k].append(r)
    # 1) validation first: the existing group-wise selector over ALL clean eligible validation records (per-channel cap = validation target * share)
    pool_val = [r for k in by_rg for r in by_rg[k] if r["split"] == "validation"]
    val_sel, val_info = PL.select_pilot_v2(pool_val, split_targets["validation"], seed, max_channel_share, splits=("validation",)) if pool_val else ([], {"shortfall_seconds_by_split": {"validation": float(split_targets["validation"])}})
    chosen = []; spent = 0
    for k in _rg_order({rg_of[r["original_sample_id"]] for r in val_sel}, seed):
        if spent + rg_bytes[k] > max_download_bytes: raise IsolationViolation("validation coverage alone would exceed the download cap: stopping (cap is never raised)")
        chosen.append(k); spent += rg_bytes[k]
    # 2) train row groups: seeded order, until the TRAIN-eligible duration in the chosen set reaches train_target * overshoot or the cap would be exceeded (a row group is never partially fetched)
    tdur = sum(r["duration_sec"] for k in chosen for r in by_rg[k] if r["split"] == "train"); chosen_set = set(chosen)
    for k in _rg_order([k for k in by_rg if k not in chosen_set], seed):
        if tdur >= split_targets["train"] * overshoot: break
        if spent + rg_bytes[k] > max_download_bytes: continue
        chosen.append(k); chosen_set.add(k); spent += rg_bytes[k]; tdur += sum(r["duration_sec"] for r in by_rg[k] if r["split"] == "train")
    pool_tr = [r for k in chosen for r in by_rg[k] if r["split"] == "train"]
    tr_sel, tr_info = PL.select_pilot_v2(pool_tr, split_targets["train"], seed, max_channel_share, splits=("train",))
    sel = sorted(val_sel + tr_sel, key=lambda r: r["sample_id"]); needed = {rg_of[r["original_sample_id"]] for r in sel}
    if not needed <= clean or any(not is_clean(comp[k]) for k in needed): raise IsolationViolation("planner chose a row group that is not clean")
    planned = sum(rg_bytes[k] for k in needed)
    if planned > max_download_bytes: raise IsolationViolation("planned audio chunk bytes exceed the cumulative cap: stopping")
    if any(rg_bytes[k] > max_rowgroup_audio_bytes for k in needed): raise IsolationViolation("a needed row group exceeds the per-row-group cap")
    sec = {sp: sum(r["duration_sec"] for r in sel if r["split"] == sp) for sp in SPLITS}; total = sum(sec.values()); tgt_total = sum(split_targets.values())
    short = {sp: round(max(0.0, split_targets[sp] - sec[sp]), 1) for sp in SPLITS}
    man = {"schema": "prep_v2.pilot_manifest/1", "seed": seed, "target_seconds": tgt_total, "max_channel_share": max_channel_share, "selected": len(sel), "by_split": dict(collections.Counter(r["split"] for r in sel)),
           "shortfall_seconds_by_split": short, "fingerprint": sha256_obj([r["sample_id"] for r in sel]), "coverage_selected": PL.coverage_stats(sel), "coverage_candidates": PL.coverage_stats(cand_records),
           "selection_rule": "split-aware: validation groups first (seeded SHA-256 group order, per-channel cap), then train row groups in seeded order to train_target*overshoot, then the existing group-wise selector per split; no benchmark information; train/validation only",
           "row_groups_chosen": [{"unit": u, "row_group": g, "audio_bytes": rg_bytes[(u, g)]} for u, g in chosen], "row_groups_needed": sorted([list(k) for k in needed]), "download_cap_bytes": max_download_bytes, "planned_download_bytes": planned,
           "candidate_row_groups": len(by_rg), "chosen_row_groups": len(chosen),
           "samples": [{"sample_id": r["sample_id"], "original_sample_id": r["original_sample_id"], "split": r["split"], "group_id": r["group_id"], "channel_id": r.get("channel_id"), "youtube_id": r["youtube_id"],
                        "duration_sec": r["duration_sec"], "unit": rg_of[r["original_sample_id"]][0], "row_group": rg_of[r["original_sample_id"]][1]} for r in sel],
           "limitations": ["a pilot subset: NOT statistically representative of the dataset", "duration targets are targets, not gates: shortfall is reported, no bound/channel cap is raised", "no quality threshold is applied: nothing is excluded by QA at selection time",
                           "group-wise selection runs over the members of a group that lie in the CLEAN row groups (existing semantics); members in mixed row groups are never fetched"]}
    man["isolation"] = {"policy": "STRICT: only row groups with zero internal_test rows (ALL internal_test rows counted) and zero unknown rows", "row_groups_total": len(comp), "row_groups_clean": len(clean), "row_groups_clean_within_cap": len(eligible),
                        "row_groups_needed": len(needed), "internal_test_rows_in_needed_row_groups": sum(comp[k]["by_split"].get("internal_test", 0) for k in needed), "unknown_rows": 0, "composition_of_needed": {"%s#%d" % k: comp[k] for k in sorted(needed)}}
    man["pilot_target"] = {"target_seconds": tgt_total, "is_minimum": False, "selected_seconds": round(total, 1), "shortfall_seconds_total": round(max(0.0, tgt_total - total), 1),
                           "split_targets": dict(split_targets), "selected_seconds_by_split": {sp: round(sec[sp], 1) for sp in SPLITS}, "note": "targets are NOT mandatory minimums; no bound is raised to reach them"}
    man["accounting_plan"] = {"planned_audio_chunk_bytes": planned, "max_download_bytes": max_download_bytes, "max_rowgroup_audio_bytes": max_rowgroup_audio_bytes, "overshoot": overshoot, "max_channel_share": max_channel_share}
    man["split_aware"] = {"validation_selector": {k: v for k, v in val_info.items() if k in ("fingerprint", "selected", "shortfall_seconds_by_split")}, "train_selector": {k: v for k, v in tr_info.items() if k in ("fingerprint", "selected", "shortfall_seconds_by_split")},
                          "channel_share": channel_share_report(sel, split_targets, max_channel_share)}
    man["plan_fingerprint"] = sha256_obj({"fp": man["fingerprint"], "rgs": man["row_groups_needed"], "bytes": man["planned_download_bytes"], "split_targets": split_targets})
    return sel, man
