"""STRICT internal_test isolation for the row-group-granular pilot (G1.3 v2). Splits are NOT row-group aligned, so fetching a row group transfers the audio bytes of every row in it. Strict rule:
a row group may be fetched only if EVERY row in it is known and NONE belongs to internal_test (ALL internal_test rows count - eligible or not). Composition is derived from the LIVE ids of the shard footers
(not from arithmetic), unknown/unmapped ids and any count mismatch FAIL CLOSED. This is a PILOT restriction; it never removes a train/validation sample from the frozen membership.
Also: the minimal pilot manifest (no transcripts/labels/spans; internal_test = identity + split + policy fields only)."""
import collections, json
from . import pilot as PL, membership as MB
from .util import sha256_obj

class IsolationViolation(RuntimeError): pass
KNOWN_SPLITS = ("train", "validation", "internal_test")
POLICY_FIELDS = ("original_sample_id", "sample_id", "source_row_locator", "split", "text_asr_eligibility", "normalization_confidence_category")
SELECTION_FIELDS = ("duration_sec", "group_id", "channel_id", "youtube_id", "target_words", "label_source", "overlap_class", "keyword_annotation_confidence_category")
FORBIDDEN_FIELDS = frozenset({"raw_text", "text_youtube", "text_v5", "text_gemini", "normalized_text", "candidate_normalized_text", "detected_english_spans", "detected_english_words", "target_word_matches", "normalization_notes",
                              "normalization_rules_applied", "text", "targets", "audio", "audio_path"})

def minimal_manifest_rows(master_rows, policy):
    """ALL rows: policy fields. Selection fields ONLY for rows that are train/validation AND pass the exp1-p2-v1 policy. internal_test rows (eligible or not) carry identity/locator/split/policy fields only."""
    inc = policy["include_if"]; out = []
    for r in master_rows:
        d = {k: r[k] for k in POLICY_FIELDS}
        if r["split"] in ("train", "validation") and r["text_asr_eligibility"] in inc["text_asr_eligibility"] and r["normalization_confidence_category"] not in inc["normalization_confidence_category_not_in"]:
            d.update({k: r.get(k) for k in SELECTION_FIELDS})
        out.append(d)
    return out

def assert_no_forbidden_fields(rows):
    bad = sorted({k for r in rows for k in r} & FORBIDDEN_FIELDS)
    if bad: raise IsolationViolation("minimal manifest carries forbidden (transcript/label/span) fields: %s" % bad)

def composition_from_live_ids(ids_per_rg_by_unit, split_of):
    """ids_per_rg_by_unit: {unit: [[id,...] per row group]} read from the live footers/id chunks. split_of: {original_sample_id: split} for ALL rows. -> {(unit, rg): {...}}. Unknown ids => fail closed."""
    comp, seen = {}, set()
    for u in sorted(ids_per_rg_by_unit):
        for g, ids in enumerate(ids_per_rg_by_unit[u]):
            by = collections.Counter(); unknown = 0
            for i in ids:
                sp = split_of.get(i)
                if sp is None or sp not in KNOWN_SPLITS: unknown += 1
                else: by[sp] += 1
                if i in seen: raise IsolationViolation("duplicate id across row groups")
                seen.add(i)
            comp[(u, g)] = {"rows": len(ids), "by_split": dict(by), "unknown": unknown}
    if unknown_total(comp): raise IsolationViolation("%d row(s) have an unknown/unmapped id or split: composition undefined, failing closed" % unknown_total(comp))
    missing = set(split_of) - seen
    if missing: raise IsolationViolation("%d manifest ids were not found in any row group (unmapped)" % len(missing))
    return comp

def unknown_total(comp): return sum(v["unknown"] for v in comp.values())

def is_clean(c): return c["unknown"] == 0 and c["by_split"].get("internal_test", 0) == 0 and sum(c["by_split"].values()) == c["rows"]
def clean_row_groups(comp): return sorted(k for k, v in comp.items() if is_clean(v))

def plan_strict(cand_records, rg_of, rg_bytes, comp, target_seconds, seed, max_download_bytes, max_rowgroup_audio_bytes, overshoot, max_channel_share):
    """Row-group-bounded plan restricted to CLEAN row groups. Never relaxes a bound; the shortfall vs the target is reported. Returns (selected, manifest)."""
    if unknown_total(comp): raise IsolationViolation("composition contains unknown rows")
    clean = set(clean_row_groups(comp)); eligible = {k: b for k, b in rg_bytes.items() if k in clean and b <= max_rowgroup_audio_bytes}
    if not eligible: raise IsolationViolation("no clean row group within max_rowgroup_audio_bytes")
    sel, man = PL.plan_pilot_fetch(cand_records, {i: v for i, v in rg_of.items() if v in eligible}, eligible, target_seconds, seed, max_download_bytes, max_channel_share, overshoot)
    need = {tuple(x) for x in man["row_groups_needed"]}
    for k in need | {(c["unit"], c["row_group"]) for c in man["row_groups_chosen"]}:
        if k not in clean or not is_clean(comp[k]): raise IsolationViolation("planner chose a row group that is not clean: %s" % (k,))
    sel_s = sum(r["duration_sec"] for r in sel)
    man["isolation"] = {"policy": "STRICT: only row groups with zero internal_test rows (ALL internal_test rows counted) and zero unknown rows", "row_groups_total": len(comp), "row_groups_clean": len(clean), "row_groups_clean_within_cap": len(eligible),
                        "row_groups_needed": len(need), "internal_test_rows_in_needed_row_groups": sum(comp[k]["by_split"].get("internal_test", 0) for k in need), "unknown_rows": 0, "composition_of_needed": {"%s#%d" % k: comp[k] for k in sorted(need)}}
    man["pilot_target"] = {"target_seconds": target_seconds, "is_minimum": False, "selected_seconds": round(sel_s, 1), "shortfall_seconds_total": round(max(0.0, target_seconds - sel_s), 1), "note": "the target is NOT a mandatory minimum; no bound is raised to reach it"}
    man["accounting_plan"] = {"planned_audio_chunk_bytes": man["planned_download_bytes"], "max_download_bytes": max_download_bytes, "max_rowgroup_audio_bytes": max_rowgroup_audio_bytes, "overshoot": overshoot, "max_channel_share": max_channel_share}
    man["plan_fingerprint"] = sha256_obj({"fp": man["fingerprint"], "rgs": man["row_groups_needed"], "bytes": man["planned_download_bytes"]})
    return sel, man
