"""Final eligibility reconciliation after audio materialisation (FIX-02 / FIX-08). Returns NEW rows; inputs, raw_text, target_words, split and
source metadata are never changed. Every non-ELIGIBLE audio outcome carries a reason code in `exclusion_reason` (ASR) / `keyword_exclusion_reasons`."""
import collections
from . import audio_policy as AP, audio_dedup as AD

def reconcile_with_report(master_rows, ledger_state, cfg=None, dedup=True):
    cfg = cfg or {}
    by_id = {r["sample_id"]: r for r in master_rows}
    dec = AD.resolve(by_id, AD.exact_duplicate_groups(ledger_state)) if dedup else {}
    out, rep = [], collections.Counter()
    for r in master_rows:
        n = dict(r); n["quality_flags"] = list(r.get("quality_flags") or []); n["exclusion_reason"] = list(r.get("exclusion_reason") or [])
        n["keyword_exclusion_reasons"] = list(r.get("keyword_exclusion_reasons") or [])
        s = ledger_state.get(r["sample_id"])
        text_asr, text_kw = r["text_asr_eligibility"], r["text_keyword_eligibility"]
        if not s:
            n["asr_training_eligibility"] = "PENDING_AUDIO_VALIDATION" if text_asr == "ELIGIBLE" else text_asr
            n["keyword_sampling_eligibility"] = "PENDING_AUDIO_VALIDATION" if text_kw == "ELIGIBLE" else text_kw
            out.append(n); rep["no_audio_attempt"] += 1; continue
        c = AP.classify(s, cfg)
        n["materialization_status"] = "MATERIALIZED" if c["audio_validation_status"] != "FAILED" else "FAILED"
        n["audio_validation_status"] = c["audio_validation_status"]
        n["audio_path"] = s.get("wav_rel"); n["audio_checksum"] = s.get("sha256"); n["sample_rate"] = s.get("sample_rate"); n["channels"] = s.get("channels")
        n["quality_flags"] = sorted(set(n["quality_flags"]) | set(c["flags"]))
        effect, reasons = c["effect"], list(c["reasons"])
        d = dec.get(r["sample_id"])
        if d:
            n["quality_flags"] = sorted(set(n["quality_flags"]) | {d["reason"]})
            if d["decision"] == "QUARANTINE":
                effect = "REVIEW" if effect == "OK" else effect; reasons.append(d["reason"])
            elif d["decision"] == "EXCLUDE_TRAIN_COPY":
                effect = "EXCLUDE"; reasons.append(d["reason"])
        def final(text_elig, reasons_field):
            if text_elig != "ELIGIBLE":
                return text_elig
            if effect == "EXCLUDE":
                n[reasons_field] = sorted(set(n[reasons_field]) | set(reasons)); return "INELIGIBLE"
            if effect == "REVIEW":
                n[reasons_field] = sorted(set(n[reasons_field]) | set(reasons)); return "NEEDS_REVIEW"
            return "ELIGIBLE"
        n["asr_training_eligibility"] = final(text_asr, "exclusion_reason")
        n["keyword_sampling_eligibility"] = final(text_kw, "keyword_exclusion_reasons")
        if n["asr_training_eligibility"] == "NEEDS_REVIEW" and text_asr == "ELIGIBLE": n["review_status"] = "PENDING_REVIEW"
        rep["asr:" + n["asr_training_eligibility"]] += 1
        for x in reasons: rep["reason:" + x] += 1
        for x in c["flags"]: rep["flag:" + x] += 1
        if d: rep["dup:" + d["decision"]] += 1
        out.append(n)
    report = {"counts": dict(sorted(rep.items())), "exact_duplicate_groups": len({d["group"] for d in dec.values()}), "exact_duplicate_members": len(dec),
              "cross_split_groups": len({d["group"] for d in dec.values() if d["decision"] != "FLAG"}),
              "near_duplicate_audio": "NOT_ASSESSED (needs fingerprinting; temporal-overlap groups are tracked separately in the text stage)",
              "claim": "A PCM-hash match proves an exact duplicate; no match does NOT prove speaker-disjointness or leakage-freeness."}
    return out, report

def reconcile_manifest(master_rows, ledger_state, cfg=None, dedup=True):
    return reconcile_with_report(master_rows, ledger_state, cfg, dedup)[0]
