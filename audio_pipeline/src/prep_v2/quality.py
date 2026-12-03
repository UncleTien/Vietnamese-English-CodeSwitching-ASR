"""Record-level quality flags, redundancy (duplicate vs temporal overlap) analysis and eligibility classification.
No record is ever deleted. Two eligibility tracks (ASR training vs keyword-based sampling) and two levels (text/metadata now,
final audio after materialisation). label_source never changes eligibility; no channel cap; fallback label sources are only flagged."""
import collections, math
from .ids import parse_source_id

TEXT_ASR_INELIGIBLE = {"MISSING_TRANSCRIPT", "EMPTY_TRANSCRIPT", "INVALID_METADATA", "INVALID_DURATION", "DUPLICATE_SAMPLE_ID",
                       "MISSING_SOURCE_IDENTIFIERS", "EMPTY_AFTER_NORMALIZATION"}
TEXT_ASR_REVIEW = {"NUMBER_NEEDS_REVIEW", "SYMBOL_UNHANDLED", "ABNORMAL_CHAR", "REMAINING_UNK"}

def overlap_analysis(recs, min_seconds=0.05, major_ratio=0.5):
    """Per video: pairwise temporal overlaps. Returns {sample_id: info}. Exact duplicate = identical (start,end) in the same video;
    temporal overlap = shared seconds >= min_seconds with different boundaries (NOT necessarily a duplicate)."""
    by_vid = collections.defaultdict(list)
    for r in recs:
        p = parse_source_id(r.get("original_sample_id") or "")
        if p and r.get("sample_id"):
            by_vid[r["youtube_id"]].append((p[1] / 1000.0, p[2] / 1000.0, r["sample_id"]))
    info = {}
    for vid, items in by_vid.items():
        items.sort()
        parent = {sid: sid for _, _, sid in items}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        stat = {sid: {"max_overlap_sec": 0.0, "max_overlap_ratio": 0.0, "n_overlaps": 0, "exact_segment_dup": False} for _, _, sid in items}
        for i, (a1, b1, s1) in enumerate(items):
            for a2, b2, s2 in items[i + 1:]:
                if a2 >= b1:
                    break
                ov = min(b1, b2) - a2
                exact = (a1 == a2 and b1 == b2)
                if ov >= min_seconds or exact:
                    for (a, b, s) in ((a1, b1, s1), (a2, b2, s2)):
                        d = stat[s]; d["n_overlaps"] += 1
                        d["max_overlap_sec"] = max(d["max_overlap_sec"], ov)
                        d["max_overlap_ratio"] = max(d["max_overlap_ratio"], ov / (b - a))
                        d["exact_segment_dup"] |= exact
                    parent[find(s1)] = find(s2)
        for a, b, s in items:
            d = stat[s]; d["redundancy_group"] = (vid + "#" + find(s)) if d["n_overlaps"] else None
            d["overlap_class"] = ("EXACT_SEGMENT_DUPLICATE" if d["exact_segment_dup"] else
                                  ("OVERLAP_MAJOR" if d["max_overlap_ratio"] >= major_ratio else
                                   ("OVERLAP_MINOR" if d["n_overlaps"] else "NONE")))
            info[s] = d
    return info

def metadata_flags(r, cfg):
    f = []
    txt = r.get("raw_text")
    if txt is None:
        f.append("MISSING_TRANSCRIPT")
    elif not str(txt).strip():
        f.append("EMPTY_TRANSCRIPT")
    d = r.get("duration_sec")
    lo, hi = cfg.get("min_duration_sec", 0.0), cfg.get("max_duration_sec", 60.0)
    if d is None or not isinstance(d, (int, float)) or not math.isfinite(d) or d <= lo or d > hi:
        f.append("INVALID_DURATION")
    else:
        dr = cfg.get("documented_range_sec")
        if dr and not (dr[0] <= d <= dr[1]):
            f.append("DURATION_OUTSIDE_DOCUMENTED_RANGE")
    if not r.get("youtube_id"):
        f.append("MISSING_SOURCE_IDENTIFIERS")
    p = parse_source_id(r.get("original_sample_id") or "")
    if r.get("original_sample_id") and (not p or p[0] != r.get("youtube_id")):
        f.append("INVALID_METADATA")
    elif p and d is not None and isinstance(d, (int, float)) and abs((p[2] - p[1]) / 1000.0 - d) > 0.05:
        f.append("INVALID_METADATA")
    return f

def classify(r, qcfg, ncfg):
    """Fill eligibility fields from the flags already present on r (r['quality_flags'] is a list)."""
    flags = set(r["quality_flags"])
    reasons_asr = []
    if flags & TEXT_ASR_INELIGIBLE:
        reasons_asr = sorted(flags & TEXT_ASR_INELIGIBLE); text_asr = "INELIGIBLE"
    else:
        rev = flags & TEXT_ASR_REVIEW
        if ncfg.get("variant_reading_policy") == "needs_review" and "NUMBER_VARIANT_READING_RISK" in flags:
            rev = rev | {"NUMBER_VARIANT_READING_RISK"}
        if rev:
            reasons_asr = sorted(rev); text_asr = "NEEDS_REVIEW"
        else:
            text_asr = "ELIGIBLE"
    st = r.get("keyword_match_status")
    reasons_kw = []
    if text_asr == "INELIGIBLE":
        text_kw = "INELIGIBLE"; reasons_kw = ["ASR_INELIGIBLE"]
    elif st == "MISSING_LABEL":
        text_kw = "INELIGIBLE"; reasons_kw = ["KEYWORD_MISSING_LABEL"]
    elif st == "NO_MATCH":
        text_kw = "INELIGIBLE"; reasons_kw = ["KEYWORD_NO_MATCH"]
    elif text_asr == "NEEDS_REVIEW":
        text_kw = "NEEDS_REVIEW"; reasons_kw = ["ASR_NEEDS_REVIEW"]
    elif st in ("PARTIAL_MATCH", "AMBIGUOUS"):
        text_kw = "NEEDS_REVIEW"; reasons_kw = ["KEYWORD_" + st]
    else:
        text_kw = "ELIGIBLE"
    r["text_asr_eligibility"], r["text_keyword_eligibility"] = text_asr, text_kw
    r["asr_exclusion_reasons"], r["keyword_exclusion_reasons"] = reasons_asr, reasons_kw
    r["exclusion_reason"] = reasons_asr
    r["review_status"] = "PENDING_REVIEW" if text_asr == "NEEDS_REVIEW" else ("NOT_REQUIRED" if text_asr == "ELIGIBLE" else "NOT_APPLICABLE_INELIGIBLE")
    return r

def combine_with_audio(text_elig, audio_validation_status):
    """Final eligibility = text eligibility AND audio validation. PENDING_AUDIO_VALIDATION until audio is validated."""
    if text_elig != "ELIGIBLE":
        return text_elig
    if audio_validation_status in (None, "PENDING"):
        return "PENDING_AUDIO_VALIDATION"
    if audio_validation_status == "VALID":
        return "ELIGIBLE"
    if audio_validation_status in ("WARNING",):
        return "NEEDS_REVIEW"
    return "INELIGIBLE"   # FAILED / MISSING / INVALID
