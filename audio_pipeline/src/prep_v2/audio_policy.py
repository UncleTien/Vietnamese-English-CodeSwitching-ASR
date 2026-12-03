"""Technical-audio WARNING / FAILURE policy (FIX-08). Maps ledger outcomes to a manifest effect with explicit reason codes.
  OK      : eligible (acceptable warnings are kept as AUDIO_WARN_* quality flags)
  REVIEW  : NEEDS_REVIEW (excluded from training CSV until a human/rule resolves it)
  EXCLUDE : INELIGIBLE for training use (record stays in the manifest with its reason)
Audio that is unverified/failed never reaches the training CSV."""
ACCEPTABLE = {"DURATION_DRIFT"}                                   # 0.02-0.15 s off metadata: flagged, accepted
REVIEW = {"ABNORMAL_SILENCE"}                                     # mostly silent (likely wrong segment)
# Valid technical conversions to the target format (stereo->mono, down-sampling to 16 kHz, float/24-bit -> PCM16) are NOT warnings: they only add
# AUDIO_NOTE_* flags and keep eligibility. Up-sampling from a rate below 16 kHz is different (bandwidth-limited audio) -> review.
CLIPPING_REVIEW_FRACTION = 0.01                                   # >=1% samples at full scale -> review; 0.1%..1% -> accepted+flagged

FAIL_MAP = {"MISSING_IN_SOURCE_OR_UNIT_FAILED": "AUDIO_MISSING_SOURCE", "FILE_MISSING": "AUDIO_FILE_MISSING", "FILE_TOO_SMALL": "AUDIO_CORRUPTED",
            "ALL_SILENT": "AUDIO_ALL_SILENT", "EMPTY_OR_TOO_SHORT": "AUDIO_EMPTY_OR_TOO_SHORT", "DURATION_MISMATCH": "AUDIO_DURATION_MISMATCH",
            "WRONG_SAMPLE_RATE": "AUDIO_WRONG_FORMAT", "WRONG_CHANNELS": "AUDIO_WRONG_FORMAT", "WRONG_BIT_DEPTH": "AUDIO_WRONG_FORMAT", "NOT_WAV": "AUDIO_WRONG_FORMAT"}

def fail_code(reason):
    if reason.startswith("PROCESSING_ERROR") or reason.startswith("DECODE_ERROR"):
        return "AUDIO_CORRUPTED_OR_UNDECODABLE"
    return FAIL_MAP.get(reason.split(":")[0], "AUDIO_FAILED_" + reason.split(":")[0])

def classify(row, cfg=None):
    """row = ledger row. Returns dict(audio_validation_status, effect, flags, reasons)."""
    cfg = cfg or {}
    st = row.get("status")
    if st == "FAILED" or st not in ("VALID", "WARNING"):
        rs = sorted({fail_code(r) for r in (row.get("reasons") or ["UNKNOWN"])})
        return {"audio_validation_status": "FAILED", "effect": "EXCLUDE", "flags": [], "reasons": rs}
    flags, reasons = [], []
    codes = {r.split(":")[0] for r in (row.get("reasons") or [])}
    conv = row.get("converted") or {}
    notes = []
    if conv.get("downmixed"):
        notes.append("AUDIO_NOTE_STEREO_TO_MONO")
    if conv.get("resampled"):
        sr = conv.get("source_sample_rate") or 0
        if sr and sr < 16000:
            reasons.append("AUDIO_REVIEW_UPSAMPLED_NARROWBAND")      # source below 16 kHz: no content above its Nyquist
        else:
            notes.append("AUDIO_NOTE_RESAMPLED_TO_16K")
    if row.get("source_subtype") not in (None, "PCM_16"):
        notes.append("AUDIO_NOTE_BIT_DEPTH_TO_PCM16")
    thr = cfg.get("clipping_review_fraction", CLIPPING_REVIEW_FRACTION)
    for c in sorted(codes):
        if c == "CLIPPING_INDICATOR":
            if (row.get("clipping_fraction") or 0) >= thr:
                reasons.append("AUDIO_REVIEW_CLIPPING_SEVERE")
            else:
                flags.append("AUDIO_WARN_CLIPPING_INDICATOR")
        elif c in ACCEPTABLE:
            flags.append("AUDIO_WARN_" + c)
        elif c in REVIEW:
            reasons.append("AUDIO_REVIEW_" + c.replace("AUDIO_", ""))
        elif c.startswith("EXACT_AUDIO_DUPLICATE"):
            continue                                              # handled deterministically by audio_dedup (never by materialisation order)
        else:
            reasons.append("AUDIO_REVIEW_UNKNOWN_WARNING_" + c)  # unknown warning => conservative
    status = "WARNING" if (flags or reasons) else "VALID"             # conversion notes alone keep VALID
    return {"audio_validation_status": status, "effect": "REVIEW" if reasons else "OK", "flags": sorted(set(flags + notes)), "reasons": reasons}
