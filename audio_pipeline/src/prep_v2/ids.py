"""Stable identifiers: sample_id, channel_id. Row index is NEVER used as an identifier."""
import hashlib, re, unicodedata

def parse_source_id(i):
    """Official id format `<youtube_id>_<start_ms>_<end_ms>` (youtube ids may contain '_')."""
    try:
        v, a, b = str(i).rsplit("_", 2)
        a, b = int(a), int(b)
        return (v, a, b) if v and 0 <= a < b else None
    except Exception:
        return None

def derived_segment_id(youtube_id, yt_start, yt_end):
    """Deterministic fallback id from source identifying fields (milliseconds)."""
    return f"{youtube_id}_{int(round(float(yt_start) * 1000))}_{int(round(float(yt_end) * 1000))}"

def assign_sample_ids(records):
    """Return list of (sample_id, id_source, flags). Prefers official `id` when present AND unique; otherwise a derived id.
    Colliding ids get flag DUPLICATE_SAMPLE_ID on every later occurrence and a disambiguating suffix `~dupN` (never silent)."""
    out, seen = [], {}
    counts = {}
    for r in records:
        if r.get("id"):
            counts[r["id"]] = counts.get(r["id"], 0) + 1
    for r in records:
        flags = []
        oid = r.get("id")
        if oid and counts.get(oid, 0) == 1:
            sid, src = str(oid), "official_id"
        elif oid:
            n = seen.get(oid, 0); seen[oid] = n + 1
            sid = str(oid) if n == 0 else f"{oid}~dup{n}"
            src = "official_id_duplicated"
            if n > 0:
                flags.append("DUPLICATE_SAMPLE_ID")
        elif r.get("youtube_id") and r.get("yt_start") is not None and r.get("yt_end") is not None:
            sid, src = derived_segment_id(r["youtube_id"], r["yt_start"], r["yt_end"]), "derived_from_source_fields"
            n = seen.get(sid, 0); seen[sid] = n + 1
            if n > 0:
                sid = f"{sid}~dup{n}"; flags.append("DUPLICATE_SAMPLE_ID")
        else:
            sid, src = None, "unresolvable"; flags.append("MISSING_SOURCE_IDENTIFIERS")
        out.append((sid, src, flags))
    return out

def channel_key(name):
    t = unicodedata.normalize("NFC", name or "").strip().casefold()
    return re.sub(r"\s+", " ", t)

def channel_id_from_name(name):
    k = channel_key(name)
    return ("ch_" + hashlib.sha1(k.encode("utf-8")).hexdigest()[:12]) if k else None

def safe_filename(sample_id):
    """Filesystem-safe name derived from sample_id (ids contain only [A-Za-z0-9_-~] in practice; others are percent-escaped)."""
    return re.sub(r"[^A-Za-z0-9_.~-]", lambda m: "%%%02X" % ord(m.group(0)), sample_id)
