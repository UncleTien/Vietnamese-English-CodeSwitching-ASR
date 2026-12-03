"""Strict loader for the UNCOMPRESSED minimal pilot manifest `pilot_manifest_min.jsonl` (G1.3 v5). stdlib only. The file is read as bytes, its SHA-256 is compared with the PINNED hash BEFORE anything is parsed (a corrupted or
truncated file is therefore rejected on the hash alone; the structural checks below are a second line of defence and are exercised separately in tests), then parsed strictly: UTF-8 without BOM, LF line endings, no blank lines,
final newline, every line a JSON object, no duplicate `original_sample_id`, row count equal to the pinned count. There is no gzip support and no fallback to another filename or format."""
import hashlib, json

class ManifestError(ValueError): pass

def load_min_manifest(path, expected_sha256, expected_rows=None):
    """-> list of row dicts, or raises ManifestError. `expected_sha256` is REQUIRED (no unverified loading)."""
    if not expected_sha256 or len(expected_sha256) != 64: raise ManifestError("a pinned SHA-256 is required: refusing to load an unverified manifest")
    try: raw = open(path, "rb").read()
    except OSError as e: raise ManifestError("manifest unreadable: %r" % (e,))
    got = hashlib.sha256(raw).hexdigest()
    if got != expected_sha256: raise ManifestError("manifest sha256 %s != pinned %s" % (got, expected_sha256))
    return parse_min_manifest(raw, expected_rows)

def parse_min_manifest(raw, expected_rows=None):
    """Structural parsing of the manifest bytes (called after the hash check; also usable on its own in tests)."""
    if raw[:2] == b"\x1f\x8b": raise ManifestError("gzip data: the v5 manifest must be the UNCOMPRESSED jsonl")
    if raw[:3] == b"\xef\xbb\xbf": raise ManifestError("UTF-8 BOM")
    if not raw: raise ManifestError("empty manifest")
    if not raw.endswith(b"\n"): raise ManifestError("truncated: no final newline")
    if b"\r" in raw: raise ManifestError("CR characters: LF line endings only")
    try: text = raw.decode("utf-8")
    except UnicodeDecodeError as e: raise ManifestError("not valid UTF-8: %s" % e)
    rows, seen = [], set()
    for n, line in enumerate(text[:-1].split("\n"), 1):
        if not line: raise ManifestError("blank line at %d" % n)
        try: r = json.loads(line)
        except ValueError as e: raise ManifestError("line %d is not valid JSON: %s" % (n, e))
        if not isinstance(r, dict): raise ManifestError("line %d is not a JSON object" % n)
        oid = r.get("original_sample_id")
        if not isinstance(oid, str) or not oid: raise ManifestError("line %d has no original_sample_id" % n)
        if oid in seen: raise ManifestError("duplicate original_sample_id at line %d" % n)
        seen.add(oid); rows.append(r)
    if expected_rows is not None and len(rows) != expected_rows: raise ManifestError("%d records != pinned %d" % (len(rows), expected_rows))
    return rows
