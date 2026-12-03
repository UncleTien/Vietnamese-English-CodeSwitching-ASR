"""Shared helpers for Dataset Research v2 (stdlib only; sentencepiece/soundfile where noted)."""
import csv, gzip, json, os, re, unicodedata, zipfile, ast, hashlib, io

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)                       # research/dataset_v2
REPO = os.path.dirname(os.path.dirname(V2))      # repo root
OUT = os.path.join(V2, "outputs")
FIG = os.path.join(V2, "figures")
CFG = json.load(open(os.path.join(V2, "config.json"), encoding="utf-8"))
SNAPSHOT = os.path.join(OUT, "cache", "code_switch_OM_metadata_snapshot.jsonl.gz")

def sha256_file(p, bs=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()

def write_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False)

def write_csv(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def load_snapshot():
    rows = []
    with gzip.open(SNAPSHOT, "rt", encoding="utf-8") as f:
        for l in f:
            rows.append(json.loads(l))
    return rows

def load_old_manifest():
    """Old Data Preparation v1 manifest read straight from the (unchanged) ZIP."""
    zp = os.path.join(REPO, CFG["old_manifest_zip"])
    assert sha256_file(zp) == CFG["old_manifest_zip_sha256"], "data_preparation_v1.zip changed!"
    with zipfile.ZipFile(zp) as z:
        out = {}
        for n in ["manifest_all.csv", "train.csv", "validation.csv", "test.csv"]:
            out[n] = list(csv.DictReader(io.TextIOWrapper(z.open(n), encoding="utf-8-sig")))
    return out

def parse_list_str(s):
    try:
        v = ast.literal_eval(s)
        return list(v) if isinstance(v, (list, tuple)) else None
    except Exception:
        return None

# ---------- text normalisation used for comparisons (analysis only) ----------
_punct = re.compile(r"[^\w\s'-]", re.UNICODE)
def cmp_norm(t):
    """NFC + casefold + strip punctuation + collapse whitespace (comparison only)."""
    t = unicodedata.normalize("NFC", t or "").casefold()
    t = _punct.sub(" ", t.replace("-", " "))
    return re.sub(r"\s+", " ", t).strip()

def tokens(t):
    return cmp_norm(t).split()

def pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def video_channel_map(rows):
    """youtube_id -> most common NON-empty channel name (rows with empty channel inherit it). Also returns inconsistency stats."""
    import collections
    c = collections.defaultdict(collections.Counter)
    for r in rows:
        if r.get("channel"):
            c[r["youtube_id"]][r["channel"]] += 1
    m = {v: cc.most_common(1)[0][0] for v, cc in c.items()}
    multi = sum(1 for cc in c.values() if len(cc) > 1)
    return m, {"videos_with_>1_distinct_nonempty_channel": multi, "rows_empty_channel": sum(1 for r in rows if not r.get("channel")),
               "empty_channel_rows_recoverable_from_same_video": sum(1 for r in rows if not r.get("channel") and r["youtube_id"] in m),
               "videos_with_no_channel_value": len({r["youtube_id"] for r in rows} - set(m))}
