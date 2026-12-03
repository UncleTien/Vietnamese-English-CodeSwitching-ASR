"""Small shared helpers: hashing, deterministic JSON/CSV/JSONL IO, logging, atomic writes."""
import csv, gzip, hashlib, io, json, logging, os, tempfile, time

def sha256_file(path, bs=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

def canonical_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def sha256_obj(obj):
    return sha256_bytes(canonical_json(obj).encode("utf-8"))

def atomic_write_bytes(path, data):
    """Write to a temp file in the same directory then os.replace (atomic on POSIX)."""
    d = os.path.dirname(os.path.abspath(path)); os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp): os.unlink(tmp)
        raise

def write_json(path, obj):
    atomic_write_bytes(path, (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"))

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def write_jsonl_gz(path, rows):
    """Deterministic gzip (mtime=0), sorted keys."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        for r in rows:
            gz.write((canonical_json(r) + "\n").encode("utf-8"))
    atomic_write_bytes(path, buf.getvalue())

def read_jsonl_gz(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def write_csv(path, header, rows):
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n"); w.writerow(header); w.writerows(rows)
    atomic_write_bytes(path, buf.getvalue().encode("utf-8"))

def get_logger(name, logfile=None):
    lg = logging.getLogger(name)
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        sh = logging.StreamHandler(); sh.setFormatter(fmt); lg.addHandler(sh)
    if logfile and not any(getattr(h, "_prep_file", False) for h in lg.handlers):
        os.makedirs(os.path.dirname(os.path.abspath(logfile)), exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8"); fh._prep_file = True
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")); lg.addHandler(fh)
    return lg

def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")
