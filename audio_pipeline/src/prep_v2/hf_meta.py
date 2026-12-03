"""Metadata-only (and row-group-bounded audio) access to the pinned dataset's Parquet shards with a HARD byte-range allowlist.

Why: `HfFileSystem.open()` + `ParquetFile.read(columns=['id'])` projects the column but a read-ahead block cache can still pull neighbouring bytes (audio chunks sit next to the id chunk), and
`hf_hub_download` fetches the WHOLE ~290 MB shard. Here every network read is an explicit HTTP Range request issued only for byte windows that the Parquet FOOTER proves belong to the
requested columns; any read outside the allowlist raises BEFORE a request is made. Application-layer bytes received are counted exactly. If a server ignores `Range` (status 200) the
body is NOT read (connection closed) and RangeNotHonored is raised: that would mean a full-shard transfer, so we stop instead of calling it metadata-only.
Nothing here decides rights: audio access goes through rights_gate (RangeParquetSource.iter_unit); metadata-only id reads need no rights (as in FIX-01) and never touch the audio column."""
import io, time
from .rights_gate import require_cleared

class ForbiddenRange(RuntimeError): pass
class RangeNotHonored(RuntimeError): pass
class RangeBudgetExceeded(RuntimeError): pass
class TransientRangeError(RuntimeError): pass
class SchemaError(RuntimeError): pass

# ------------------------------------------------------------------ HTTP range source
class HttpRangeSource:
    """opener(url, headers) -> response with .status, .headers (dict-like), .read(n), .close(). Default: urllib (follows redirects; Range header is kept). No token is ever sent."""
    def __init__(self, url, opener=None, retry=5, sleeper=time.sleep, timeout=60):
        self.url, self.retry, self.sleep, self.timeout, self._size = url, retry, sleeper, timeout, None; self._opener = opener or self._urllib
        self.stats = {"requests": 0, "http_bytes_received": 0, "retries": 0}
    def _urllib(self, url, headers):
        import urllib.request
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=self.timeout)
    def _get(self, start, end_excl):
        want = end_excl - start; last = None
        for a in range(self.retry):
            try:
                resp = self._opener(self.url, {"Range": "bytes=%d-%d" % (start, end_excl - 1)}); self.stats["requests"] += 1
                if resp.status != 206:
                    try: resp.close()                                   # do NOT read the body: it could be the whole shard
                    except Exception: pass
                    raise RangeNotHonored("server answered %s (not 206) to a Range request: refusing to read the body" % resp.status)
                data = resp.read(want + 1); resp.close()
                if len(data) != want: raise RangeNotHonored("range %d-%d returned %d bytes, expected %d" % (start, end_excl - 1, len(data), want))
                total = None
                try: total = int(str(resp.headers.get("Content-Range", "")).split("/")[-1])
                except Exception: pass
                if total: self._size = total
                self.stats["http_bytes_received"] += len(data); return data
            except RangeNotHonored: raise
            except Exception as e:
                last = e; self.stats["retries"] += 1; self.sleep(min(60, 2 ** (a + 1)))
        raise TransientRangeError("range %d-%d failed after %d attempts: %r" % (start, end_excl - 1, self.retry, last))
    def size(self):
        if self._size is None: self._get(0, 1)                         # 1 byte; Content-Range tells the total size
        if self._size is None: raise RangeNotHonored("no Content-Range total in the response")
        return self._size
    def read_range(self, start, end_excl): return self._get(start, end_excl)

class BytesRangeSource:
    """In-memory source for tests (same interface); counts bytes like the HTTP one."""
    def __init__(self, data): self.data, self.stats = bytes(data), {"requests": 0, "http_bytes_received": 0, "retries": 0}
    def size(self): return len(self.data)
    def read_range(self, start, end_excl):
        self.stats["requests"] += 1; out = self.data[start:end_excl]; self.stats["http_bytes_received"] += len(out); return out

# ------------------------------------------------------------------ allowlisted file object
def merge_windows(ws):
    """Union of touching/overlapping windows (Arrow coalesces reads of ADJACENT column chunks into one range; a range spanning two allowed adjacent windows is allowed, a range spanning a gap is not)."""
    out = []
    for a, b in sorted((int(a), int(b)) for a, b in ws if b > a):
        if out and a <= out[-1][1]: out[-1] = (out[-1][0], max(out[-1][1], b))
        else: out.append((a, b))
    return out

class AllowlistedRangeFile:
    """Read-only, seekable file object over a RangeSource. read(n) is allowed ONLY if [pos, pos+n) lies inside one allowed window; the check happens BEFORE any request."""
    def __init__(self, source, size, allowed, budget_bytes):
        self.src, self._size, self.allowed, self.budget, self.pos, self.closed = source, int(size), merge_windows(allowed), int(budget_bytes), 0, False
        self.requests, self.bytes = [], 0
    def set_allowed(self, windows): self.allowed = merge_windows(windows)
    def _ok(self, s, e): return any(a <= s and e <= b for a, b in self.allowed)
    def read(self, n=-1):
        if n is None or n < 0: n = self._size - self.pos
        s, e = self.pos, min(self.pos + n, self._size)
        if e <= s: return b""
        if not self._ok(s, e): raise ForbiddenRange("read [%d,%d) is outside the allowed windows %s" % (s, e, self.allowed[:6]))
        if self.bytes + (e - s) > self.budget: raise RangeBudgetExceeded("byte budget %d exceeded (already %d, asking %d)" % (self.budget, self.bytes, e - s))
        data = self.src.read_range(s, e); self.requests.append((s, e)); self.bytes += len(data); self.pos = e; return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self._size + off); self.pos = max(0, min(self.pos, self._size)); return self.pos
    def tell(self): return self.pos
    def size(self): return self._size
    def seekable(self): return True
    def readable(self): return True
    def writable(self): return False
    def flush(self): pass
    def close(self): self.closed = True

# ------------------------------------------------------------------ footer-driven windows
def _leaf_indices(md, name):
    """Leaf column indices whose path is `name` or nested under it (a struct column such as audio{bytes,path} has leaves `audio.bytes`, `audio.path`)."""
    idx = [i for i in range(md.num_columns) if md.schema.column(i).path == name or md.schema.column(i).path.startswith(name + ".")]
    if not idx: raise SchemaError("column %r not in schema %s" % (name, [md.schema.column(i).path for i in range(md.num_columns)]))
    return idx

def has_column(md, name):
    try: _leaf_indices(md, name); return True
    except SchemaError: return False

def column_windows_by_rg(md, name):
    """{row_group: [(start, end_excl), ...]} - one window per leaf column chunk, from the footer (a dictionary page, if any, comes first)."""
    out = {}
    for rg in range(md.num_row_groups):
        ws = []
        for i in _leaf_indices(md, name):
            cc = md.row_group(rg).column(i); starts = [o for o in (cc.dictionary_page_offset if cc.has_dictionary_page else None, cc.data_page_offset) if o]
            s = min(starts); ws.append((s, s + cc.total_compressed_size))
        out[rg] = ws
    return out

def column_windows(md, name): return [w for ws in column_windows_by_rg(md, name).values() for w in ws]

def _overlap(a, b): return a[0] < b[1] and b[0] < a[1]

class SparseFooterFile:
    """pyarrow reads the last 64 KiB (fixed, not configurable) when it opens a file; on a small footer that range would also contain the end of the last data chunk. So the footer is fetched by
    EXACT length (8 tail bytes -> footer length -> footer) and everything before it is served as zeros that are never transferred and never interpreted by the footer parser."""
    def __init__(self, source, size, max_footer_bytes=8 * 2 ** 20):
        self.size_, self.pos, self.closed = int(size), 0, False; tail = source.read_range(size - 8, size)
        if tail[4:] != b"PAR1": raise SchemaError("not a Parquet file (tail magic %r)" % tail[4:])
        flen = int.from_bytes(tail[:4], "little")
        if flen > max_footer_bytes: raise RangeBudgetExceeded("footer of %d bytes exceeds %d" % (flen, max_footer_bytes))
        self.start = size - 8 - flen; self.buf = source.read_range(self.start, size - 8) + tail; self.bytes = flen + 8; self.requests = [(size - 8, size), (self.start, size - 8)]
    def read(self, n=-1):
        if n is None or n < 0: n = self.size_ - self.pos
        s, e = self.pos, min(self.pos + n, self.size_)
        if e <= s: return b""
        pre = max(0, min(e, self.start) - s); body = self.buf[max(s, self.start) - self.start: e - self.start] if e > self.start else b""
        self.pos = e; return b"\x00" * pre + body
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size_ + off); self.pos = max(0, min(self.pos, self.size_)); return self.pos
    def tell(self): return self.pos
    def size(self): return self.size_
    def seekable(self): return True
    def readable(self): return True
    def writable(self): return False
    def flush(self): pass
    def close(self): self.closed = True

def read_footer(source, size, tail_bytes=None, budget=None):
    import pyarrow.parquet as pq
    f = SparseFooterFile(source, size); return pq.read_metadata(f), f

def read_ids(source, id_col="id", forbidden=("audio",), tail_bytes=None, budget_bytes=64 * 2 ** 20):
    """METADATA-ONLY id read. Returns (ids_per_row_group, report). Proves (from the footer) that no byte of a forbidden column is inside any allowed window, then fetches ONLY the exact footer and the id
    column chunks (explicit Range requests); `ParquetFile(..., metadata=md)` prevents pyarrow's own 64 KiB tail read."""
    import pyarrow.parquet as pq
    size = source.size(); md, f1 = read_footer(source, size)
    id_w = column_windows(md, id_col); forb = {c: column_windows(md, c) for c in forbidden if has_column(md, c)}
    for c, ws in forb.items():
        if any(_overlap(w, x) for w in id_w for x in ws if x[1] > x[0]): raise ForbiddenRange("an id window overlaps forbidden column %r" % c)
    f2 = AllowlistedRangeFile(source, size, id_w, budget_bytes)
    pf = pq.ParquetFile(f2, metadata=md); per_rg = []
    for rg in range(md.num_row_groups): per_rg.append(pf.read_row_group(rg, columns=[id_col]).column(id_col).to_pylist())     # one row group at a time: bounded memory
    reqs = f1.requests + f2.requests
    rep = {"file_size": size, "num_row_groups": md.num_row_groups, "num_rows": md.num_rows, "columns": [md.schema.column(i).path for i in range(md.num_columns)], "id_chunk_bytes": [w[1] - w[0] for w in id_w],
           "forbidden_chunk_bytes": {c: sum(w[1] - w[0] for w in ws) for c, ws in forb.items()}, "footer_bytes_requested": f1.bytes, "id_read_bytes_requested": f2.bytes, "requests": reqs,
           "http_bytes_received": source.stats["http_bytes_received"], "http_requests": source.stats["requests"], "rows_per_row_group": [md.row_group(i).num_rows for i in range(md.num_row_groups)],
           "audio_bytes_per_row_group": ([sum(e - st for st, e in ws) for ws in column_windows_by_rg(md, forbidden[0]).values()] if forbidden and has_column(md, forbidden[0]) else []),
           "audio_column_read": False, "audio_chunk_ranges_requested": sum(1 for r in reqs for ws in forb.values() for x in ws if _overlap(r, x) and x[1] > x[0])}
    if rep["audio_chunk_ranges_requested"]: raise ForbiddenRange("a requested range overlaps a forbidden column chunk")
    return per_rg, rep

def row_group_table(md, id_col="id", audio_col="audio"):
    """Planning table from the footer only: per row group rows and audio chunk bytes (what a download of that row group would cost)."""
    aw = column_windows_by_rg(md, audio_col)
    return [{"row_group": i, "rows": md.row_group(i).num_rows, "audio_bytes": sum(e - st for st, e in aw[i])} for i in range(md.num_row_groups)]

# ------------------------------------------------------------------ source for the Materializer (row-group granularity)
class RangeParquetSource:
    """Same interface as HFParquetSource (list_units / read_ids / iter_unit / cleanup_unit) but built on range reads. `real_data=True` (never synthetic): audio goes through rights_gate and
    only the row groups that contain wanted ids are fetched (one row group in memory at a time; capped by max_rowgroup_audio_bytes: larger => stop, never silently truncate)."""
    real_data = True
    def __init__(self, units, source_factory, rights=None, max_rowgroup_audio_bytes=64 * 2 ** 20, id_col="id", audio_col="audio", tail_bytes=262144):
        self._units, self.factory, self.rights, self.cap, self.id_col, self.audio_col, self.tail = list(units), source_factory, rights, int(max_rowgroup_audio_bytes), id_col, audio_col, tail_bytes
        self._ids, self._rep = {}, {}; self.audio_bytes_fetched = 0
    def list_units(self): return sorted(self._units)
    def read_ids(self, unit):
        if unit not in self._ids:
            per_rg, rep = read_ids(self.factory(unit), self.id_col, (self.audio_col,), self.tail); self._ids[unit] = per_rg; self._rep[unit] = rep
        return [i for rg in self._ids[unit] for i in rg]
    def report(self, unit): return self._rep.get(unit)
    def iter_unit(self, unit, wanted):
        require_cleared(self.rights, "audio row-group read")                      # rights first: nothing below runs without the gate
        import pyarrow.parquet as pq
        self.read_ids(unit); src = self.factory(unit); size = src.size(); md, _ = read_footer(src, size, self.tail)
        idw, aw = column_windows_by_rg(md, self.id_col), column_windows_by_rg(md, self.audio_col)
        for rg, ids in enumerate(self._ids[unit]):
            hit = [i for i in ids if i in wanted]
            if not hit: continue
            abytes = sum(e - st for st, e in aw[rg]); ibytes = sum(e - st for st, e in idw[rg])
            if abytes > self.cap: raise RangeBudgetExceeded("row group %d of %s has %d audio bytes > cap %d: stopping (choose a smaller row-group plan or raise the cap explicitly)" % (rg, unit, abytes, self.cap))
            f = AllowlistedRangeFile(src, size, idw[rg] + aw[rg], abytes + ibytes)
            t = pq.ParquetFile(f, metadata=md).read_row_group(rg, columns=[self.id_col, self.audio_col]); self.audio_bytes_fetched += f.bytes
            for rid, au in zip(t.column(self.id_col).to_pylist(), t.column(self.audio_col).to_pylist()):
                if rid in wanted and au and au.get("bytes"): yield rid, au["bytes"]
    def cleanup_unit(self, unit): pass


class LocalFileRangeOpener:
    """FIXTURE opener (tests only; selected by an explicit stage argument, never by notebook CONFIG): serves `.../resolve/<revision>/<unit>` URLs from local files with real Range semantics
    (206 + Content-Range), so the whole HTTP-range path is exercised without a network."""
    def __init__(self, root, honour_range=True): self.root, self.honour = root, honour_range; self.urls = []
    def __call__(self, url, headers):
        import os
        path = os.path.join(self.root, url.split("/resolve/", 1)[1].split("/", 1)[1]); data = open(path, "rb").read(); self.urls.append(url); rng = headers.get("Range")
        class R:
            pass
        r = R(); r.closed = False
        if rng and self.honour:
            a, b = [int(x) for x in rng.split("=")[1].split("-")]; body = data[a:b + 1]; r.status = 206; r.headers = {"Content-Range": "bytes %d-%d/%d" % (a, b, len(data))}
        else: body = data; r.status = 200; r.headers = {}
        r.read = lambda n=-1, _b=body: _b if (n is None or n < 0) else _b[:n]; r.close = lambda: setattr(r, "closed", True); return r

def hf_url(repo, revision, unit): return "https://huggingface.co/datasets/%s/resolve/%s/%s" % (repo, revision, unit)
