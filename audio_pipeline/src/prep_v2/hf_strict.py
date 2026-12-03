"""Strict, budgeted range reader for the pilot (G1.3 v2). Builds on hf_meta (allowlisted Range reads) and adds: (1) cumulative byte METERS per category (metadata / audio) that reserve BEFORE a request is sent and are never reset
(retries and repeated reads count), (2) READER-LEVEL isolation: before ANY audio request every row group about to be read is re-checked (allowed set, no internal_test row, live id->split recheck, layout identity vs the planned
evidence); a violation raises before the network is touched. Application-layer bytes only - not total network traffic."""
import collections, time, urllib.parse, urllib.request
from . import hf_meta as H
from .rights_gate import require_cleared
from .strict_pilot import IsolationViolation, is_clean

class BudgetStop(BaseException): pass          # BaseException: HttpRangeSource's retry loop catches Exception only, so a budget stop is never retried

class ByteMeter:
    """Cumulative, never reset. reserve() raises BudgetStop BEFORE the request if the cap could be exceeded."""
    def __init__(self, caps): self.caps, self.used, self.reserved_requests = dict(caps), collections.Counter(), collections.Counter()
    def reserve(self, cat, n):
        if self.used[cat] + n > self.caps[cat]: raise BudgetStop("%s cap %d B would be exceeded (used %d, request %d)" % (cat, self.caps[cat], self.used[cat], n))
        self.reserved_requests[cat] += 1
    def add(self, cat, n): self.used[cat] += n

class BudgetedOpener:
    UA = "g13v2-pilot/1 (public dataset; no token)"
    def __init__(self, meter, category, inner=None): self.meter, self.cat, self.inner, self.log = meter, category, inner, []
    def __call__(self, url, headers):
        a, b = headers["Range"].split("=")[1].split("-"); want = int(b) - int(a) + 1; self.meter.reserve(self.cat, want)
        resp = self.inner(url, headers) if self.inner else urllib.request.urlopen(urllib.request.Request(url, headers={**headers, "User-Agent": self.UA}), timeout=60)
        rec = {"unit": url.split("/resolve/", 1)[1].split("/", 1)[1], "range": headers["Range"], "want": want, "status": resp.status, "content_range": (resp.headers.get("Content-Range") if resp.headers else None), "bytes_read": 0, "category": self.cat}
        self.log.append(rec); orig = resp.read; m = self.meter
        def rd(n=-1, _o=orig, _r=rec): d = _o(n); _r["bytes_read"] += len(d); m.add(_r["category"], len(d)); return d
        resp.read = rd; return resp

def accounting(meter, openers, planned_audio_bytes):
    log = [r for o in openers for r in o.log]; byu = collections.defaultdict(list)
    for r in log:
        a, b = r["range"].split("=")[1].split("-"); byu[r["unit"]].append((int(a), int(b) + 1, r["bytes_read"]))
    union = 0; repeated_requests = 0
    for u, iv in byu.items():
        cov = []
        for s0, e0, nb in iv:                                                       # request order: a request whose interval overlaps bytes already received is a repeated read
            if any(s0 < ce and cs < e0 for cs, ce in cov): repeated_requests += 1
            cov.append((s0, e0))
        merged = []
        for s0, e0 in sorted(cov):
            if merged and s0 <= merged[-1][1]: merged[-1] = (merged[-1][0], max(merged[-1][1], e0))
            else: merged.append((s0, e0))
        union += sum(e0 - s0 for s0, e0 in merged)
    total = sum(r["bytes_read"] for r in log); audio = [r for r in log if r["category"] == "audio"]
    return {"planned_audio_chunk_bytes": planned_audio_bytes, "audio_bytes_received_application_layer": meter.used["audio"], "metadata_bytes_received_application_layer": meter.used["metadata"], "requests_audio": len(audio), "requests_metadata": len(log) - len(audio),
            "repeated_range_bytes": max(0, total - union), "repeated_ranges": repeated_requests, "audio_caps": {k: v for k, v in meter.caps.items()}, "all_206": bool(log) and all(r["status"] == 206 for r in log),
            "note": "application-layer bytes; NOT total network traffic (TLS/headers/socket buffers add to it); a retry that failed before any body was read costs 0 here and is counted in the sources' retries; repeated bytes = bytes received for ranges overlapping bytes already received"}

class StrictRangeParquetSource(H.RangeParquetSource):
    """Audio goes through audio_factory (metered 'audio'); id/footer reads through meta_factory (metered 'metadata'). iter_unit refuses any row group that is not allowed/clean BEFORE any request."""
    def __init__(self, units, meta_factory, audio_factory, rights, composition, allowed_row_groups, split_of, expected_layout, max_rowgroup_audio_bytes):
        super().__init__(units, meta_factory, rights=rights, max_rowgroup_audio_bytes=max_rowgroup_audio_bytes)
        self.audio_factory, self.comp, self.allowed, self.split_of, self.expected, self.rg_reads, self.isolation_checks = audio_factory, composition, set(allowed_row_groups), split_of, expected_layout, [], 0
    def _check_row_group(self, unit, rg):
        k = (unit, rg); c = self.comp.get(k)
        if c is None: raise IsolationViolation("row group %s has no known composition: failing closed" % (k,))
        if k not in self.allowed: raise IsolationViolation("row group %s is not in the planned allowed set" % (k,))
        if not is_clean(c): raise IsolationViolation("row group %s is not clean (composition %s)" % (k, c))
        ids = self._ids[unit][rg]                                                  # live ids read in the metadata phase: independent recheck of every row's split
        bad = [i for i in ids if self.split_of.get(i) not in ("train", "validation")]
        if bad: raise IsolationViolation("row group %s contains %d row(s) that are not train/validation at the reader-level recheck" % (k, len(bad)))
        self.isolation_checks += 1
    def iter_unit(self, unit, wanted):
        require_cleared(self.rights, "audio row-group read")                      # rights first
        self.read_ids(unit)
        todo = [rg for rg, ids in enumerate(self._ids[unit]) if any(i in wanted for i in ids)]
        for rg in todo: self._check_row_group(unit, rg)                           # ALL checks happen before the first request for this unit
        msrc = self.factory(unit); import pyarrow.parquet as pq                      # (the metadata source is created only after every isolation check passed)
        size = msrc.size(); md, _ = H.read_footer(msrc, size)                 # footer re-read = METADATA category
        src = self.audio_factory(unit)                                                                     # audio windows only through the AUDIO-metered source
        idw, aw = H.column_windows_by_rg(md, self.id_col), H.column_windows_by_rg(md, self.audio_col)
        for rg in todo:
            exp = self.expected.get((unit, rg)); abytes = sum(e - s for s, e in aw[rg])
            if exp is not None and (exp[0] != md.row_group(rg).num_rows or exp[1] != abytes): raise IsolationViolation("live layout of %s#%d differs from the verified evidence (rows/audio bytes): revision/layout drift" % (unit, rg))
            if abytes > self.cap: raise H.RangeBudgetExceeded("row group %d of %s has %d audio bytes > cap %d" % (rg, unit, abytes, self.cap))
            f = H.AllowlistedRangeFile(src, size, idw[rg] + aw[rg], abytes + sum(e - s for s, e in idw[rg])); self.rg_reads.append((unit, rg))
            t = pq.ParquetFile(f, metadata=md).read_row_group(rg, columns=[self.id_col, self.audio_col]); self.audio_bytes_fetched += f.bytes
            for rid, au in zip(t.column(self.id_col).to_pylist(), t.column(self.audio_col).to_pylist()):
                if rid in wanted and au and au.get("bytes"): yield rid, au["bytes"]
