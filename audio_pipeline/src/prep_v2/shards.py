"""Source shard access + shard-to-record mapping VERIFICATION. A mapping is never invented: it is only marked VERIFIED when every id read
from the shards matches the pinned snapshot (membership, uniqueness, and global row index == shard offset + position)."""
import collections, os, time

def validate_shard_mapping(units, read_ids, snapshot_rows):
    """units: ordered list of shard names (dataset order). read_ids(unit) -> list of original ids in file order.
    snapshot_rows: [{'id','_row_idx'}]. Returns report dict incl. mapping {original_id: (unit, row_in_unit)} (only if verified)."""
    snap = {r["id"]: r["_row_idx"] for r in snapshot_rows}
    mapping, issues, offset = {}, [], 0
    per_unit = {}
    seen = collections.Counter()
    for u in units:
        ids = read_ids(u); per_unit[u] = len(ids)
        for i, oid in enumerate(ids):
            seen[oid] += 1
            if oid not in snap: issues.append(("ID_NOT_IN_SNAPSHOT", u, oid)); continue
            if snap[oid] != offset + i: issues.append(("ROW_INDEX_MISMATCH", u, oid, snap[oid], offset + i))
            mapping[oid] = (u, i)
        offset += len(ids)
    dup = [o for o, c in seen.items() if c > 1]
    missing = [o for o in snap if o not in seen]
    if dup: issues.append(("DUPLICATE_ID_ACROSS_SHARDS", len(dup)))
    if missing: issues.append(("SNAPSHOT_ID_NOT_IN_ANY_SHARD", len(missing)))
    ok = not issues and len(mapping) == len(snap)
    return {"verified": ok, "units": len(units), "rows_in_units": offset, "snapshot_rows": len(snap), "mapped": len(mapping), "rows_per_unit": per_unit,
            "issues_sample": issues[:20], "n_issues": len(issues), "mapping": mapping if ok else None}

class MetadataOnlyReadError(RuntimeError):
    """A metadata-only (id column) read could not be satisfied without downloading audio. NEVER silently falls back to a full shard download."""
class MetadataBudgetExceeded(MetadataOnlyReadError): pass

class _CountingFile:
    """File-object wrapper that counts bytes read and aborts when the metadata-only budget is exceeded (fail-safe against accidental full downloads)."""
    def __init__(self, f, budget):
        self._f, self.budget, self.bytes_read = f, budget, 0
    def read(self, *a):
        data = self._f.read(*a); self.bytes_read += len(data)
        if self.bytes_read > self.budget:
            raise MetadataBudgetExceeded(f"metadata-only read exceeded {self.budget} bytes (would download audio); aborted")
        return data
    def __getattr__(self, n): return getattr(self._f, n)
    def __enter__(self): return self
    def __exit__(self, *a): self._f.close()

class HFParquetSource:
    """Pinned-revision parquet shard source for Kaggle/Colab (needs pyarrow + huggingface_hub; NOT exercised locally with real data).
    Two strictly separated capabilities:
      * read_ids(unit)  : METADATA ONLY. HTTP range reads of the `id` column (footer + id column chunks), byte-budgeted. No license needed, and it
                          NEVER falls back to downloading the shard: failure raises MetadataOnlyReadError.
      * iter_unit/_download : AUDIO. Blocked (PermissionError) unless audio_permission=True, i.e. the license/permission gate was answered.
    `opener`/`pq_module` are injectable for tests (mocked network)."""
    real_data = True
    def __init__(self, repo_id, revision, token=None, cache_dir="/kaggle/working/_hf_shards", prefix="data/train-", suffix=".parquet", sleeper=time.sleep, retry=5,
                 audio_permission=False, max_metadata_bytes=64_000_000, opener=None, pq_module=None, rights=None):
        assert len(revision) == 40, "pass the FULL revision hash"
        self.repo, self.rev, self.token, self.cache, self.prefix, self.suffix, self.sleep, self.retry = repo_id, revision, token, cache_dir, prefix, suffix, sleeper, retry
        self.audio_permission = bool(audio_permission); self.rights = rights; self.max_metadata_bytes = max_metadata_bytes; self._opener = opener; self._pq = pq_module
        self._files = None
    def _require_permission(self, what):
        if not self.audio_permission:
            raise PermissionError(f"{what} blocked: LICENSE_UNRESOLVED (audio_permission=False). Only metadata-only reads of the `id` column are allowed.")
        from .rights_gate import require_cleared
        require_cleared(self.rights, what)          # audio_permission=True alone is NOT enough: a cleared rights context (project `dataset` section) is also required
    def list_units(self):
        if self._files is None:
            from huggingface_hub import HfApi
            fs = HfApi(token=self.token).list_repo_files(self.repo, repo_type="dataset", revision=self.rev)
            self._files = sorted(f for f in fs if f.startswith(self.prefix) and f.endswith(self.suffix))
        return self._files
    def _download(self, unit):
        self._require_permission("shard download")
        from huggingface_hub import hf_hub_download
        from .materialize import TransientSourceError
        last = None
        for a in range(self.retry):
            try:
                return hf_hub_download(self.repo, unit, repo_type="dataset", revision=self.rev, token=self.token, local_dir=self.cache)
            except Exception as e:      # 429 / network
                last = e; self.sleep(min(120, 2 ** (a + 1)))
        raise TransientSourceError(f"download failed for {unit}: {last}")
    def read_ids(self, unit):
        """Metadata-only. Raises MetadataOnlyReadError / MetadataBudgetExceeded; never downloads the shard."""
        pq = self._pq
        if pq is None:
            import pyarrow.parquet as pq
        opener = self._opener
        if opener is None:
            from huggingface_hub import HfFileSystem
            fs = HfFileSystem(token=self.token); opener = lambda path: fs.open(path, "rb")
        try:
            with _CountingFile(opener(f"datasets/{self.repo}@{self.rev}/{unit}"), self.max_metadata_bytes) as f:
                return pq.ParquetFile(f).read(columns=["id"]).column("id").to_pylist()
        except MetadataOnlyReadError:
            raise
        except Exception as e:
            raise MetadataOnlyReadError(f"metadata-only range read of the `id` column failed for {unit}: {type(e).__name__}: {e}. "
                                        "No fallback to a full shard download is performed.") from e
    def iter_unit(self, unit, wanted):
        self._require_permission("audio read")
        import pyarrow.parquet as pq
        path = self._download(unit)
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=64, columns=["id", "audio"]):
            for rid, au in zip(batch.column("id").to_pylist(), batch.column("audio").to_pylist()):
                if rid in wanted and au and au.get("bytes"):
                    yield rid, au["bytes"]
    def cleanup_unit(self, unit):
        p = os.path.join(self.cache, unit)
        if os.path.exists(p): os.unlink(p)
