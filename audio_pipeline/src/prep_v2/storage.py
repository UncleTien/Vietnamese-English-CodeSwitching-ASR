"""Storage preflight (FIX-04). Estimates PEAK disk use for a materialisation run and FAILS FAST before any work when free space is insufficient.
Nothing about Kaggle quotas is assumed: the caller passes the measured free space (shutil.disk_usage) and, if known, the real largest shard size.
Components: final WAV, batch archives (ZIP_STORED, so ~ the WAV size), the largest source shard held at once, temporary files (.part of one WAV and
one batch archive), optional model checkpoint, dependencies, safety margin."""
import shutil

WAV_BYTES_PER_SEC = 32000          # 16 kHz * 2 bytes mono PCM16 (+44-byte header per file, negligible)

class StoragePreflightError(RuntimeError):
    def __init__(self, report):
        super().__init__(f"storage preflight FAILED: need {report['required_gb']} GB, free {report['free_gb']} GB (strategy={report['strategy']}); see report")
        self.report = report

def batch_wav_bytes(records, batch_size):
    recs = sorted(records, key=lambda r: r["sample_id"]); best = 0
    for i in range(0, len(recs), batch_size):
        best = max(best, sum((r.get("duration_sec") or 0) for r in recs[i:i + batch_size]) * WAV_BYTES_PER_SEC)
    return best

def estimate_peak(records, cfg, max_shard_bytes=None, model_bytes=0, deps_bytes=0):
    """strategy 'keep_all'   : every WAV stays on disk and every batch archive is built next to it (WAV + archives).
       strategy 'release'    : WAVs of a batch are deleted after its archive is verified (release_batch_wavs); archives stay on disk unless
                               cfg['archives_retained_on_disk'] is False (they are moved to external storage), then only one batch of each is live."""
    strategy = cfg.get("storage_strategy", "keep_all")
    secs = sum((r.get("duration_sec") or 0) for r in records)
    wav_total = secs * WAV_BYTES_PER_SEC
    bwav = batch_wav_bytes(records, cfg.get("batch_size", 100))
    archive_on = cfg.get("archive_batches", True)
    retained = cfg.get("archives_retained_on_disk", True)
    if strategy == "release":
        wav_live = bwav
        arch_live = (wav_total if retained else bwav) if archive_on else 0
    else:
        wav_live = wav_total
        arch_live = wav_total if archive_on else 0
    shard = max_shard_bytes if max_shard_bytes else cfg.get("assumed_max_shard_bytes", 350_000_000)
    temp = (bwav if archive_on else 0) + 4_000_000                     # one .part archive + one in-flight .part WAV
    comp = {"wav": wav_live, "archives": arch_live, "source_shard": shard, "temporary": temp, "model_checkpoint": model_bytes, "dependencies": deps_bytes}
    subtotal = sum(comp.values())
    margin = max(cfg.get("safety_margin_fraction", 0.10) * subtotal, cfg.get("min_free_gb", 5.0) * 1e9)
    comp["safety_margin"] = margin
    return {"strategy": strategy, "components_gb": {k: round(v / 1e9, 3) for k, v in comp.items()}, "required_gb": round((subtotal + margin) / 1e9, 3),
            "wav_total_gb": round(wav_total / 1e9, 3), "max_shard_bytes_is_assumed": not bool(max_shard_bytes), "records": len(records), "hours": round(secs / 3600, 3)}

def preflight(out_dir, records, cfg, disk_usage_fn=None, enforce=True, **kw):
    """Returns the report; raises StoragePreflightError when enforce and free < required."""
    import os
    probe = out_dir
    while not os.path.exists(probe) and probe != os.path.dirname(probe):
        probe = os.path.dirname(probe)
    free = (disk_usage_fn or shutil.disk_usage)(probe).free          # looked up at call time (patchable, never a stale default)
    rep = estimate_peak(records, cfg, **kw)
    rep.update(free_gb=round(free / 1e9, 3), ok=(free / 1e9) >= rep["required_gb"], enforced=bool(enforce))
    if enforce and not rep["ok"]:
        rep["advice"] = ("process in chunks (SPLITS / sample ranges), use storage_strategy='release' with archives moved to durable external storage, "
                         "or free disk space; nothing was started")
        raise StoragePreflightError(rep)
    return rep
