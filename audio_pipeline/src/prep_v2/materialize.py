"""Audio materialisation (resumable, idempotent, atomic, bounded retry). Source-agnostic via a small `Source` interface.

Source interface:  list_units() -> [unit]     ;   iter_unit(unit, wanted_original_ids) -> yields (original_id, audio_bytes)
                   cleanup_unit(unit) (optional; delete downloaded shard)
Never silently skips: every selected record ends in the ledger with a final status; missing ids are reported as MISSING_IN_SOURCE.

CP1 additions: lazy ledger (dry-run writes nothing), explicit run-directory policy (resume / allow_overwrite) with a run fingerprint, storage
preflight that fails fast, permission hook before the source is touched, per-batch manifests, and NO order-dependent duplicate marking (exact-audio
duplicates are resolved deterministically afterwards by audio_dedup/reconcile)."""
import json, os, shutil, signal, time
from .util import *
from . import audio as A, batches as B, storage as ST
from .ids import safe_filename
from .reconcile import reconcile_manifest, reconcile_with_report      # re-exported (historical import path)

class StorageLow(RuntimeError): pass
class TransientSourceError(RuntimeError): pass
class OutputDirNotEmpty(RuntimeError): pass

class DictSource:
    synthetic = True           # in-memory test/smoke source: never reaches real audio, so it is the ONLY kind that bypasses the rights gate
    """In-memory source for tests/smoke: units = {unit_name: {original_id: bytes}}. `fail_first` = {unit: n} raises transient errors first."""
    def __init__(self, units, fail_first=None):
        self.units = units; self.fail = dict(fail_first or {}); self.calls = collections_counter()
    def list_units(self): return sorted(self.units)
    def iter_unit(self, unit, wanted):
        self.calls[unit] += 1
        if self.fail.get(unit, 0) > 0:
            self.fail[unit] -= 1; raise TransientSourceError("HTTP 429 (simulated)")
        for oid, b in self.units[unit].items():
            if oid in wanted: yield oid, b
    def cleanup_unit(self, unit): pass

def collections_counter():
    import collections; return collections.Counter()

class Ledger:
    """Append-only JSONL ledger; the last row per sample_id is authoritative. The file/dirs are created lazily on the FIRST append (dry-run writes nothing)."""
    def __init__(self, path, ignore_existing=False):
        self.path = path; self.state = {}; self._f = None
        if os.path.exists(path) and not ignore_existing:
            for l in open(path, encoding="utf-8"):
                try:
                    r = json.loads(l); self.state[r["sample_id"]] = r
                except Exception:
                    pass          # a torn final line from a crash is ignored; that record is simply reprocessed
    def append(self, row):
        if self._f is None:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True); self._f = open(self.path, "a", encoding="utf-8")
        self._f.write(canonical_json(row) + "\n"); self._f.flush(); self.state[row["sample_id"]] = row
    def sync(self):
        if self._f: os.fsync(self._f.fileno())
    def close(self):
        if self._f: self._f.close(); self._f = None

class Materializer:
    def __init__(self, records, source, out_dir, cfg, logger=None, mapping=None, resume=True, allow_overwrite=False, fingerprint_extra=None, permission_check=None, rights=None):
        """records: manifest rows to materialise (need sample_id, original_sample_id, duration_sec). mapping: {original_id: unit} or None.
        resume=True : reuse a valid ledger of THIS run (same fingerprint); resume=False: never reuse an old ledger - a non-empty output dir needs
        allow_overwrite=True (old ledger is renamed, not deleted, old WAVs are not trusted) or a new run directory. permission_check(): called before
        the source is touched (license gate)."""
        self.recs = sorted(records, key=lambda r: r["sample_id"]); self.source = source; self.out = out_dir; self.cfg = cfg
        self.log = logger or get_logger("materialize"); self.mapping = mapping; self.permission_check = permission_check
        # RIGHTS: every source that is not explicitly synthetic is gated, whatever `permission_check` is. `rights` (RightsContext / project config with a `dataset`
        # section) is separate from `cfg` (audio settings). permission_check can only ADD a condition; it can never replace the gate.
        self.synthetic = bool(getattr(source, "synthetic", False)); self.rights = rights
        self.bs = cfg.get("batch_size", 100); self.resume = resume
        self.batch_of = {r["sample_id"]: i // self.bs for i, r in enumerate(self.recs)}
        self.by_oid = {r["original_sample_id"]: r for r in self.recs}
        self.fp = B.fingerprint(self.recs, cfg, fingerprint_extra); self.stop = False
        self.ledger_path = os.path.join(out_dir, "ledger.jsonl"); self.fp_path = os.path.join(out_dir, "run_fingerprint.json")
        nonempty = os.path.exists(self.ledger_path) or os.path.isdir(os.path.join(out_dir, "audio"))
        self.ignore_old = False
        if nonempty and not resume:
            if not allow_overwrite:
                raise OutputDirNotEmpty(f"{out_dir} already contains a ledger/audio and RESUME is False: use a new run directory or pass allow_overwrite=True "
                                        "(the old ledger is renamed, never deleted; old WAVs are not trusted and are re-created)")
            self.ignore_old = True
            self._pending_rename = True
        else:
            self._pending_rename = False
        if nonempty and resume:
            if os.path.exists(self.fp_path):
                old = read_json(self.fp_path)["fingerprint"]
                if old != self.fp:
                    raise B.FingerprintMismatch(f"{out_dir}: existing run has a different fingerprint (revision/config/selection changed); use a new run directory")
            elif os.path.exists(self.ledger_path):
                raise B.FingerprintMismatch(f"{out_dir}: ledger without run_fingerprint.json (cannot prove it belongs to this run); use a new run directory")
        self.ledger = Ledger(self.ledger_path, ignore_existing=self.ignore_old)

    # ---- helpers
    def wav_rel(self, r): return f"audio/b{self.batch_of[r['sample_id']]:05d}/{safe_filename(r['sample_id'])}.wav"
    def _released(self, r):
        mp = B.manifest_path(self.out, self.batch_of[r["sample_id"]])
        if not os.path.exists(mp): return False
        m = read_json(mp); return m.get("fingerprint") == self.fp and m.get("wav_released") and r["sample_id"] in m["ledger"] and m["ledger"][r["sample_id"]]["status"] in ("VALID", "WARNING")
    def _done(self, r):
        st = self.ledger.state.get(r["sample_id"])
        if self.ignore_old or not st or st.get("status") not in ("VALID", "WARNING"): return False
        p = os.path.join(self.out, st["wav_rel"])
        if os.path.isfile(p) and sha256_file(p) == st.get("sha256"): return True
        return self._released(r)                                       # WAV released after a verified archive: the archive, not the file, is the evidence
    def _free_gb(self): return shutil.disk_usage(self.out if os.path.exists(self.out) else os.path.dirname(os.path.abspath(self.out))).free / 1e9
    def estimate(self, bytes_per_sec=32000):
        secs = sum(r["duration_sec"] or 0 for r in self.recs)
        return {"records": len(self.recs), "hours": round(secs / 3600, 3), "wav_gb": round(secs * bytes_per_sec / 1e9, 3)}
    def request_stop(self, *a): self.stop = True; self.log.warning("stop requested; finishing current record and checkpointing")
    def checkpoint(self):
        """Write batch manifests (state COMPLETE / COMPLETE_WITH_FAILURES / INCOMPLETE). Cheap; called after each unit and at the end."""
        return B.write_batch_manifests(self.out, self.recs, self.ledger.state, self.batch_of, self.fp)
    def _rights_gate(self, what):
        if not self.synthetic:
            from .rights_gate import require_cleared
            require_cleared(self.rights, what)                            # fails closed when rights is None / wrong nesting / unresolved / unapproved
        if self.permission_check is not None: self.permission_check()
    def restore_from(self, art_dir):
        self._rights_gate("restoring batch artifacts (real audio derivatives)")
        return B.restore_from_artifacts(art_dir, self.out, self.fp, ledger_append=self.ledger.append, existing_state=self.ledger.state)

    # ---- processing of one record
    def _process(self, r, b, unit):
        base = {"sample_id": r["sample_id"], "original_sample_id": r["original_sample_id"], "source_unit": unit, "batch": self.batch_of[r["sample_id"]]}
        try:
            data, sr, info = A.decode_bytes(b)
            x, conv = A.to_target(data, sr, self.cfg.get("target_sample_rate", 16000))
            rel = self.wav_rel(r); path = os.path.join(self.out, rel)
            A.write_wav_atomic(path, x, self.cfg.get("target_sample_rate", 16000))
            v = A.validate_wav(path, r.get("duration_sec"), self.cfg)
            row = {**base, "status": v["status"], "reasons": v["reasons"] + v["warnings"], "wav_rel": rel, "sha256": v.get("sha256"), "pcm_sha256": v.get("pcm_sha256"),
                   "sample_rate": v.get("sample_rate"), "channels": v.get("channels"), "duration_sec": v.get("duration_sec"), "converted": conv,
                   "source_format": info["format"], "source_subtype": info["subtype"], "rms_dbfs": v.get("rms_dbfs"),
                   "silence_fraction": v.get("silence_fraction"), "clipping_fraction": v.get("clipping_fraction")}
            # NOTE: exact-audio duplicates are NOT marked here (that would depend on materialisation order); see audio_dedup / reconcile.
        except Exception as e:
            row = {**base, "status": "FAILED", "reasons": ["PROCESSING_ERROR:" + type(e).__name__ + ":" + str(e)[:120]], "wav_rel": None, "sha256": None}
        self.ledger.append(row)
        return row

    def _fetch_unit(self, unit, wanted):
        """Iterate a unit with bounded exponential-backoff retry on transient errors. Records already yielded are not re-processed."""
        got = set(); attempt = 0
        base, cap, limit = self.cfg.get("backoff_base_sec", 2.0), self.cfg.get("backoff_max_sec", 120.0), self.cfg.get("retry_limit", 5)
        while True:
            try:
                for oid, b in self.source.iter_unit(unit, wanted - got):
                    got.add(oid); yield oid, b
                return
            except (TransientSourceError, ConnectionError, TimeoutError) as e:
                attempt += 1
                if attempt > limit:
                    raise
                delay = min(cap, base * 2 ** (attempt - 1)); self.log.warning("unit %s transient error (%s); retry %d/%d in %.1fs", unit, e, attempt, limit, delay)
                (self.cfg.get("_sleep") or time.sleep)(delay)

    def preflight(self, todo=None, enforce=True, **kw):
        recs = todo if todo is not None else self.recs
        return ST.preflight(self.out, recs, self.cfg, enforce=enforce, **kw)

    def run(self, max_records=None, dry_run=False, install_signals=False, preflight_kwargs=None):
        todo = [r for r in self.recs if not self._done(r)]
        if max_records: todo = todo[:max_records]
        est = self.estimate()
        pf_mode = self.cfg.get("preflight", "enforce")
        pf = self.preflight(todo, enforce=False, **(preflight_kwargs or {}))
        plan = {"selected": len(self.recs), "to_process": len(todo), "estimate_all": est, "dry_run": dry_run, "storage_preflight": pf, "fingerprint": self.fp[:16]}
        if dry_run:
            self.log.info("dry-run plan (no source access, no files written): %s", plan); return plan
        self._rights_gate("audio materialisation")                    # license gate BEFORE any source access (also on resume)
        if pf_mode == "enforce" and not pf["ok"]:
            self.preflight(todo, enforce=True, **(preflight_kwargs or {}))     # raises StoragePreflightError before any work
        os.makedirs(self.out, exist_ok=True)
        if getattr(self, "_pending_rename", False):
            if os.path.exists(self.ledger_path):
                self.ledger.close(); os.replace(self.ledger_path, self.ledger_path + ".replaced-" + sha256_obj(self.fp)[:8]); self._pending_rename = False
                self.ledger = Ledger(self.ledger_path, ignore_existing=True)
        if not os.path.exists(self.fp_path):
            write_json(self.fp_path, {"fingerprint": self.fp, "audio_cfg": {k: self.cfg.get(k) for k in B.FP_AUDIO_KEYS}, "records": len(self.recs)})
        if install_signals:
            signal.signal(signal.SIGINT, self.request_stop); signal.signal(signal.SIGTERM, self.request_stop)
        wanted_all = {r["original_sample_id"] for r in todo}
        units = self.source.list_units()
        if self.mapping:
            need = {self.mapping[o] for o in wanted_all if o in self.mapping}; units = [u for u in units if u in need]
        produced, errors = set(), []
        t0 = time.time(); n = 0
        for unit in units:
            if self.stop: break
            wanted = {o for o in wanted_all if (not self.mapping) or self.mapping.get(o) == unit} - produced
            if not wanted: continue
            if self._free_gb() < self.cfg.get("min_free_gb", 5.0):
                self.ledger.sync(); self.checkpoint(); raise StorageLow(f"free disk {self._free_gb():.1f} GB < min_free_gb")
            try:
                for oid, b in self._fetch_unit(unit, wanted):
                    r = self.by_oid[oid]; self._process(r, b, unit); produced.add(oid); n += 1
                    if n % 50 == 0:
                        self.ledger.sync(); self._progress(n, len(todo), t0)
                    if self.stop: break
            except Exception as e:
                errors.append({"unit": unit, "error": type(e).__name__ + ":" + str(e)[:200]}); self.log.error("unit %s failed: %s", unit, e)
            finally:
                if hasattr(self.source, "cleanup_unit"): self.source.cleanup_unit(unit)
            self.ledger.sync(); self._progress(n, len(todo), t0); self.checkpoint()
        if not self.stop:
            for r in todo:
                if r["original_sample_id"] not in produced and not self._done(r):
                    self.ledger.append({"sample_id": r["sample_id"], "original_sample_id": r["original_sample_id"], "status": "FAILED",
                                        "reasons": ["MISSING_IN_SOURCE_OR_UNIT_FAILED"], "wav_rel": None, "sha256": None, "batch": self.batch_of[r["sample_id"]]})
        self.ledger.sync(); self.ledger.close(); self.checkpoint()
        summary = self.summary(); summary.update(plan=plan, unit_errors=errors, interrupted=self.stop)
        write_json(os.path.join(self.out, "materialization_summary.json"), summary)
        self.write_failed()
        return summary

    def _progress(self, n, total, t0):
        write_json(os.path.join(self.out, "progress.json"), {"processed_this_run": n, "to_process": total, "elapsed_sec": round(time.time() - t0, 1),
                                                              "free_gb": round(self._free_gb(), 2), "ledger_records": len(self.ledger.state)})

    def summary(self):
        import collections
        st = collections.Counter(v["status"] for v in self.ledger.state.values())
        return {"selected": len(self.recs), "ledger_records": len(self.ledger.state), "status_counts": dict(st),
                "pending_not_attempted": sum(1 for r in self.recs if r["sample_id"] not in self.ledger.state)}

    def write_failed(self):
        rows = [v for v in self.ledger.state.values() if v["status"] == "FAILED"]
        write_jsonl_gz(os.path.join(self.out, "failed_samples.jsonl.gz"), sorted(rows, key=lambda r: r["sample_id"]))
        write_csv(os.path.join(self.out, "failed_samples.csv"), ["sample_id", "original_sample_id", "reasons"], [[v["sample_id"], v["original_sample_id"], "|".join(v["reasons"])] for v in rows])
