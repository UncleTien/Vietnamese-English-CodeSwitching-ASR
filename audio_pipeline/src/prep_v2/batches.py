"""Batch checkpoints, verified archives and cross-session restore (FIX-03, FIX-05).

Three resume situations are distinct:
  1. same session            : ledger + WAV files on disk (Materializer resume; WAVs re-verified by SHA-256)
  2. after the session ended : only what was copied to durable storage survives -> restore_from_artifacts()
  3. from external storage   : same as 2, through a StorageAdapter (local directory implemented; remote upload is NOT implemented and needs approval)
A batch archive is trusted only if (a) the batch manifest says COMPLETE, (b) archive SHA-256 matches its sidecar, (c) membership equals the manifest and
(d) every member's SHA-256 matches. Writes are atomic (.part + os.replace). Fingerprint = dataset revision + master-manifest hash + audio config +
selection hash + pipeline version: artifacts from another fingerprint are refused, never merged."""
import json, os, zipfile, hashlib, io, shutil
from .util import atomic_write_bytes, canonical_json, sha256_bytes, sha256_file, write_json, read_json, sha256_obj
from . import PIPELINE_VERSION

class FingerprintMismatch(RuntimeError): pass
class ArchiveError(RuntimeError): pass

FIXED_DATE = (2026, 11, 25, 0, 0, 0)
FP_AUDIO_KEYS = ("target_sample_rate", "target_channels", "target_subtype", "duration_tolerance_sec", "min_duration_sec", "batch_size")

def fingerprint(records, cfg, extra=None):
    ex = dict(extra or {})
    return sha256_obj({"pipeline": PIPELINE_VERSION, "audio": {k: cfg.get(k) for k in FP_AUDIO_KEYS}, "extra": ex,
                       "selection": sha256_obj(sorted(r["sample_id"] for r in records))})

def batch_name(b): return f"b{b:05d}"
def manifest_path(out, b): return os.path.join(out, "batches", batch_name(b) + ".batch.json")

def write_batch_manifests(out, records, ledger_state, batch_of, fp, only=None):
    """(Re)write one manifest per batch. state: COMPLETE (all VALID/WARNING) | COMPLETE_WITH_FAILURES (terminal but some FAILED) | INCOMPLETE."""
    by = {}
    for r in sorted(records, key=lambda r: r["sample_id"]):
        by.setdefault(batch_of[r["sample_id"]], []).append(r["sample_id"])
    res = {}
    for b, sids in sorted(by.items()):
        if only is not None and b not in only: continue
        prev = read_json(manifest_path(out, b)) if os.path.exists(manifest_path(out, b)) else {}
        ent = {sid: ledger_state[sid] for sid in sids if sid in ledger_state}
        ok = [s for s, v in ent.items() if v["status"] in ("VALID", "WARNING")]
        if len(ent) < len(sids): state = "INCOMPLETE"
        elif len(ok) == len(sids): state = "COMPLETE"
        else: state = "COMPLETE_WITH_FAILURES"
        m = {"schema": "prep_v2.batch/1", "batch": b, "name": batch_name(b), "fingerprint": fp, "state": state, "samples": len(sids), "terminal": len(ent), "ok": len(ok),
             "failed": sorted(s for s, v in ent.items() if v["status"] == "FAILED"), "pending": sorted(set(sids) - set(ent)), "wav_released": bool(prev.get("wav_released")) and state == "COMPLETE",
             "ledger": {s: ent[s] for s in sorted(ent)}}
        write_json(manifest_path(out, b), m); res[b] = state
    return res

def _members(m):
    return {f"audio/{batch_name(m['batch'])}/{os.path.basename(v['wav_rel'])}": v["sha256"] for s, v in m["ledger"].items() if v["status"] in ("VALID", "WARNING")}

def verify_archive(zip_path, m, sidecar_path=None):
    """Returns (ok, problems). Does not trust the file just because it exists."""
    probs = []
    if not os.path.isfile(zip_path): return False, ["ARCHIVE_MISSING"]
    if not zipfile.is_zipfile(zip_path): return False, ["NOT_A_ZIP"]
    try:
        with zipfile.ZipFile(zip_path) as z:
            bad = z.testzip()
            if bad: probs.append("CRC_ERROR:" + bad)
            want = _members(m); got = set(z.namelist())
            if got != set(want): probs.append(f"MEMBERSHIP_MISMATCH:missing={len(set(want) - got)},extra={len(got - set(want))}")
            for n in sorted(got & set(want)):
                if sha256_bytes(z.read(n)) != want[n]: probs.append("MEMBER_SHA_MISMATCH:" + n)
    except Exception as e:
        probs.append("ZIP_READ_ERROR:" + type(e).__name__)
    if sidecar_path:
        if not os.path.exists(sidecar_path): probs.append("SIDECAR_MISSING")
        else:
            sc = read_json(sidecar_path)
            if sc.get("archive_sha256") != sha256_file(zip_path): probs.append("ARCHIVE_SHA_MISMATCH")
            if sc.get("fingerprint") != m["fingerprint"]: probs.append("FINGERPRINT_MISMATCH")
            if sc.get("batch_manifest_sha256") != sha256_obj({k: v for k, v in m.items() if k != "wav_released"}): probs.append("BATCH_MANIFEST_CHANGED_SINCE_ARCHIVE")
    return not probs, probs

def package_batch(out, b, pk_dir, allow_incomplete=False):
    """Build or verify the archive of batch b. Returns {'action': BUILT|VERIFIED_REUSED|REBUILT|SIDECAR_REWRITTEN|REFUSED_INCOMPLETE, ...}."""
    m = read_json(manifest_path(out, b)); name = batch_name(b)
    if m["state"] == "INCOMPLETE" or (m["state"] != "COMPLETE" and not allow_incomplete):
        return {"batch": b, "action": "REFUSED_INCOMPLETE", "state": m["state"], "pending": len(m["pending"]), "failed": len(m["failed"])}
    os.makedirs(pk_dir, exist_ok=True)
    write_json(os.path.join(pk_dir, name + ".batch.json"), dict(m, wav_released=False))      # self-contained artifact set: manifest travels with the archive
    zp, sc = os.path.join(pk_dir, name + ".zip"), os.path.join(pk_dir, name + ".archive.json")
    mh = sha256_obj({k: v for k, v in m.items() if k != "wav_released"})
    if os.path.exists(zp):
        ok, probs = verify_archive(zp, m, sc)
        if ok: return {"batch": b, "action": "VERIFIED_REUSED", "state": m["state"]}
        ok2, probs2 = verify_archive(zp, m, None)                    # content fine, sidecar missing/stale (interrupted packaging)?
        if ok2:
            write_json(sc, {"schema": "prep_v2.archive/1", "batch": b, "archive_sha256": sha256_file(zp), "members": _members(m), "fingerprint": m["fingerprint"], "batch_manifest_sha256": mh,
                            "state": m["state"], "pipeline_version": PIPELINE_VERSION})
            return {"batch": b, "action": "SIDECAR_REWRITTEN", "state": m["state"], "was": probs}
        action = "REBUILT"; why = probs2
    else:
        action = "BUILT"; why = []
    src_dir = os.path.join(out, "audio", name)
    part = zp + ".part"
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for arc, h in sorted(_members(m).items()):
            p = os.path.join(src_dir, os.path.basename(arc))
            if not os.path.isfile(p): os.unlink(part); raise ArchiveError(f"{name}: WAV missing for archive member {arc} (released or lost); restore it first")
            data = open(p, "rb").read()
            if sha256_bytes(data) != h: os.unlink(part); raise ArchiveError(f"{name}: WAV on disk does not match ledger SHA-256: {arc}")
            z.writestr(zipfile.ZipInfo(arc, FIXED_DATE), data)
    ok, probs = verify_archive(part, m, None)
    if not ok: os.unlink(part); raise ArchiveError(f"{name}: freshly built archive failed verification: {probs}")
    with open(part, "rb") as f: os.fsync(f.fileno())
    os.replace(part, zp)
    write_json(sc, {"schema": "prep_v2.archive/1", "batch": b, "archive_sha256": sha256_file(zp), "members": _members(m), "fingerprint": m["fingerprint"], "batch_manifest_sha256": mh,
                    "state": m["state"], "pipeline_version": PIPELINE_VERSION})
    return {"batch": b, "action": action, "state": m["state"], "replaced_because": why}

def package_all(out, pk_dir, allow_incomplete=False):
    res = []
    for f in sorted(os.listdir(os.path.join(out, "batches"))) if os.path.isdir(os.path.join(out, "batches")) else []:
        if f.endswith(".batch.json"):
            res.append(package_batch(out, int(f[1:6]), pk_dir, allow_incomplete))
    sums = {f: sha256_file(os.path.join(pk_dir, f)) for f in sorted(os.listdir(pk_dir)) if f.endswith((".zip", ".archive.json"))} if os.path.isdir(pk_dir) else {}
    if sums: write_json(os.path.join(pk_dir, "SHA256SUMS.json"), sums)
    return res

def release_batch_wavs(out, b, pk_dir):
    """Delete the WAVs of a COMPLETE batch ONLY after its archive verified; recorded in the batch manifest (resume then trusts the archive)."""
    m = read_json(manifest_path(out, b))
    if m["state"] != "COMPLETE": raise ArchiveError("only COMPLETE batches can release WAVs")
    ok, probs = verify_archive(os.path.join(pk_dir, batch_name(b) + ".zip"), m, os.path.join(pk_dir, batch_name(b) + ".archive.json"))
    if not ok: raise ArchiveError(f"archive not verified, WAVs kept: {probs}")
    n = 0
    for arc in _members(m):
        p = os.path.join(out, "audio", batch_name(b), os.path.basename(arc))
        if os.path.exists(p): os.unlink(p); n += 1
    m["wav_released"] = True; write_json(manifest_path(out, b), m)
    return n

def restore_from_artifacts(art_dir, out, expected_fp, ledger_append=None, existing_state=None):
    """Restore COMPLETE batches from verified archives (+ their batch manifests). Refuses any artifact with a different fingerprint.
    Returns report. ledger_append(row) is called for each restored sample whose ledger row is missing."""
    rep = {"restored_batches": [], "skipped": [], "rejected": []}
    existing_state = existing_state or {}
    for f in sorted(os.listdir(art_dir)):
        if not f.endswith(".archive.json"): continue
        name = f[:-len(".archive.json")]; sc = read_json(os.path.join(art_dir, f)); b = sc["batch"]
        if sc.get("fingerprint") != expected_fp:
            raise FingerprintMismatch(f"{name}: artifact fingerprint differs from this run (revision/config/selection changed); refusing to restore")
        mp = os.path.join(art_dir, name + ".batch.json")
        m = read_json(mp) if os.path.exists(mp) else read_json(manifest_path(art_dir, b)) if os.path.exists(manifest_path(art_dir, b)) else None
        if m is None: rep["rejected"].append((name, "BATCH_MANIFEST_MISSING")); continue
        if m["state"] != "COMPLETE": rep["skipped"].append((name, "NOT_COMPLETE:" + m["state"])); continue
        ok, probs = verify_archive(os.path.join(art_dir, name + ".zip"), m, os.path.join(art_dir, f))
        if not ok: rep["rejected"].append((name, probs)); continue
        with zipfile.ZipFile(os.path.join(art_dir, name + ".zip")) as z:
            for arc in sorted(_members(m)):
                dst = os.path.join(out, arc.replace("audio/", "audio/", 1))
                if os.path.exists(dst) and sha256_file(dst) == _members(m)[arc]: continue
                atomic_write_bytes(dst, z.read(arc))
        os.makedirs(os.path.join(out, "batches"), exist_ok=True)
        write_json(manifest_path(out, b), dict(m, wav_released=False))
        for s, row in m["ledger"].items():
            if s not in existing_state and ledger_append: ledger_append(row)
        rep["restored_batches"].append(name)
    return rep

class StorageAdapter:
    """Durable-storage seam. Only LocalDirAdapter is implemented. Remote targets (Kaggle Dataset / Hugging Face) are intentionally NOT implemented:
    uploading audio needs separate approval and a license decision."""
    def push(self, local_path, rel): raise NotImplementedError
    def pull(self, rel, local_path): raise NotImplementedError
    def list(self): raise NotImplementedError

class LocalDirAdapter(StorageAdapter):
    def __init__(self, root): self.root = root; os.makedirs(root, exist_ok=True)
    def push(self, local_path, rel):
        dst = os.path.join(self.root, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        part = dst + ".part"; shutil.copyfile(local_path, part); os.replace(part, dst)
        if sha256_file(dst) != sha256_file(local_path): raise ArchiveError("adapter copy checksum mismatch: " + rel)
        return dst
    def pull(self, rel, local_path):
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True); shutil.copyfile(os.path.join(self.root, rel), local_path)
    def list(self): return sorted(os.listdir(self.root))

class RemoteAdapterNotApproved(StorageAdapter):
    def __init__(self, kind): self.kind = kind
    def _no(self, *a, **k): raise PermissionError(f"{self.kind} upload/download of audio is NOT implemented/approved: license is LICENSE_UNRESOLVED and uploading needs separate approval")
    push = pull = list = _no
