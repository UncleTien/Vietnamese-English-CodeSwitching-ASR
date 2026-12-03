"""Storage-efficient audio store: lossless FLAC members packed into BOUNDED, deterministic shards (ZIP_STORED, FLAC is already compressed).
Reuses util.atomic_write_bytes / sha256, audio.decode_bytes, the PCM-hash convention of audio_dedup (SHA-256 of int16 PCM) and the fingerprint idea of batches.
Everything here is exercised on SYNTHETIC audio only. The FLAC ratio observed on synthetic signals says NOTHING about the real dataset (must be measured in the pilot).
Rights: building a store from REAL audio goes through rights_gate (callers pass `gate`); the store itself never downloads anything."""
import hashlib, io, json, os, shutil, threading, zipfile
import numpy as np
import soundfile as sf
from .util import atomic_write_bytes, sha256_bytes, sha256_file, sha256_obj, canonical_json, read_json, write_json
from .audio import decode_bytes

SHARD_SCHEMA = "prep_v2.flacshard/1"
FIXED_DATE = (2026, 11, 25, 0, 0, 0)

class ShardError(RuntimeError): pass

def pcm16_sha(x_int16): return hashlib.sha256(np.ascontiguousarray(x_int16, dtype="<i2").tobytes()).hexdigest()

def encode_flac(x_float_or_int16, sr=16000):
    """Lossless FLAC (PCM_16, mono). Returns (bytes, pcm_sha256). Input float32 in [-1,1] or int16."""
    x = np.asarray(x_float_or_int16)
    if x.dtype != np.int16: x = np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO(); sf.write(buf, x, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), pcm16_sha(x)

def decode_flac_int16(b):
    with sf.SoundFile(io.BytesIO(b)) as f:
        if f.format != "FLAC": raise ShardError("not FLAC: " + f.format)
        return f.read(dtype="int16", always_2d=False), f.samplerate

def verify_lossless(flac_bytes, expected_pcm_sha):
    x, sr = decode_flac_int16(flac_bytes)
    return pcm16_sha(x) == expected_pcm_sha

# ------------------------------------------------------------------ deterministic planning
def plan_shards(items, max_bytes, max_members):
    """items: [(sample_id, est_bytes, group_id)]. Deterministic: sort by (group_id, sample_id); a GROUP is never split across shards unless it alone exceeds
    the bound (then it is split in sample_id order and flagged). A member larger than max_bytes gets its own shard (flagged). Membership depends only on input."""
    by = {}
    for sid, nb, g in items: by.setdefault(g, []).append((sid, int(nb)))
    shards, cur, cb, flags = [], [], 0, []
    def flush():
        nonlocal cur, cb
        if cur: shards.append([s for s, _ in cur]); cur, cb = [], 0
    for g in sorted(by):
        mem = sorted(by[g]); gb = sum(b for _, b in mem)
        if cur and (cb + gb > max_bytes or len(cur) + len(mem) > max_members): flush()
        if gb > max_bytes or len(mem) > max_members:
            flags.append({"group": g, "reason": "GROUP_LARGER_THAN_SHARD_BOUND"})
            for sid, nb in mem:
                if cur and (cb + nb > max_bytes or len(cur) + 1 > max_members): flush()
                cur.append((sid, nb)); cb += nb
                if nb > max_bytes: flags.append({"sample_id": sid, "reason": "MEMBER_LARGER_THAN_SHARD_BOUND"}); flush()
            continue
        cur += mem; cb += gb
    flush()
    return {"shards": {f"s{i:05d}": ids for i, ids in enumerate(shards)}, "flags": flags,
            "plan_sha256": sha256_obj(shards)}

# ------------------------------------------------------------------ shard store
def shard_paths(root, name): return os.path.join(root, name + ".zip"), os.path.join(root, name + ".shard.json")

def write_shard(root, name, members, fingerprint, gate=None):
    """members: {sample_id: (flac_bytes, pcm_sha256, duration_sec)}. Atomic: zip and sidecar are written to .part then renamed; the sidecar goes LAST,
    so a shard without a valid sidecar is never trusted. Every member is re-decoded and its PCM hash checked BEFORE the shard is published."""
    if gate is not None: gate()
    os.makedirs(root, exist_ok=True)
    zp, jp = shard_paths(root, name); ent = {}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for sid in sorted(members):
            b, psha, dur = members[sid]
            if not verify_lossless(b, psha): raise ShardError(f"lossless verification failed for {sid}")
            zi = zipfile.ZipInfo(sid + ".flac", FIXED_DATE); zi.compress_type = zipfile.ZIP_STORED; zi.external_attr = 0o644 << 16
            z.writestr(zi, b); ent[sid] = {"sha256": sha256_bytes(b), "pcm_sha256": psha, "bytes": len(b), "duration_sec": round(float(dur), 5)}
    data = buf.getvalue(); atomic_write_bytes(zp, data)
    side = {"schema": SHARD_SCHEMA, "name": name, "fingerprint": fingerprint, "zip_sha256": sha256_bytes(data), "zip_bytes": len(data), "members": ent}
    cj = canonical_json(side); atomic_write_bytes(jp, cj.encode() if isinstance(cj, str) else cj)
    return side

def verify_shard(root, name, fingerprint=None, deep=True):
    """-> (ok, problems). Never trusts a file because it exists."""
    zp, jp = shard_paths(root, name); pr = []
    if not os.path.isfile(jp): return False, ["SIDECAR_MISSING"]
    if not os.path.isfile(zp): return False, ["ZIP_MISSING"]
    try: side = read_json(jp)
    except Exception: return False, ["SIDECAR_UNREADABLE"]
    if side.get("schema") != SHARD_SCHEMA: pr.append("SCHEMA")
    if fingerprint is not None and side.get("fingerprint") != fingerprint: pr.append("FINGERPRINT_MISMATCH")
    if os.path.getsize(zp) != side.get("zip_bytes"): pr.append("SIZE_MISMATCH")
    elif deep and sha256_file(zp) != side.get("zip_sha256"): pr.append("ZIP_SHA256_MISMATCH")
    if not pr and deep:
        try:
            with zipfile.ZipFile(zp) as z:
                if z.testzip(): pr.append("CRC_ERROR")
                if set(z.namelist()) != {s + ".flac" for s in side["members"]}: pr.append("MEMBERSHIP_MISMATCH")
        except zipfile.BadZipFile: pr.append("NOT_A_ZIP")
    return (not pr), pr

def read_member(root, name, sid, check=True):
    zp, jp = shard_paths(root, name)
    with zipfile.ZipFile(zp) as z: b = z.read(sid + ".flac")
    if check:
        side = read_json(jp)
        if sha256_bytes(b) != side["members"][sid]["sha256"]: raise ShardError(f"member checksum mismatch: {sid}")
    return b

def cleanup_temp(root):
    """Remove leftovers of interrupted writes (*.part and stray *.tmp). Returns removed names. Published shards are untouched."""
    gone = []
    if os.path.isdir(root):
        for n in sorted(os.listdir(root)):
            if n.endswith(".part") or n.endswith(".tmp"):
                os.unlink(os.path.join(root, n)); gone.append(n)
    return gone

def build_store(root, plan, producer, fingerprint, gate=None, stop_after=None):
    """Durable resume: shards that verify (deep) are skipped; corrupt/partial ones are rebuilt; temp files cleaned first.
    producer(sample_id) -> (flac_bytes, pcm_sha256, duration_sec). stop_after = simulate an interruption after N newly written shards."""
    if gate is not None: gate()
    os.makedirs(root, exist_ok=True); rep = {"cleaned": cleanup_temp(root), "skipped": [], "built": [], "rebuilt": [], "interrupted": False}
    n = 0
    for name, ids in sorted(plan["shards"].items()):
        ok, pr = verify_shard(root, name, fingerprint)
        if ok: rep["skipped"].append(name); continue
        if pr != ["SIDECAR_MISSING"]: rep["rebuilt"].append(name)
        for p in shard_paths(root, name):
            if os.path.exists(p): os.unlink(p)
        write_shard(root, name, {sid: producer(sid) for sid in ids}, fingerprint)
        rep["built"].append(name); n += 1
        if stop_after is not None and n >= stop_after:
            rep["interrupted"] = True; break
    return rep

# ------------------------------------------------------------------ bounded cache
class ShardCache:
    """LRU cache of EXTRACTED shard directories under a hard byte bound. A shard in use can be pinned. If one shard alone exceeds the bound the cache refuses
    (explicit error) rather than silently exceeding it. Reading never materialises more than one shard beyond the bound transiently (evict-before-extract)."""
    def __init__(self, store_root, cache_dir, max_bytes):
        self.store, self.dir, self.max = store_root, cache_dir, int(max_bytes); self.order, self.size, self.pinned = [], {}, set(); self._lock = threading.RLock(); self.hits = self.misses = self.evictions = 0; self.peak_bytes = 0   # concurrent readers share one bounded cache
        os.makedirs(cache_dir, exist_ok=True)
        for n in os.listdir(cache_dir):             # stale extractions from a crashed session are discarded, never trusted
            shutil.rmtree(os.path.join(cache_dir, n), ignore_errors=True)
    def used(self): return sum(self.size.values())
    def path(self, name): return os.path.join(self.dir, name)
    def acquire(self, name, pin=False):
        with self._lock: return self._acquire(name, pin)
    def _acquire(self, name, pin=False):
        if name in self.size:
            self.hits += 1; self.order.remove(name); self.order.append(name)
        else:
            self.misses += 1
            side = read_json(shard_paths(self.store, name)[1]); need = sum(m["bytes"] for m in side["members"].values())
            if need > self.max: raise ShardError(f"shard {name} needs {need} B > cache bound {self.max} B")
            while self.used() + need > self.max:
                ev = next((n for n in self.order if n not in self.pinned), None)
                if ev is None: raise ShardError("cache bound reached and every cached shard is pinned")
                self._evict(ev)
            tmp = self.path(name) + ".part"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
            with zipfile.ZipFile(shard_paths(self.store, name)[0]) as z: z.extractall(tmp)
            for sid, m in side["members"].items():
                if sha256_file(os.path.join(tmp, sid + ".flac")) != m["sha256"]:
                    shutil.rmtree(tmp, ignore_errors=True); raise ShardError(f"extracted member corrupt: {sid}")
            os.replace(tmp, self.path(name)); self.size[name] = need; self.order.append(name); self.peak_bytes = max(self.peak_bytes, self.used())
        if pin: self.pinned.add(name)
        return self.path(name)
    def release(self, name):
        with self._lock: self.pinned.discard(name)
    def evict(self, name):
        with self._lock: self._evict(name)
    def _evict(self, name):
        self.evictions += 1
        shutil.rmtree(self.path(name), ignore_errors=True); self.size.pop(name, None)
        if name in self.order: self.order.remove(name)
    def clear(self):
        for n in list(self.order): self.evict(n)
