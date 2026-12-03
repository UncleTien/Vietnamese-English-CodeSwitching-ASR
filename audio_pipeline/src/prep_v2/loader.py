"""Pure-python/numpy data loader interface for G1 tests (NO torch, NO lhotse). Mirrors the contract the pinned icefall recipe expects from Lhotse's
DynamicBucketingSampler: batches bounded by total DURATION (max_duration), deterministic given (seed, epoch), resumable from a saved cursor, bounded memory
(one batch of decoded audio + one shard in the cache), explicit failure handling. It is NOT a substitute for the Lhotse sampler: equivalence is NOT VERIFIED."""
import hashlib, random
import numpy as np
from . import flac_shards as F, features as FT

class LoaderError(RuntimeError): pass

def _key(seed, epoch, sid): return hashlib.sha256(f"{seed}|{epoch}|{sid}".encode()).hexdigest()

class DynamicBatcher:
    """cuts: [{'id','duration','shard','text'}] (train or validation ONLY: constructed with an explicit split label and refuses mixed rows).
    Bucketing: shuffle (seeded) shard order, shuffle within shard, then greedily fill batches up to max_duration (and max_cuts). Shard-local order keeps the
    bounded cache effective (at most one shard needed per batch except across a boundary)."""
    def __init__(self, cuts, split, max_duration, seed=0, max_cuts=None, shuffle=True):
        if split not in ("train", "validation"): raise LoaderError("only train/validation are loadable (internal_test is not)")
        bad = [c["id"] for c in cuts if c.get("split", split) != split]
        if bad: raise LoaderError(f"{len(bad)} cuts belong to another split (first: {bad[0]})")
        over = [c["id"] for c in cuts if c["duration"] > max_duration]
        if over: raise LoaderError(f"{len(over)} cuts longer than max_duration={max_duration}; refuse silently dropping data (first: {over[0]})")
        self.cuts, self.split, self.maxd, self.seed, self.maxc, self.shuffle = list(cuts), split, float(max_duration), seed, max_cuts, shuffle
    def epoch_batches(self, epoch):
        by = {}
        for c in self.cuts: by.setdefault(c["shard"], []).append(c)
        names = sorted(by)
        if self.shuffle: names.sort(key=lambda n: _key(self.seed, epoch, "shard:" + n))
        order = []
        for n in names:
            m = sorted(by[n], key=lambda c: c["id"])
            if self.shuffle: m.sort(key=lambda c: _key(self.seed, epoch, c["id"]))
            order += m
        batches, cur, d = [], [], 0.0
        for c in order:
            if cur and (d + c["duration"] > self.maxd or (self.maxc and len(cur) >= self.maxc)): batches.append(cur); cur, d = [], 0.0
            cur.append(c); d += c["duration"]
        if cur: batches.append(cur)
        return batches
    def iterate(self, epoch, start_batch=0):
        """Resume = pass the saved cursor (epoch, batch index). Same (seed, epoch) -> identical batches, so resuming reproduces the uninterrupted sequence."""
        for i, b in enumerate(self.epoch_batches(epoch)):
            if i >= start_batch: yield i, b

def load_batch(batch, cache, store_root, feats=True, on_error="raise"):
    """Decodes one batch from the bounded shard cache. Returns {'ids','feats' (list of [T,80]), 'feat_lens','enc_lens','audio_sec','skipped'}.
    on_error='raise' (default) or 'skip' (recorded in 'skipped', never silent)."""
    ids, fs, sk, sec = [], [], [], 0.0
    for c in batch:
        try:
            d = cache.acquire(c["shard"], pin=True)
            with open(f"{d}/{c['id']}.flac", "rb") as f: x, sr = F.decode_flac_int16(f.read())
            if sr != 16000: raise LoaderError(f"{c['id']}: sample rate {sr}")
            if abs(len(x) / sr - c["duration"]) > 0.02: raise LoaderError(f"{c['id']}: duration accounting mismatch {len(x)/sr:.3f} vs {c['duration']:.3f}")
            fs.append(FT.log_mel(x) if feats else None); ids.append(c["id"]); sec += len(x) / sr
        except Exception as e:
            if on_error == "raise": raise
            sk.append({"id": c["id"], "error": f"{type(e).__name__}: {e}"})
        finally: cache.release(c["shard"])
    fl = [int(f.shape[0]) for f in fs] if feats else []
    return {"ids": ids, "feats": fs, "feat_lens": fl, "enc_lens": [FT.encoder_frames(t) for t in fl], "audio_sec": sec, "skipped": sk}

def tokenize(sp, text):
    """sentencepiece processor (injected). Raises on <unk> so label problems are not silent."""
    ids = sp.encode(text, out_type=int)
    if sp.unk_id() in ids: raise LoaderError("<unk> in tokenised text: " + text[:40])
    return ids
