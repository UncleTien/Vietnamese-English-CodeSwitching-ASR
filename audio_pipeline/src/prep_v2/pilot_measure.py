"""Pilot measurements that need the pinned stack (native Lhotse, optionally kaldifeat). Imported lazily by the pilot stage (venv python); never imported by the dependency-light modules.
It MEASURES and REPORTS; it applies no quality threshold and excludes nothing. Provisional pilot sampler = B (shard-aware): iterate shards in a seeded order and use the native Lhotse
DynamicBucketingSampler INSIDE each shard, so at most one shard is extracted at a time and the cache bound cannot be exceeded. A and C are not implemented for execution: their batch composition
and LRU cache misses are SIMULATED from metadata (no audio) with the same native sampler, so the choice is evidence-based but only for the pilot (production sampler stays open)."""
import collections, hashlib, json, os, resource, time
import numpy as np
from . import flac_shards as F

SR = 16000

def _pct(a, qs=(50, 95, 99)): return {("p%d" % q if q != 50 else "median"): float(np.percentile(a, q)) for q in qs} if len(a) else {}

def _cut_set(items, path_of, text_of):
    from lhotse import CutSet, Recording, RecordingSet, SupervisionSegment, SupervisionSet
    from lhotse.audio import AudioSource
    recs, sups = [], []
    for sid, n_samples in items:
        recs.append(Recording(id=sid, sources=[AudioSource(type="file", channels=[0], source=path_of(sid))], sampling_rate=SR, num_samples=int(n_samples), duration=n_samples / SR))
        sups.append(SupervisionSegment(sid, sid, 0.0, n_samples / SR, text=text_of(sid), language="vi-en"))
    return CutSet.from_manifests(RecordingSet.from_recordings(recs), SupervisionSet.from_segments(sups))

def _sampler(cuts, max_duration, seed, shuffle=True):
    # lhotse 1.33.0: DynamicBucketingSampler asserts num_buckets > 1 and <= len(cuts) (estimate_duration_buckets); a shard with a single cut falls back to the native SimpleCutSampler
    from lhotse.dataset import DynamicBucketingSampler, SimpleCutSampler
    if len(cuts) < 2: return SimpleCutSampler(cuts, max_duration=max_duration, shuffle=shuffle, seed=seed)
    return DynamicBucketingSampler(cuts, max_duration=max_duration, shuffle=shuffle, num_buckets=2, buffer_size=1000, drop_last=False, seed=seed)

def _batches(sampler): return [[c.recording.id for c in b] for b in sampler]

def _lru_misses(shard_sequence, capacity_shards):
    cache, miss = [], 0
    for s in shard_sequence:
        if s in cache: cache.remove(s); cache.append(s)
        else:
            miss += 1; cache.append(s)
            if len(cache) > capacity_shards: cache.pop(0)
    return miss

def simulate_strategies(plan, by, durations, seed, max_duration, cache_bytes, shard_bytes, window=2):
    """Metadata-only simulation of A (global), B (shard-aware), C (window of `window` shards): batch composition + LRU shard misses under the cache bound."""
    shards = sorted(plan["shards"]); where = {s: n for n, v in plan["shards"].items() for s in v}; cap = max(1, int(cache_bytes // max(1, max(shard_bytes.values()))))
    order = sorted(shards, key=lambda n: hashlib.sha256(("%s|%s" % (seed, n)).encode()).hexdigest())
    mk = lambda ids: _cut_set([(s, int(durations[s] * SR)) for s in ids], lambda s: "/nonexistent/%s.flac" % s, lambda s: "X")
    seqs = {"A_global": _batches(_sampler(mk(list(where)), max_duration, seed)), "B_shard_aware": [b for n in order for b in _batches(_sampler(mk(plan["shards"][n]), max_duration, seed))],
            "C_window%d" % window: [b for i in range(0, len(order), window) for b in _batches(_sampler(mk([s for n in order[i:i + window] for s in plan["shards"][n]]), max_duration, seed))]}
    out = {}
    for k, bs in seqs.items():
        seen = [s for b in bs for s in b]; ch = [len({by[s].get("channel_id") for s in b}) for b in bs]; vd = [len({by[s]["youtube_id"] for s in b}) for b in bs]
        kw = [sum(1 for s in b if by[s].get("target_words")) / len(b) for b in bs]
        need = [[where[s] for s in b] for b in bs]; seq = [x for b in need for x in dict.fromkeys(b)]
        out[k] = {"batches": len(bs), "coverage_each_sample_once": sorted(seen) == sorted(where), "mean_distinct_channels_per_batch": float(np.mean(ch)), "mean_distinct_videos_per_batch": float(np.mean(vd)),
                  "mean_keyword_fraction_per_batch": float(np.mean(kw)), "shards_per_batch_mean": float(np.mean([len(set(n)) for n in need])), "lru_shard_misses_at_bound": _lru_misses(seq, cap), "cache_capacity_shards": cap}
    out["note"] = "SIMULATED from metadata with the native sampler; LRU over the shards each batch needs; no audio read. Production sampler is NOT decided by this."
    return out

def real_pass(ctx, workers, max_duration, bpe_path=None):
    """Execute strategy B for real: bounded ShardCache, native Lhotse loader, on-the-fly Fbank. Returns throughput + I/O + coverage."""
    import torch
    from lhotse import Fbank, FbankConfig
    from lhotse.dataset import K2SpeechRecognitionDataset, OnTheFlyFeatures
    plan, store, by = ctx["plan"], ctx["store"], ctx["by"]; cache = F.ShardCache(store, os.path.join(ctx["workdir"], "cache_m%d" % workers), ctx["cache_bytes"]); seed = ctx["seed"]
    order = sorted(plan["shards"], key=lambda n: hashlib.sha256(("%s|%s" % (seed, n)).encode()).hexdigest()); durs = {}; seen = []; audio = 0.0; nb = 0; ch = []; t0 = time.time(); c0 = time.process_time(); r0 = resource.getrusage(resource.RUSAGE_SELF)
    import soundfile as sf
    for n in order:
        d = cache.acquire(n, pin=True)
        try:
            items = []
            for sid in plan["shards"][n]:
                with sf.SoundFile(os.path.join(d, sid + ".flac")) as f: items.append((sid, f.frames))
            cuts = _cut_set(items, lambda s, d=d: os.path.join(d, s + ".flac"), lambda s: "X")
            ds = K2SpeechRecognitionDataset(input_strategy=OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80))), return_cuts=True)
            kw = dict(multiprocessing_context="fork") if workers else {}
            for b in torch.utils.data.DataLoader(ds, sampler=_sampler(cuts, max_duration, seed), batch_size=None, num_workers=workers, **kw):
                ids = [c.recording.id for c in b["supervisions"]["cut"]]; seen += ids; nb += 1; ch.append(len({by[s].get("channel_id") for s in ids})); audio += sum(by[s]["duration_sec"] for s in ids)
        finally: cache.release(n)
    wall = time.time() - t0; r1 = resource.getrusage(resource.RUSAGE_SELF)
    return {"workers": workers, "wall_seconds": round(wall, 3), "audio_seconds": round(audio, 2), "throughput_audio_sec_per_sec": round(audio / wall, 2) if wall else None, "batches": nb,
            "process_cpu_seconds": round(time.process_time() - c0, 3), "coverage_each_sample_once": sorted(seen) == sorted(s for v in plan["shards"].values() for s in v), "mean_distinct_channels_per_batch": float(np.mean(ch)) if ch else None,
            "cache": {"hits": cache.hits, "misses": cache.misses, "evictions": cache.evictions, "peak_bytes": cache.peak_bytes, "bound": ctx["cache_bytes"]}, "cache_bound_held": cache.peak_bytes <= ctx["cache_bytes"],
            "max_rss_kb": r1.ru_maxrss, "block_in": r1.ru_inblock - r0.ru_inblock, "block_out": r1.ru_oublock - r0.ru_oublock, "cpu_count": os.cpu_count()}

def feature_comparison(ctx, n_clips=40):
    """Lhotse Fbank vs kaldifeat Fbank on pilot audio (same waveform, same config as the recipe/inference). Reports frame counts and the element-wise |diff| distribution (mean/median/p95/p99/max). PROPOSED thresholds stay unapproved."""
    import soundfile as sf
    from lhotse import Fbank, FbankConfig
    try:
        import kaldifeat, torch
    except Exception as e: return {"kaldifeat_available": False, "reason": repr(e)}
    opts = kaldifeat.FbankOptions(); opts.device = torch.device("cpu"); opts.frame_opts.dither = 0; opts.frame_opts.snip_edges = False; opts.frame_opts.samp_freq = SR; opts.mel_opts.num_bins = 80; opts.mel_opts.high_freq = -400
    kf = kaldifeat.Fbank(opts); ex = Fbank(FbankConfig(num_mel_bins=80)); ids = sorted(s for v in ctx["plan"]["shards"].values() for s in v); ids = ids[:: max(1, len(ids) // n_clips)][:n_clips]
    where = {s: n for n, v in ctx["plan"]["shards"].items() for s in v}; cache = F.ShardCache(ctx["store"], os.path.join(ctx["workdir"], "cache_feat"), ctx["cache_bytes"]); diffs, per_clip, frames_equal = [], [], True
    for s in ids:
        d = cache.acquire(where[s]); x, sr = sf.read(os.path.join(d, s + ".flac"), dtype="float32"); a = np.asarray(ex.extract(x, sr)); b = kf([torch.from_numpy(x)])[0].numpy()
        frames_equal &= a.shape == b.shape
        if a.shape == b.shape: dd = np.abs(a - b).ravel(); diffs.append(dd); per_clip.append(float(dd.mean()))
    allv = np.concatenate(diffs) if diffs else np.array([])
    return {"kaldifeat_available": True, "clips": len(ids), "frames_and_shape_equal_all": bool(frames_equal), "elements": int(allv.size), "mean_abs": float(allv.mean()) if allv.size else None, **_pct(allv),
            "max_abs": float(allv.max()) if allv.size else None, "worst_clip_mean_abs": max(per_clip) if per_clip else None, "proposed_thresholds": {"mean_le": 0.05, "p99_le": 0.5, "status": "PROPOSED, NOT APPROVED"}}

def measure_pilot(ctx, max_duration=30.0, workers=(0, 2), do_features=True):
    plan, by = ctx["plan"], ctx["by"]; store = ctx["store"]
    sizes = {n: sum(m["bytes"] for m in json.load(open(F.shard_paths(store, n)[1]))["members"].values()) for n in plan["shards"]}
    durations = {s: by[s]["duration_sec"] for v in plan["shards"].values() for s in v}
    out = {"strategy_simulation": simulate_strategies(plan, by, durations, ctx["seed"], max_duration, ctx["cache_bytes"], sizes), "shard_bytes": sizes, "provisional_strategy": "B_shard_aware",
           "provisional_strategy_basis": "bounds the cache to one extracted shard and keeps native sampling inside a shard; simulated A/C results above are the comparison; NOT a production decision"}
    out["real_B"] = {("workers%d" % w): real_pass(ctx, w, max_duration) for w in workers}
    if do_features: out["feature_comparison"] = feature_comparison(ctx)
    return out
