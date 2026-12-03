"""Native Lhotse (1.33.0) loading of an exported G1.4 directory (flat: <split>_sNNNNN.flacshard + .shard.json + manifests), with real transcripts. Sampler = shard-aware strategy B (pilot): one extracted shard at a time."""
import collections, hashlib, json, os, shutil
import numpy as np
from prep_v2 import flac_shards as F

SR = 16000

def make_view(export, view):
    """Symlink view giving prep_v2.flac_shards its <name>.zip naming without copying (the export keeps a non-archive extension so that Kaggle does not auto-extract it)."""
    shutil.rmtree(view, ignore_errors=True); os.makedirs(view)
    for f in os.listdir(export):
        if f.endswith(".flacshard"):
            n = f[:-len(".flacshard")]; os.symlink(os.path.abspath(os.path.join(export, f)), os.path.join(view, n + ".zip")); os.symlink(os.path.abspath(os.path.join(export, n + ".shard.json")), os.path.join(view, n + ".shard.json"))
    return view

def cutset(rows, path_of):
    from lhotse import CutSet, Recording, RecordingSet, SupervisionSegment, SupervisionSet
    from lhotse.audio import AudioSource
    recs, sups = [], []
    for r in rows:
        s, n = r["sample_id"], int(r["num_samples"])
        recs.append(Recording(id=s, sources=[AudioSource(type="file", channels=[0], source=path_of(s))], sampling_rate=SR, num_samples=n, duration=n / SR))
        sups.append(SupervisionSegment(s, s, 0.0, n / SR, text=r["text"], language="vi-en"))
    cs = CutSet.from_manifests(RecordingSet.from_recordings(recs), SupervisionSet.from_segments(sups)); cs = cs.to_eager() if cs.is_lazy else cs
    from lhotse.qa import validate_recordings_and_supervisions
    validate_recordings_and_supervisions(RecordingSet.from_recordings(recs), SupervisionSet.from_segments(sups))
    return cs

def sampler(cuts, max_duration, seed, shuffle=True, num_buckets=2):
    from lhotse.dataset import DynamicBucketingSampler, SimpleCutSampler
    if len(cuts) < 2 * num_buckets: return SimpleCutSampler(cuts, max_duration=max_duration, shuffle=shuffle, seed=seed)
    return DynamicBucketingSampler(cuts, max_duration=max_duration, shuffle=shuffle, num_buckets=num_buckets, buffer_size=1000, drop_last=False, seed=seed)

def order_of(shards, seed): return sorted(shards, key=lambda n: hashlib.sha256(("%s|%s" % (seed, n)).encode()).hexdigest())

def epoch(view, rows, cache_dir, cache_bytes, workers, max_duration, seed, sp, extract_check=False):
    """One full epoch over `rows` with on-the-fly Fbank. extract_check: compare each extracted FLAC's PCM hash with the manifest."""
    import time, torch, soundfile as sf
    from lhotse import Fbank, FbankConfig
    from lhotse.dataset import K2SpeechRecognitionDataset, OnTheFlyFeatures
    from g14.core import encoder_frames
    by = {r["sample_id"]: r for r in rows}; shards = collections.defaultdict(list)
    for r in rows: shards[r["shard"]].append(r)
    cache = F.ShardCache(view, cache_dir, cache_bytes); res = collections.Counter(); seen = []; audio = 0.0; t0 = time.time()
    for n in order_of(shards, seed):
        d = cache.acquire(n, pin=True)
        try:
            for r in shards[n]:
                p = os.path.join(d, r["sample_id"] + ".flac")
                with sf.SoundFile(p) as f: res["num_samples_mismatch"] += f.frames != r["num_samples"]
                if extract_check:
                    x, _ = sf.read(p, dtype="int16"); res["pcm_hash_mismatch"] += F.pcm16_sha(x) != r["pcm16_sha256"]
            cuts = cutset(shards[n], lambda s, d=d: os.path.join(d, s + ".flac"))
            ds = K2SpeechRecognitionDataset(input_strategy=OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80))), return_cuts=True)
            kw = dict(multiprocessing_context="fork") if workers else {}
            for b in torch.utils.data.DataLoader(ds, sampler=sampler(cuts, max_duration, seed), batch_size=None, num_workers=workers, **kw):
                sup = b["supervisions"]; ids = [c.recording.id for c in sup["cut"]]; x = b["inputs"]; seen += ids; res["batches"] += 1
                res["nonfinite_batches"] += not bool(torch.isfinite(x).all()) or x.shape[-1] != 80
                for i, s in enumerate(ids):
                    nf = int(sup["num_frames"][i]); exp = (by[s]["num_samples"] + 80) // 160; res["frame_mismatch"] += abs(nf - exp) > 1
                    y = sp.encode(sup["text"][i], out_type=int); res["bad_token_ids"] += (not y) or any(t <= sp.unk_id() or t >= sp.get_piece_size() for t in y) or sup["text"][i] != by[s]["text"]
                    res["target_longer_than_encoder"] += len(y) > encoder_frames(by[s]["num_samples"]); audio += by[s]["num_samples"] / SR
        finally: cache.release(n)
    wall = time.time() - t0
    out = {k: int(res[k]) for k in ("batches", "num_samples_mismatch", "pcm_hash_mismatch", "nonfinite_batches", "frame_mismatch", "bad_token_ids", "target_longer_than_encoder")}
    out.update(workers=workers, cuts=len(seen), expected=len(rows), coverage_each_sample_once=sorted(seen) == sorted(by), shards=len(shards), audio_seconds=round(audio, 1), wall_seconds=round(wall, 2), audio_seconds_per_second=round(audio / wall, 1) if wall else None, cache_peak_bytes=cache.peak_bytes, cache_bound=cache_bytes)
    cache.clear()
    return out

def determinism_and_resume(rows, max_duration, seed, stop_after=7):
    """Metadata-only: the sampler never opens audio."""
    cuts = cutset(rows, lambda s: "/nonexistent/%s.flac" % s)
    mk = lambda: sampler(cuts, max_duration, seed, num_buckets=min(10, max(2, len(rows) // 40)))
    ids = lambda b: [c.recording.id for c in b]
    a = [ids(b) for b in mk()]; b2 = [ids(b) for b in mk()]; k = min(stop_after, max(1, len(a) // 2)); s = mk(); it = iter(s); head = [ids(next(it)) for _ in range(k)]; state = s.state_dict(); s2 = mk(); s2.load_state_dict(state); tail = [ids(b) for b in s2]
    return {"batches": len(a), "same_seed_identical": a == b2, "interrupted_after": k, "resume_identical": head + tail == a, "coverage_each_sample_once": sorted(x for q in a for x in q) == sorted(r["sample_id"] for r in rows)}

def invalid_samples(tmp):
    """Each defect must RAISE when loaded through the same dataset class (nothing may be silently skipped)."""
    from lhotse import Fbank, FbankConfig
    from lhotse.dataset import K2SpeechRecognitionDataset, OnTheFlyFeatures
    import soundfile as sf
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    good = os.path.join(tmp, "good.bin"); sf.write(good, (np.random.default_rng(0).standard_normal(32000) * 1000).astype(np.int16), SR, format="FLAC", subtype="PCM_16")
    corrupt = os.path.join(tmp, "corrupt.bin"); open(corrupt, "wb").write(open(good, "rb").read()[:40] + b"\x00" * 100)
    ds = K2SpeechRecognitionDataset(input_strategy=OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80))), return_cuts=True)
    def raises(path, n):
        try: ds[cutset([{"sample_id": "x", "num_samples": n, "text": "A"}], lambda s: path)]
        except Exception: return True
        return False
    try: ds[cutset([{"sample_id": "x", "num_samples": 32000, "text": "A"}], lambda s: good)]; control = True
    except Exception: control = False
    out = {"control_valid_sample_loads": control, "corrupted_audio_raises": raises(corrupt, 32000), "missing_file_raises": raises(os.path.join(tmp, "absent.bin"), 32000), "wrong_num_samples_raises": raises(good, 64000)}
    shutil.rmtree(tmp, ignore_errors=True)
    return out
