"""Deterministic batch plans: uniform and keyword-balanced (protocol g3_protocol_v1). stdlib only."""
import collections, math, random, statistics
from g3 import metrics as M

def n_frames(n_samples): return (n_samples + 80) // 160

def cut_batches(order, dur, max_frames):
    out, cur, longest = [], [], 0
    for i in order:
        T = n_frames(dur[i])
        if cur and (len(cur) + 1) * max(longest, T) > max_frames: out.append(cur); cur, longest = [], 0
        cur.append(i); longest = max(longest, T)
    if cur: out.append(cur)
    return out

def batches_from_multiset(ids, dur, seed, max_frames, bucket=1000):
    rnd = random.Random(seed); ids = list(ids); rnd.shuffle(ids); out = []
    for s in range(0, len(ids), bucket):
        part = sorted(ids[s:s + bucket], key=lambda i: (-dur[i], i))
        out += cut_batches(part, dur, max_frames)
    rnd.shuffle(out)
    return out

def uniform_epoch(rows, seed, max_frames):
    dur = {r["sample_id"]: r["num_samples"] for r in rows}
    return batches_from_multiset(sorted(dur), dur, seed, max_frames)

def keyword_weights(rows, clusters, cap=3.0, channel_cap=1.5):
    """-> (weights {id: w>=1}, info). rows: TRAIN manifest rows; clusters: list of lists of train sample ids (near-duplicate components)."""
    strict = {}
    for r in rows:
        toks = r["text"].split(); strict[r["sample_id"]] = sorted({k for k in r["normalized_target_words"] if M.count_strict(toks, k) > 0})
    f = collections.Counter(k for ks in strict.values() for k in ks)
    f_ref = statistics.median([f[k] for ks in strict.values() for k in ks])
    w = {i: (min(cap, max(1.0, max(math.sqrt(f_ref / f[k]) for k in ks))) if ks else 1.0) for i, ks in strict.items()}
    size = {i: len(c) for c in clusters for i in c}
    w = {i: 1.0 + (v - 1.0) / size.get(i, 1) for i, v in w.items()}
    dur = {r["sample_id"]: r["num_samples"] for r in rows}; chan = collections.defaultdict(list)
    for r in rows: chan[r.get("channel_id") or r["sample_id"]].append(r["sample_id"])
    total_dur = sum(dur.values()); clipped = set()
    for _ in range(5):
        total_w = sum(w[i] * dur[i] for i in w); changed = False
        for c, ids in chan.items():
            base = sum(dur[i] for i in ids); limit = channel_cap * base / total_dur
            got = sum(w[i] * dur[i] for i in ids)
            if got / total_w > limit * (1 + 1e-9):
                excess = got - base; allowed = max(0.0, (limit * (total_w - got)) / (1 - limit) - base)
                if excess > 0:
                    scale = max(0.0, min(1.0, allowed / excess))
                    for i in ids: w[i] = 1.0 + (w[i] - 1.0) * scale
                    changed = True; clipped.add(c)
        if not changed: break
    return w, {"f_ref": f_ref, "keyword_types": len(f), "utterances_upweighted": sum(v > 1.0 + 1e-9 for v in w.values()), "max_weight": max(w.values()), "mean_weight": sum(w.values()) / len(w),
               "channels_clipped": len(clipped), "strict": strict, "f": dict(f)}

def systematic(ids, weights, m, rnd):
    order = list(ids); rnd.shuffle(order); total = sum(weights[i] for i in order); step = total / m; x = rnd.random() * step; out = []; acc = 0.0
    for i in order:
        acc += weights[i]
        while x < acc and len(out) < m: out.append(i); x += step
    return out

def kbs_epoch(rows, weights, seed, max_frames, n_steps):
    """same number of optimizer steps as the uniform epoch of the same seed."""
    dur = {r["sample_id"]: r["num_samples"] for r in rows}; ids = sorted(dur)
    total = sum(dur.values()); W = sum(weights[i] for i in ids); mean = sum(weights[i] * dur[i] for i in ids) / W; m = int(round(total / mean))
    for _ in range(50):
        draws = systematic(ids, weights, m, random.Random(seed * 1009 + 7)); b = batches_from_multiset(draws, dur, seed, max_frames)
        if len(b) >= n_steps: return b[:n_steps]
        m = int(m * (1 + max(0.005, (n_steps - len(b)) / n_steps))) + 1
    raise RuntimeError("could not reach the uniform step count")

def exposure(rows, batches_by_epoch, info):
    dur = {r["sample_id"]: r["num_samples"] for r in rows}; c = collections.Counter(i for ep in batches_by_epoch for b in ep for i in b)
    kw = collections.Counter()
    for i, n in c.items():
        for k in info["strict"][i]: kw[k] += n
    bands = {"1-4": (1, 4), "5-19": (5, 19), ">=20": (20, 10 ** 9)}; epochs = len(batches_by_epoch)
    return {"epochs": epochs, "steps": sum(len(e) for e in batches_by_epoch), "utterance_draws": sum(c.values()), "unique_utterances": len(c), "audio_seconds": round(sum(dur[i] * n for i, n in c.items()) / 16000, 1),
            "max_draws_of_one_utterance": max(c.values()), "draw_count_histogram": dict(sorted(collections.Counter(c.values()).items())),
            "keyword_exposure_per_type_per_epoch_by_train_frequency": {name: round(sum(kw[k] for k, n in info["f"].items() if a <= n <= b) / max(1, sum(1 for n in info["f"].values() if a <= n <= b)) / epochs, 3) for name, (a, b) in bands.items()}}
