"""Independence screen with the frozen G14 detector. usage: g6_independence_screen.py new|pool
  new : (confirmation + FLEURS eval) x new train
  pool: (confirmation + FLEURS eval) x Pool A, and Pool A x new train (training-internal)
Reads audio and ids only (no reference text, no keyword, no prediction). Writes one JSON per mode; refuses to overwrite."""
import hashlib, io, json, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "audio_pipeline/g14_src"))
from g14 import fingerprint as F

POOL_ZIP = ROOT / "audio_pipeline/outputs/g6_poolA_screen_copy/g14-poola-pcm16-flac.zip"
_Z = {}


def pcm16(x):
    import numpy as np
    return x if x.dtype == np.int16 else np.clip(np.rint(x.astype(np.float64) * 32768.0), -32768, 32767).astype("<i2")


def one(task):
    import soundfile as sf
    label, src, expected = task
    if isinstance(src, tuple):                       # (shard file extracted from the dataset zip, member, flac sha)
        shard, member, flac_sha = src
        z = _Z.get(shard) or _Z.setdefault(shard, zipfile.ZipFile(shard))
        data = z.read(member)
        assert hashlib.sha256(data).hexdigest() == flac_sha, label
        x, sr = sf.read(io.BytesIO(data), dtype="int16")
    else:
        data = src if isinstance(src, bytes) else Path(src).read_bytes()
        info = sf.info(io.BytesIO(data))
        x, sr = sf.read(io.BytesIO(data), dtype="int16" if info.subtype.startswith("PCM") else "float32")
        x = pcm16(x)
    assert sr == 16000 and x.ndim == 1 and x.any(), label
    if expected:
        assert hashlib.sha256(x.astype("<i2", copy=False).tobytes()).hexdigest() == expected, label
    return label, F.fingerprint(x)


def confirmation_tasks():
    d = ROOT / "audio_pipeline/outputs/g6_confirmation_only"
    ids = set((HERE / "confirmation_eval_ids_frozen.csv").read_text().split()[1:])
    recs = {r["sample_id"]: r for p in sorted((d / "group_records").glob("*.json")) for r in json.loads(p.read_text())["records"]}
    return [("C|" + i, str(d / "flac" / recs[i]["flac_name"]), recs[i]["pcm_sha256"]) for i in sorted(ids)]


def fleurs_tasks():
    import pyarrow.parquet as pq
    d = ROOT / "audio_pipeline/outputs/g6_fleurs_eval_only"
    rows = [json.loads(l) for l in (d / "evaluation_manifest.jsonl").read_text().splitlines() if l]
    pf = pq.ParquetFile(d / "train.parquet"); out = []
    for g in sorted({r["source_row_group"] for r in rows}):
        col = pf.read_row_group(g, columns=["audio"]).column("audio").to_pylist()
        out += [("F|" + r["sample_id"], col[r["source_row_index"]]["bytes"], r["pcm_sha256"]) for r in rows if r["source_row_group"] == g]
    return out


def new_tasks():
    rows = [json.loads(l) for l in (HERE / "train_new_qa_manifest_amendment1.jsonl").read_text().splitlines() if l]
    return [("N|" + r["sample_id"], str(ROOT / r["audio_path"]), r["pcm_sha256"]) for r in sorted(rows, key=lambda r: r["sample_id"])]


def pool_tasks():
    d = POOL_ZIP.parent / "x"
    if not d.exists():
        d.mkdir()
        with zipfile.ZipFile(POOL_ZIP) as z:
            for n in z.namelist():
                if n == "SHA256SUMS" or n.startswith("train_"):
                    assert "/" not in n and ".." not in n
                    z.extract(n, d)
    sums = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in (d / "SHA256SUMS").read_text().splitlines() if l}
    assert hashlib.sha256((d / "SHA256SUMS").read_bytes()).hexdigest() == "5fbb12aa6cacb704736b199d6189376d76115160aa4e8d0f504e166e6a8cb7de"
    for n, h in sums.items():
        if n.startswith("train_"):
            assert hashlib.sha256((d / n).read_bytes()).hexdigest() == h, n
    rows = [json.loads(l) for l in (d / "train_manifest.jsonl").read_text().splitlines() if l]
    assert len(rows) == 12597
    return [("P|" + r["sample_id"], (str(d / (r["shard"] + ".flacshard")), r["member"], r["flac_sha256"]), None) for r in sorted(rows, key=lambda r: r["sample_id"])]


def screen(pool, protected, tasks, name):
    matches = []
    for start in range(0, len(tasks), 3000):
        batch = dict(pool.map(one, tasks[start:start + 3000], chunksize=4))
        found, _ = F.find_matches({**protected, **batch})
        matches += [m for m in found if (m["a"] in protected) != (m["b"] in protected)]
        print(name, min(start + 3000, len(tasks)), "/", len(tasks), "cross matches", len(matches), flush=True)
    return matches


def main(mode):
    out = HERE / ("G6_independence_screen_%s.json" % mode)
    assert not out.exists()
    result = {"detector": "frozen G14 (BER < %s)" % F.THRESHOLD, "mode": mode, "screens": {}}
    with ProcessPoolExecutor(max_workers=3) as pool:
        ev = dict(pool.map(one, confirmation_tasks() + fleurs_tasks(), chunksize=4))
        probe = next(iter(ev.values()))
        assert F.find_matches({"a": probe, "b": probe})[0], "positive control failed"
        result["evaluation_clips"] = {"confirmation": sum(k.startswith("C|") for k in ev), "fleurs": sum(k.startswith("F|") for k in ev)}
        if mode == "new":
            t = new_tasks(); result["screens"]["evaluation_x_new_train"] = {"train_clips": len(t), "matches": screen(pool, ev, t, "eval x new")}
        else:
            P = pool_tasks(); result["screens"]["evaluation_x_pool_a"] = {"train_clips": len(P), "matches": screen(pool, ev, P, "eval x poolA")}
            pa = dict(pool.map(one, P, chunksize=4)); n = new_tasks()
            result["screens"]["pool_a_x_new_train"] = {"pool_a": len(pa), "new": len(n), "matches": screen(pool, pa, n, "poolA x new")}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print({k: len(v["matches"]) for k, v in result["screens"].items()})


if __name__ == "__main__":
    main(sys.argv[1])
