#!/usr/bin/env python3
"""G4-E1 / E3 runner (local CPU, frozen protocol g4_protocol_v1). Development data only; no benchmark, no internal_test.
usage (isolated env with torch+lhotse+k2):
  LH_PYTHON -I interp_run.py features DATA_DIR WORK          build and hash-check features (validation shards + FLEURS dev)
  LH_PYTHON -I interp_run.py make WORK FAMILY ALPHA SOURCE   write the interpolated checkpoint (refuses to overwrite)
  LH_PYTHON -I interp_run.py decode WORK CKPT|A0 TAG         greedy decode of validation + FLEURS dev"""
import glob, hashlib, io, json, os, sys, tarfile, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); TF = os.path.dirname(os.path.dirname(HERE)); REPO = os.path.dirname(os.path.dirname(TF))
for p in ("audio_pipeline/src", "audio_pipeline/g3_src", "audio_pipeline/scripts/g3", "research/runtime_verification/scripts", "research/training_feasibility/scripts"): sys.path.insert(0, os.path.join(REPO, p))
import numpy as np, torch
PROTO_P = os.path.join(REPO, "audio_pipeline/config/g4_protocol_v1.json"); PROTO = json.load(open(PROTO_P))
SCR = os.environ["G4_SCRATCH"]; BASE = os.path.join(SCR, "g3", "pre", "model.pt"); ICE = os.path.join(SCR, "icefall_pin")
BPE = os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model")
OUT_CK = os.path.join(REPO, "checkpoints", "g4"); OUT_H = os.path.join(TF, "g4", "results", "hyps")
EXPORT_SUMS = "5fbb12aa6cacb704736b199d6189376d76115160aa4e8d0f504e166e6a8cb7de"
BPE_SHA = hashlib.sha256(open(BPE, "rb").read()).hexdigest()

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def base_state():
    assert sha_file(BASE) == PROTO["pretrained"]["sha256"], "pretrained checkpoint differs from the pin"
    return {k: v for k, v in torch.load(BASE, map_location="cpu", weights_only=True)["model"].items() if not k.startswith("ctc_output.")}

def interpolate(t0, t1, a):
    """convex form; non-floating tensors are never interpolated (copied from theta0 and listed)."""
    assert set(t0) == set(t1), "key sets differ"
    out, copied = {}, []
    for k, v0 in t0.items():
        v1 = t1[k]; assert v0.shape == v1.shape and v0.dtype == v1.dtype, (k, v0.shape, v1.shape, v0.dtype, v1.dtype)
        if v0.is_floating_point(): out[k] = (1.0 - a) * v0 + a * v1
        else: out[k] = v0.clone(); copied.append(k)
    return out, copied

def load_source(path, expect_sha=None):
    h = sha_file(path); assert expect_sha is None or h == expect_sha, ("source checkpoint hash differs", path)
    P = torch.load(path, map_location="cpu", weights_only=True)
    assert P["kind"] == "full" and P["base_checkpoint_sha256"] == PROTO["pretrained"]["sha256"] and P["bpe_sha256"] == BPE_SHA, "source is not a full checkpoint of the pinned model/tokenizer"
    return P, h

def make(work, family, alpha, source):
    a = float(alpha); fam = PROTO["E1"]["checkpoints"].get(family)
    P, h = load_source(source, fam["sha256"] if fam else None); t0 = base_state(); t1 = P["state"]
    ends = {}
    for end, ref in ((0.0, t0), (1.0, t1)):
        e, _ = interpolate(t0, t1, end); ends["alpha%d_tensors_not_bit_identical" % int(end)] = sum(not torch.equal(e[k], ref[k]) for k in t0)
    assert not any(ends.values()), ("endpoint identity failed", ends)
    st, copied = interpolate(t0, t1, a); assert all(torch.isfinite(v).all() for v in st.values() if v.is_floating_point())
    cid = "interp-%s-a%03d" % (family, int(round(a * 100))); os.makedirs(os.path.join(OUT_CK, "interp"), exist_ok=True); path = os.path.join(OUT_CK, "interp", cid + ".pt")
    assert not os.path.exists(path), "refusing to overwrite " + path
    payload = {"format": "g3.checkpoint/1", "kind": "full", "method": "A1", "state": st, "config": {"run_id": cid, "method": "A1-interpolation", "alpha": a, "family": family, "formula": "(1-a)*theta0 + a*thetaFT"},
               "base_checkpoint_sha256": PROTO["pretrained"]["sha256"], "bpe_sha256": BPE_SHA, "icefall_commit": P["icefall_commit"], "adapter_spec": None,
               "provenance": {"source_checkpoint": os.path.relpath(source, REPO), "source_sha256": h, "source_config": P["config"], "protocol_sha256": sha_file(PROTO_P), "endpoint_check": ends, "non_floating_copied_from_theta0": copied}}
    torch.save(payload, path + ".part"); os.replace(path + ".part", path)
    json.dump({"id": cid, "alpha": a, "family": family, "file": os.path.relpath(path, REPO), "sha256": sha_file(path), "bytes": os.path.getsize(path), "provenance": payload["provenance"]}, open(path[:-3] + ".json", "w"), indent=1)
    print("MADE", cid, path, flush=True)

def features(data, work):
    from lhotse import Fbank, FbankConfig
    import soundfile as sf
    sums = os.path.join(data, "SHA256SUMS"); assert sha_file(sums) == EXPORT_SUMS, "export SHA256SUMS differs from the pin"
    want = {l.split("  ", 1)[1].strip(): l.split("  ", 1)[0] for l in open(sums) if l.strip()}
    need = ["validation_manifest.jsonl"] + ["validation_s%05d.flacshard" % i for i in range(5)]      # the data files used here; each must match the pinned SHA256SUMS
    assert sorted(n for n in want if n.startswith("validation_") and n.endswith((".flacshard", ".jsonl"))) == need, "unexpected validation file list in SHA256SUMS"
    bad = [n for n in need if sha_file(os.path.join(data, n)) != want[n]]; assert not bad, bad
    ex = Fbank(FbankConfig(num_mel_bins=80)); F = {"validation": {}, "fleurs": {}, "nsamp": {"validation": {}, "fleurs": {}}}; zips = {}
    for r in map(json.loads, open(os.path.join(data, "validation_manifest.jsonl"), encoding="utf-8")):
        z = zips.get(r["shard"]) or zips.setdefault(r["shard"], zipfile.ZipFile(os.path.join(data, r["shard"] + ".flacshard"))); b = z.read(r["member"]); assert hashlib.sha256(b).hexdigest() == r["flac_sha256"]
        x, sr = sf.read(io.BytesIO(b), dtype="float32"); F["validation"][r["sample_id"]] = torch.from_numpy(np.array(ex.extract(x, sr), dtype=np.float32)); F["nsamp"]["validation"][r["sample_id"]] = len(x)
    G2 = sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1]
    refs = {r["file"]: r for r in map(json.loads, open(os.path.join(G2, "fleurs_vi_dev_refs.jsonl")))}
    tar = os.path.join(SCR, "g3", "port", "fleurs", "dev.tar.gz"); assert sha_file(tar) == "8821a394c99069409b3ce7bb5cd14b10b709f2ee2fea16f42b4701e1cc9ef673"
    with tarfile.open(tar) as tf:
        for m in tf:
            n = os.path.basename(m.name)
            if m.isfile() and n in refs:
                raw = tf.extractfile(m).read(); assert hashlib.sha256(raw).hexdigest() == refs[n]["file_sha256"]
                x, sr = sf.read(io.BytesIO(raw), dtype="float32"); F["fleurs"][refs[n]["id"]] = torch.from_numpy(np.array(ex.extract(x, sr), dtype=np.float32)); F["nsamp"]["fleurs"][refs[n]["id"]] = len(x)
    assert len(F["validation"]) == 1436 and len(F["fleurs"]) == 361
    os.makedirs(work, exist_ok=True); torch.save(F, os.path.join(work, "feats.pt")); print("FEATURES OK: 1436 validation, 361 FLEURS dev", flush=True)

def decode(work, ckpt, tag):
    import sentencepiece as spm
    from cp3_build import add_paths
    import cp33_core as C, g3_stage_train as T
    from g3 import plan
    add_paths(ICE); torch.set_num_threads(int(os.environ.get("G4_THREADS", "4")))
    os.makedirs(OUT_H, exist_ok=True)
    outs = {s: os.path.join(OUT_H, "%s_%s.jsonl" % (tag, s)) for s in ("validation", "fleurs")}
    assert not any(os.path.exists(p) for p in outs.values()), "refusing to overwrite hypotheses for " + tag
    F = torch.load(os.path.join(work, "feats.pt"))
    X = T.Ctx.__new__(T.Ctx); X.J = {"icefall": ICE, "checkpoint": BASE}; X.torch, X.C, X.dev, X.ck_state = torch, C, torch.device("cpu"), None
    X.sp = spm.SentencePieceProcessor(model_file=BPE)
    model = X.stock_model().eval() if ckpt == "A0" else T.load_for_inference(X, ckpt)
    from beam_search import greedy_search_batch
    t0 = time.time(); meta = {"tag": tag, "checkpoint_sha256": PROTO["pretrained"]["sha256"] if ckpt == "A0" else sha_file(ckpt), "device": "cpu fp32", "threads": torch.get_num_threads(), "batching": "g3 composition, 30000 padded frames"}
    for split in ("validation", "fleurs"):
        dur = F["nsamp"][split]; batches = plan.cut_batches(sorted(dur, key=lambda i: (-dur[i], i)), dur, 30000); hy = {}; t = time.time()
        with torch.no_grad():
            for n, b in enumerate(batches):
                fs = [F[split][i] for i in b]; x = torch.nn.utils.rnn.pad_sequence(fs, batch_first=True, padding_value=T.LOG_EPS); lens = torch.tensor([f.shape[0] for f in fs])
                eo, el = model.forward_encoder(x, lens)
                for i, h in zip(b, greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el)): hy[i] = [int(v) for v in h]
                if n % 20 == 0: print(tag, split, n, "/", len(batches), round(time.time() - t), "s", flush=True)
        with open(outs[split] + ".part", "w", encoding="utf-8") as f:
            for i in sorted(hy): f.write(json.dumps({"id": i, "tokens": hy[i], "text": X.sp.decode(hy[i])}, ensure_ascii=False) + "\n")
        os.replace(outs[split] + ".part", outs[split]); meta[split] = {"utterances": len(hy), "seconds": round(time.time() - t, 1), "audio_hours": round(sum(dur.values()) / 16000 / 3600, 3), "hyps_sha256": sha_file(outs[split])}
    meta["wall_seconds"] = round(time.time() - t0, 1)
    json.dump(meta, open(os.path.join(OUT_H, tag + "_meta.json"), "w"), indent=1); print("DECODED", tag, meta["wall_seconds"], "s", flush=True)

if __name__ == "__main__":
    {"features": features, "make": make, "decode": decode}[sys.argv[1]](*sys.argv[2:])
