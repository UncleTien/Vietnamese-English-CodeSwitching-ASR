#!/usr/bin/env python3
"""G5 decoding under the frozen protocol g5_protocol_v1 (local CPU, greedy, no LM/biasing). Refuses to overwrite hypotheses.
usage (isolated env with torch+lhotse+k2; G4_SCRATCH set): g5_eval.py preflight | features SPLIT | decode MODEL_ID SPLIT      SPLIT = internal_test | fleurs_test"""
import glob, hashlib, io, json, os, sys, tarfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); G5 = os.path.dirname(HERE); TF = os.path.dirname(G5); REPO = os.path.dirname(os.path.dirname(TF))
for p in ("audio_pipeline/src", "audio_pipeline/g3_src", "audio_pipeline/scripts/g3", "research/runtime_verification/scripts", "research/training_feasibility/scripts", "research/training_feasibility/g4/code"): sys.path.insert(0, os.path.join(REPO, p))
import numpy as np, torch
import interp_run as IR
PROTO_P = os.path.join(REPO, "audio_pipeline/config/g5_protocol_v1.json"); PROTO = json.load(open(PROTO_P)); MODELS = {m["id"]: m for m in PROTO["models"]}
SCR = os.environ["G4_SCRATCH"]; BASE = IR.BASE; ICE = IR.ICE; BPE = IR.BPE; PRIV = os.path.join(REPO, "audio_pipeline/outputs/g5_test_data")
RES = os.path.join(G5, "results"); HYP = os.path.join(RES, "hyps"); WORK = os.path.join(SCR, "g5")
sha = IR.sha_file
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])

def context():
    import sentencepiece as spm
    from cp3_build import add_paths
    import cp33_core as C, g3_stage_train as T
    add_paths(ICE); torch.set_num_threads(int(os.environ.get("G5_THREADS", "4")))
    assert sha(BASE) == MODELS["A0"]["weights"]["sha256"] and sha(BPE) == PROTO["tokenizer"]["sha256"]
    X = T.Ctx.__new__(T.Ctx); X.J = {"icefall": ICE, "checkpoint": BASE}; X.torch, X.C, X.dev, X.ck_state = torch, C, torch.device("cpu"), None
    X.sp = spm.SentencePieceProcessor(model_file=BPE); return X, T

def load_model(X, T, mid):
    m = MODELS[mid]
    if m["kind"] == "pretrained": return X.stock_model().eval()
    path = os.path.join(REPO, m["weights"]["path"]); assert sha(path) == m["weights"]["sha256"], ("weights differ from the frozen hash", mid)
    if m["kind"] == "full": return T.load_for_inference(X, path)
    assert sha(os.path.join(REPO, m["adapter"]["path"])) == m["adapter"]["sha256"]
    P = torch.load(path, map_location="cpu", weights_only=True); assert P["run_id"] == m["dev_run"] and len(P["merged"]) == 288
    model = X.stock_model(); params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in P["merged"].items(): assert params[k].shape == v.shape; params[k].copy_(v)
    return model.eval()

def fbank():
    from lhotse import Fbank, FbankConfig
    return Fbank(FbankConfig(num_mel_bins=80))

def decode_set(X, T, model, F, nsamp, out_path, tag):
    from beam_search import greedy_search_batch
    from g3 import plan
    assert not os.path.exists(out_path), "refusing to overwrite " + out_path
    batches = plan.cut_batches(sorted(nsamp, key=lambda i: (-nsamp[i], i)), nsamp, 30000); hy = {}; t = time.time()
    with torch.no_grad():
        for n, b in enumerate(batches):
            fs = [F[i] for i in b]; x = torch.nn.utils.rnn.pad_sequence(fs, batch_first=True, padding_value=T.LOG_EPS); lens = torch.tensor([f.shape[0] for f in fs])
            eo, el = model.forward_encoder(x, lens)
            for i, h in zip(b, greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el)): hy[i] = [int(v) for v in h]
            if n % 40 == 0: print(tag, n, "/", len(batches), round(time.time() - t), "s", flush=True)
    assert set(hy) == set(nsamp)
    with open(out_path + ".part", "w", encoding="utf-8") as f:
        for i in sorted(hy): f.write(json.dumps({"id": i, "tokens": hy[i], "text": X.sp.decode(hy[i])}, ensure_ascii=False) + "\n")
    os.replace(out_path + ".part", out_path); return hy, round(time.time() - t, 1)

def features(split):
    import soundfile as sf
    rows = jl(os.path.join(PRIV, "eval", split + ".jsonl")); integ = json.load(open(os.path.join(RES, "test_data_integrity.json")))
    assert integ["integrity_gate"]["passed"] and sha(os.path.join(PRIV, "eval", split + ".jsonl")) == integ["eval_manifest_sha256"][split + ".jsonl"]
    ex = fbank(); F = {}; N = {}; os.makedirs(WORK, exist_ok=True)
    for r in rows:
        x, sr = sf.read(os.path.join(PRIV, r["wav"]), dtype="float32"); assert sr == 16000 and x.ndim == 1 and len(x) == r["num_samples"], r["sample_id"]      # amendment AM1-1
        assert np.any(x), ("all-zero audio", r["sample_id"])                                                                                                   # amendment AM1-3
        c16 = np.clip(np.rint(x.astype(np.float64) * 32768.0), -32768, 32767).astype("<i2"); assert hashlib.sha256(c16.tobytes()).hexdigest() == r["pcm_sha256"], r["sample_id"]
        F[r["sample_id"]] = torch.from_numpy(np.array(ex.extract(x, sr), dtype=np.float32)); N[r["sample_id"]] = len(x)
    torch.save({"F": F, "nsamp": N, "manifest_sha256": integ["eval_manifest_sha256"][split + ".jsonl"]}, os.path.join(WORK, split + "_feats.pt")); print("FEATURES", split, len(F), flush=True)

def decode(mid, split):
    X, T = context(); D = torch.load(os.path.join(WORK, split + "_feats.pt")); model = load_model(X, T, mid)
    d = os.path.join(HYP, split); os.makedirs(d, exist_ok=True)
    hy, secs = decode_set(X, T, model, D["F"], D["nsamp"], os.path.join(d, mid + ".jsonl"), "%s %s" % (split, mid))
    meta = {"model": mid, "split": split, "label": MODELS[mid]["label"], "weights_sha256": MODELS[mid]["weights"]["sha256"], "adapter_sha256": MODELS[mid].get("adapter", {}).get("sha256"), "tokenizer_sha256": PROTO["tokenizer"]["sha256"],
            "protocol_sha256": sha(PROTO_P), "eval_manifest_sha256": D["manifest_sha256"], "hyps_sha256": sha(os.path.join(d, mid + ".jsonl")), "utterances": len(hy), "empty_hypotheses": sum(not h for h in hy.values()), "audio_hours": round(sum(D["nsamp"].values()) / 16000 / 3600, 3),
            "decode_seconds": secs, "threads": torch.get_num_threads(), "device": "cpu fp32", "decoding": "greedy_search_batch, G3 batch composition", "torch": torch.__version__, "finished_local": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(d, mid + "_meta.json"), "w"), indent=1); print("DECODED", split, mid, secs, "s", flush=True)

def preflight_one(mid):
    X, T = context(); D = torch.load(os.path.join(WORK, "fleurs_dev_feats.pt")); model = load_model(X, T, mid)
    d = os.path.join(RES, "preflight_hyps"); os.makedirs(d, exist_ok=True)
    hy, secs = decode_set(X, T, model, D["F"], D["nsamp"], os.path.join(d, mid + "_fleurs_dev.jsonl"), "preflight " + mid)
    run = MODELS[mid]["dev_run"]; M3 = json.load(open(os.path.join(TF, "g3/metrics_all.json")))
    if mid == "A0": ref = glob.glob(os.path.join(TF, "reports/kaggle_runs/g3-stageb-core-run1/extracted_*/smoke/hyps_fleurs_A0.jsonl"))[0]
    elif run.startswith("interp"): ref = os.path.join(TF, "g4/results/hyps", run + "_fleurs.jsonl")
    else: ref = os.path.join(REPO, M3["runs"][run]["evidence_dir"], "runs", run, "hyps_fleurs_final.jsonl")
    a = {r["id"]: r["tokens"] for r in jl(ref)}; assert set(a) == set(hy)
    sys.path.insert(0, os.path.join(TF, "g2")); import g2_score as S
    refs = jl(os.path.join(sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1], "fleurs_vi_dev_refs.jsonl"))
    w_new = S.score_fleurs({i: X.sp.decode(h) for i, h in hy.items()}, refs)["wer"]; w_ref = S.score_fleurs({r["id"]: r["text"] for r in jl(ref)}, refs)["wer"]
    same = sum(a[i] == hy[i] for i in a); full = MODELS[mid]["kind"] != "cssvd_x86_merged"
    ok = same == len(a) if full else (same >= 0.99 * len(a) and abs(w_new - w_ref) * 100 <= 0.1)
    res = {"model": mid, "kind": MODELS[mid]["kind"], "compared": len(a), "identical": same, "wer_now": 100 * w_new, "wer_stored": 100 * w_ref, "reference": os.path.relpath(ref, REPO), "pass": bool(ok), "decode_seconds": secs}
    json.dump(res, open(os.path.join(d, mid + "_result.json"), "w"), indent=1); print("PREFLIGHT", json.dumps(res), flush=True)

def preflight():
    import soundfile as sf, subprocess
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(WORK, exist_ok=True); X, T = context()
    # recompute E3 and E1 from their two sources: must be bit-identical to the stored files
    recompute = {}
    for mid in ("E3", "E1"):
        stored = torch.load(os.path.join(REPO, MODELS[mid]["weights"]["path"]), map_location="cpu", weights_only=True); pv = stored["provenance"]
        src = os.path.join(REPO, pv["source_checkpoint"]); assert sha(src) == pv["source_sha256"]
        S_ = torch.load(src, map_location="cpu", weights_only=True); st, _ = IR.interpolate(IR.base_state(), S_["state"], stored["config"]["alpha"])
        recompute[mid] = {"alpha": stored["config"]["alpha"], "source": pv["source_checkpoint"], "source_config": pv["source_config"], "tensors": len(st), "tensors_not_bit_identical": sum(not torch.equal(st[k], stored["state"][k]) for k in st)}
        assert recompute[mid]["tensors_not_bit_identical"] == 0, mid
    print("RECOMPUTE", json.dumps({k: (v["alpha"], v["tensors_not_bit_identical"]) for k, v in recompute.items()}), flush=True)
    # FLEURS dev features
    p = os.path.join(WORK, "fleurs_dev_feats.pt")
    if not os.path.isfile(p):
        refs = {r["file"]: r for r in jl(os.path.join(sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1], "fleurs_vi_dev_refs.jsonl"))}
        tar = os.path.join(SCR, "g3/port/fleurs/dev.tar.gz"); assert sha(tar) == "8821a394c99069409b3ce7bb5cd14b10b709f2ee2fea16f42b4701e1cc9ef673"; ex = fbank(); F = {}; N = {}
        with tarfile.open(tar) as tf:
            for m in tf:
                n = os.path.basename(m.name)
                if m.isfile() and n in refs:
                    x, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32"); F[refs[n]["id"]] = torch.from_numpy(np.array(ex.extract(x, sr), dtype=np.float32)); N[refs[n]["id"]] = len(x)
        assert len(F) == 361; torch.save({"F": F, "nsamp": N}, p)
    def one(mid): subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "preflight_one", mid], check=True, env=dict(os.environ, G5_THREADS="3"))
    with ThreadPoolExecutor(2) as ex_: list(ex_.map(one, [m["id"] for m in PROTO["models"]]))
    R = {m["id"]: json.load(open(os.path.join(RES, "preflight_hyps", m["id"] + "_result.json"))) for m in PROTO["models"]}
    out = {"recompute_from_sources": recompute, "decode_check_on_fleurs_dev": R, "passed": all(r["pass"] for r in R.values())}
    json.dump(out, open(os.path.join(RES, "preflight.json"), "w"), indent=1); print("PREFLIGHT_ALL", "PASS" if out["passed"] else "FAIL", flush=True)

if __name__ == "__main__":
    {"preflight": preflight, "preflight_one": preflight_one, "features": features, "decode": decode}[sys.argv[1]](*sys.argv[2:])
