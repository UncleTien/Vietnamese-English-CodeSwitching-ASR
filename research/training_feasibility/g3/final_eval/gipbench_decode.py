"""Adapter: saved G3 checkpoint (or A0) -> gipbench hyps.jsonl + run_meta.json for ONE fetched benchmark folder. Greedy search, ONE utterance per batch (protocol v1 section 6: batch composition must not change results), CPU, fp32, open vocabulary.
Reads from the benchmark manifest ONLY: id, audio (path). It never reads reference text, tags, speaker or any other field. Only models in model_selection_freeze_v1_FROZEN.json can be run (authorised 2026-11-28).
usage: LH_PYTHON gipbench_decode.py BENCH_DIR MODEL_ID OUT_DIR PRETRAINED_model.pt ICEFALL_DIR SCORER_SRC"""
import glob, hashlib, json, os, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
for p in ("audio_pipeline/src", "audio_pipeline/g3_src", "audio_pipeline/scripts/g3", "research/runtime_verification/scripts", "research/training_feasibility/scripts"): sys.path.insert(0, os.path.join(REPO, p))
bench, mid, out, base, ice, scorer = sys.argv[1:7]; sys.dont_write_bytecode = True
import numpy as np, soundfile as sf, torch, sentencepiece as spm
from lhotse import Fbank, FbankConfig
from cp3_build import add_paths
import cp33_core as C, g3_stage_train as T
sys.path.insert(0, scorer); from gipbench.bench import registry as R
add_paths(ice); torch.set_num_threads(4); os.makedirs(out, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
assert not os.path.exists(os.path.join(out, "hyps.jsonl")), "hypotheses already exist: never overwritten"
assert sha(base) == "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"
HERE = os.path.dirname(os.path.abspath(__file__)); FREEZE = os.path.join(HERE, "model_selection_freeze_v1_FROZEN.json"); freeze = json.load(open(FREEZE)); assert freeze["status"] == "FROZEN"
entry = next(m for m in freeze["models"] if m["id"] == mid)
X = T.Ctx.__new__(T.Ctx); X.J = {"icefall": ice, "checkpoint": base}; X.torch, X.C, X.dev, X.ck_state = torch, C, torch.device("cpu"), None
bpe = os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model"); X.sp = spm.SentencePieceProcessor(model_file=bpe)
ck = None; merged_sha = None
if mid != "A0":
    ck = os.path.join(REPO, entry["checkpoint"]); assert sha(ck) == entry["checkpoint_sha256"], "checkpoint differs from the frozen selection"
    if entry["method"] == "C":
        # CSSVD: the SVD basis is platform dependent (sign of singular vectors); use the weights materialised in the training-platform numerics (cssvd_materialisation.json)
        torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
        MAT = json.load(open(os.path.join(HERE, "cssvd_materialisation.json")))["models"][mid]; mp = os.path.join(REPO, MAT["merged_file"]); assert sha(mp) == MAT["merged_sha256"]
        model = X.stock_model().eval(); st = model.state_dict()
        for k, v in torch.load(mp, map_location="cpu", weights_only=True)["merged"].items(): assert st[k].shape == v.shape; st[k] = v
        model.load_state_dict(st, strict=True); merged_sha = MAT["merged_sha256"]
    else:
        model = T.load_for_inference(X, ck)
else: model = X.stock_model().eval()
from beam_search import greedy_search_batch
manifest = os.path.join(bench, "manifest.jsonl"); rows = [json.loads(l) for l in open(manifest, encoding="utf-8")]
items = [(r["id"], os.path.join(bench, r["audio"])) for r in rows]
ex = Fbank(FbankConfig(num_mel_bins=80)); t0 = time.time(); audio_s = 0.0; hyps = []; resampled = 0
for n, (i, path) in enumerate(items):
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(axis=1)
    if sr != 16000:
        import soxr; x = soxr.resample(x, sr, 16000, quality="HQ").astype("float32"); resampled += 1
    audio_s += len(x) / 16000; f = torch.from_numpy(np.asarray(ex.extract(x, 16000), dtype=np.float32))[None]
    with torch.no_grad():
        eo, el = model.forward_encoder(f, torch.tensor([f.shape[1]])); h = greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el)[0]
    hyps.append({"id": i, "hyp": X.sp.decode([int(v) for v in h])})
    if n % 200 == 0: print(mid, n, "/", len(items), flush=True)
hp = os.path.join(out, "hyps.jsonl")
assert not os.path.exists(hp), "hypotheses already exist: never overwritten"
with open(hp, "w", encoding="utf-8") as f:
    for r in hyps: f.write(json.dumps(r, ensure_ascii=False) + "\n")
wall = time.time() - t0
meta = {"schema": "gipbench.run_meta/1", "system": "exercisezca_" + mid, "inference_mode": "open_vocab", "model_id": "g-group-ai-lab/gipformer1.5-68M-rnnt", "revision": "dd9227dcd8705c13f33bdbe59728d546ab94480f", "finetuned_checkpoint_sha256": sha(ck) if ck else None, "cssvd_materialised_weights_sha256": merged_sha, "base_checkpoint_sha256": sha(base), "bpe_sha256": sha(bpe),
        "decoding": {"decoding_method": "greedy_search (icefall greedy_search_batch)", "precision": "fp32", "batch_size": 1, "features": "lhotse Fbank 80"}, "device": "cpu", "context_vocab": None, "n_utts": len(hyps), "resampled_files": resampled, "audio_sec_this_run": round(audio_s, 1), "proc_sec_this_run": round(wall, 1), "rtf": round(wall / max(1e-9, audio_s), 4),
        "manifest_sha256": R.manifest_sha256(rows), "hyps_sha256": R.file_sha256(hp), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "extra": {"adapter_sha256": sha(os.path.abspath(__file__)), "freeze_sha256": sha(FREEZE), "scorer_tree_sha256": json.load(open(os.path.join(HERE, "scorer_provenance.json")))["tree_sha256"], "torch": torch.__version__, "threads": torch.get_num_threads(), "host": "local macOS arm64 CPU"}}
json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), ensure_ascii=False, indent=1); print("DONE", mid, len(hyps), "rtf", meta["rtf"])
