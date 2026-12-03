"""LOCAL CPU re-decoding of saved checkpoints on the FULL validation set and FLEURS, to measure how much metrics move between Kaggle (T4 GPU) and this machine.
Factor A (hardware): same batch composition as the kernel. Factor B (batching): one utterance per batch.
usage: LH_PYTHON portability_decode.py WORK MODEL_ID [--batch1]   (MODEL_ID = A0 or a run id with a checkpoint under checkpoints/g3/stageB)"""
import glob, hashlib, io, json, os, subprocess, sys, tarfile, time, zipfile
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for p in ("audio_pipeline/src", "audio_pipeline/g3_src", "audio_pipeline/scripts/g3", "research/runtime_verification/scripts", "research/training_feasibility/scripts"): sys.path.insert(0, os.path.join(REPO, p))
import numpy as np, soundfile as sf, torch, sentencepiece as spm
from lhotse import Fbank, FbankConfig
from cp3_build import add_paths
import cp33_core as C, g3_stage_train as T
from g3 import plan
work, mid = sys.argv[1:3]; batch1 = "--batch1" in sys.argv; S = os.path.dirname(os.path.dirname(os.path.abspath(work)))
ice = os.path.join(S, "icefall_pin"); base = os.path.join(work, "..", "pre", "model.pt"); data = os.path.join(work, "data"); out = os.path.join(work, "out"); os.makedirs(out, exist_ok=True)
add_paths(ice); torch.set_num_threads(4)
assert hashlib.sha256(open(base, "rb").read()).hexdigest() == "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"
cache = os.path.join(work, "feats.pt")
if os.path.isfile(cache): F = torch.load(cache)
else:
    ex = Fbank(FbankConfig(num_mel_bins=80)); F = {"validation": {}, "fleurs": {}, "nsamp": {"validation": {}, "fleurs": {}}}; zips = {}
    for r in map(json.loads, open(os.path.join(data, "validation_manifest.jsonl"), encoding="utf-8")):
        z = zips.get(r["shard"]) or zips.setdefault(r["shard"], zipfile.ZipFile(os.path.join(data, r["shard"] + ".flacshard"))); b = z.read(r["member"]); assert hashlib.sha256(b).hexdigest() == r["flac_sha256"]
        x, sr = sf.read(io.BytesIO(b), dtype="float32"); F["validation"][r["sample_id"]] = torch.from_numpy(np.array(ex.extract(x, sr), dtype=np.float32)); F["nsamp"]["validation"][r["sample_id"]] = len(x)
    G2 = sorted(glob.glob(os.path.join(REPO, "research/training_feasibility/reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1]
    refs = {r["file"]: r for r in map(json.loads, open(os.path.join(G2, "fleurs_vi_dev_refs.jsonl")))}
    with tarfile.open(os.path.join(work, "fleurs", "dev.tar.gz")) as tf:
        for m in tf:
            n = os.path.basename(m.name)
            if m.isfile() and n in refs:
                raw = tf.extractfile(m).read(); assert hashlib.sha256(raw).hexdigest() == refs[n]["file_sha256"]
                x, sr = sf.read(io.BytesIO(raw), dtype="float32"); F["fleurs"][refs[n]["id"]] = torch.from_numpy(np.array(ex.extract(x, sr), dtype=np.float32)); F["nsamp"]["fleurs"][refs[n]["id"]] = len(x)
    assert len(F["validation"]) == 1436 and len(F["fleurs"]) == 361
    torch.save(F, cache)
X = T.Ctx.__new__(T.Ctx); X.J = {"icefall": ice, "checkpoint": base}; X.torch, X.C, X.dev, X.ck_state = torch, C, torch.device("cpu"), None
X.sp = spm.SentencePieceProcessor(model_file=os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model"))
if mid == "A0": model = X.stock_model().eval()
else:
    ck = glob.glob(os.path.join(REPO, "checkpoints/g3/stageB/*/%s.pt" % mid))[0]; model = T.load_for_inference(X, ck)
from beam_search import greedy_search_batch
tag = mid + ("_batch1" if batch1 else "")
for split in ("validation", "fleurs"):
    dur = F["nsamp"][split]; ids = sorted(dur, key=lambda i: (-dur[i], i))
    batches = [[i] for i in ids] if batch1 else plan.cut_batches(ids, dur, 30000)
    hy = {}; t = time.time()
    with torch.no_grad():
        for n, b in enumerate(batches):
            fs = [F[split][i] for i in b]; x = torch.nn.utils.rnn.pad_sequence(fs, batch_first=True, padding_value=T.LOG_EPS); lens = torch.tensor([f.shape[0] for f in fs])
            eo, el = model.forward_encoder(x, lens)
            for i, h in zip(b, greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el)): hy[i] = [int(v) for v in h]
            if n % (200 if batch1 else 20) == 0: print(tag, split, n, "/", len(batches), round(time.time() - t), "s", flush=True)
    with open(os.path.join(out, "%s_%s.jsonl" % (tag, split)), "w", encoding="utf-8") as f:
        for i in sorted(hy): f.write(json.dumps({"id": i, "tokens": hy[i], "text": X.sp.decode(hy[i])}, ensure_ascii=False) + "\n")
    print("DONE", tag, split, round(time.time() - t), "s", flush=True)
