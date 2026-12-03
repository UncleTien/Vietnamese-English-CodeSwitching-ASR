"""LOCAL (CPU, outside Kaggle) check that a saved G3 checkpoint loads into a freshly built model and transcribes. Audio: the validation clips of the local QA package.
usage: LH_PYTHON local_load_verify.py CHECKPOINT.pt PRETRAINED_model.pt ICEFALL_DIR KERNEL_HYPS.jsonl OUT.json"""
import csv, hashlib, json, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for p in ("audio_pipeline/src", "audio_pipeline/g3_src", "audio_pipeline/scripts/g3", "research/runtime_verification/scripts", "research/training_feasibility/scripts"): sys.path.insert(0, os.path.join(REPO, p))
import numpy as np, soundfile as sf, torch, sentencepiece as spm
from lhotse import Fbank, FbankConfig
from cp3_build import add_paths
import cp33_core as C, g3_stage_train as T
ck, base, ice, khyps, out = sys.argv[1:6]; add_paths(ice)
assert hashlib.sha256(open(base, "rb").read()).hexdigest() == "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"
X = T.Ctx.__new__(T.Ctx); X.J = {"icefall": ice, "checkpoint": base}; X.torch, X.C, X.dev, X.ck_state = torch, C, torch.device("cpu"), None
X.sp = spm.SentencePieceProcessor(model_file=os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model"))
model = T.load_for_inference(X, ck)
from beam_search import greedy_search_batch
kh = {r["id"]: r["tokens"] for r in map(json.loads, open(khyps))}; ex = Fbank(FbankConfig(num_mel_bins=80)); QA = os.path.join(REPO, "audio_pipeline/outputs/g14_human_qa"); res = []
for r in csv.DictReader(open(os.path.join(QA, "review_form.csv"), encoding="utf-8-sig")):
    if r["manifest"] != "validation" or r["sample_id"] not in kh: continue
    x, sr = sf.read(os.path.join(QA, r["audio_file"]), dtype="float32"); f = torch.from_numpy(np.asarray(ex.extract(x, sr), dtype=np.float32))[None]
    with torch.no_grad():
        eo, el = model.forward_encoder(f, torch.tensor([f.shape[1]])); h = [int(v) for v in greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el)[0]]
    res.append({"id": r["sample_id"], "identical_to_kernel": h == kh[r["sample_id"]], "text": X.sp.decode(h)})
o = {"checkpoint": os.path.basename(ck), "checkpoint_sha256": hashlib.sha256(open(ck, "rb").read()).hexdigest(), "device": "cpu (local, outside Kaggle)", "clips": len(res), "identical_to_kernel_hypothesis": sum(r["identical_to_kernel"] for r in res),
     "note": "local decoding is one utterance per batch (the kernel decodes length-sorted batches), so a few differences are expected", "results": res}
json.dump(o, open(out, "w"), ensure_ascii=False, indent=1); print({k: o[k] for k in ("checkpoint", "clips", "identical_to_kernel_hypothesis")})
