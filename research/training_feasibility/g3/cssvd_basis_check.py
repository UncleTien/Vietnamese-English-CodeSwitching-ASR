"""Is the CPU(macOS)-vs-GPU(Kaggle) difference of the CSSVD models caused by recomputing the SVD basis? Compares (a) the SVD basis and merged weights computed on this Mac with those computed in a Linux x86_64 container (same torch version as Kaggle) and (b) decodes the x86-merged model on the first N validation batches (kernel composition) against the Kaggle hypotheses. No benchmark data.
usage: LH_PYTHON cssvd_basis_check.py WORK X86_OUT_DIR RUN_ID N_BATCHES"""
import glob, hashlib, json, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for p in ("audio_pipeline/src", "audio_pipeline/g3_src", "audio_pipeline/scripts/g3", "research/runtime_verification/scripts", "research/training_feasibility/scripts"): sys.path.insert(0, os.path.join(REPO, p))
import torch, sentencepiece as spm
from cp3_build import add_paths
import cp33_core as C, g3_stage_train as T
from g3 import plan
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])   # our own container output; weights_only stays on
work, xdir, rid, nb = sys.argv[1:5]; S = os.path.dirname(os.path.dirname(os.path.abspath(work))); add_paths(os.path.join(S, "icefall_pin")); torch.set_num_threads(4)
base = os.path.join(work, "..", "pre", "model.pt"); sd = torch.load(base, map_location="cpu", weights_only=True)["model"]
ck = torch.load(glob.glob(os.path.join(REPO, "checkpoints/g3/stageB/*/%s.pt" % rid))[0], map_location="cpu", weights_only=True)
X86 = torch.load(os.path.join(xdir, rid + ".merged.pt"), map_location="cpu", weights_only=True); basis = torch.load(os.path.join(xdir, "basis.pt"), map_location="cpu", weights_only=True)
stat = {"layers": 0, "layers_with_flipped_or_rotated_basis_vectors": 0, "basis_vectors": 0, "vectors_sign_flipped": 0, "vectors_rotated_abs_cos_lt_0.99": 0, "max_abs_singular_value_diff": 0.0, "merged_weight_max_rel_diff": 0.0, "merged_weight_median_rel_diff": []}
for key, A in ck["state"].items():
    n = key[:-len(".provider.A")]; W = sd[n + ".weight"]; pm = C.CSSVDWeight(W, 0.4, "tail_rot", init_std=1e-4, seed=0)
    with torch.no_grad(): pm.A.copy_(A)
    cos = (pm.V_s * basis[n]["V"]).sum(0); stat["layers"] += 1; stat["basis_vectors"] += cos.numel(); fl = int((cos < -0.99).sum()); rot = int((cos.abs() < 0.99).sum())
    stat["vectors_sign_flipped"] += fl; stat["vectors_rotated_abs_cos_lt_0.99"] += rot; stat["layers_with_flipped_or_rotated_basis_vectors"] += bool(fl or rot)
    stat["max_abs_singular_value_diff"] = max(stat["max_abs_singular_value_diff"], float((pm.S_s - basis[n]["S"]).abs().max()))
    a, b = pm.merged_weight(), X86["merged"][n + ".weight"]; rel = float(torch.linalg.norm(a - b) / torch.linalg.norm(b)); stat["merged_weight_max_rel_diff"] = max(stat["merged_weight_max_rel_diff"], rel); stat["merged_weight_median_rel_diff"].append(rel)
    # how large is the adaptation itself, for scale
    stat.setdefault("adaptation_rel_norm", []).append(float(torch.linalg.norm(b - W) / torch.linalg.norm(W)))
med = lambda v: sorted(v)[len(v) // 2]
stat["merged_weight_median_rel_diff"] = med(stat["merged_weight_median_rel_diff"]); stat["adaptation_rel_norm_median"] = med(stat.pop("adaptation_rel_norm"))
print(json.dumps(stat, indent=1), flush=True)
# ---- decode the x86-merged model
F = torch.load(os.path.join(work, "feats.pt")); X = T.Ctx.__new__(T.Ctx); X.J = {"icefall": os.path.join(S, "icefall_pin"), "checkpoint": base}; X.torch, X.C, X.dev, X.ck_state = torch, C, torch.device("cpu"), None
X.sp = spm.SentencePieceProcessor(model_file=os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model"))
model = X.stock_model().eval(); st = model.state_dict()
for k, v in X86["merged"].items(): assert st[k].shape == v.shape; st[k] = v
model.load_state_dict(st, strict=True)
from beam_search import greedy_search_batch
M = json.load(open(os.path.join(REPO, "research/training_feasibility/g3/metrics_all.json")))
K = {r["id"]: r["tokens"] for r in map(json.loads, open(os.path.join(REPO, M["runs"][rid]["evidence_dir"], "runs", rid, "hyps_val_final.jsonl")))}
mac = {r["id"]: r["tokens"] for r in map(json.loads, open(os.path.join(work, "out", rid + "_validation.jsonl")))}
dur = F["nsamp"]["validation"]; batches = plan.cut_batches(sorted(dur, key=lambda i: (-dur[i], i)), dur, 30000)[: int(nb)]; n = same_x = same_m = 0
with torch.no_grad():
    for b in batches:
        fs = [F["validation"][i] for i in b]; x = torch.nn.utils.rnn.pad_sequence(fs, batch_first=True, padding_value=T.LOG_EPS)
        eo, el = model.forward_encoder(x, torch.tensor([f.shape[0] for f in fs]))
        for i, h in zip(b, greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el)): n += 1; same_x += [int(v) for v in h] == K[i]; same_m += mac[i] == K[i]
stat["decode_check"] = {"batches": len(batches), "utterances": n, "x86_merged_identical_to_kaggle": same_x, "mac_merged_identical_to_kaggle_same_utterances": same_m}
stat["x86_environment"] = X86["environment"]; stat["x86_merged_file_sha256"] = hashlib.sha256(open(os.path.join(xdir, rid + ".merged.pt"), "rb").read()).hexdigest()
json.dump(stat, open(os.path.join(REPO, "research/training_feasibility/g3/cssvd_basis_check_%s.json" % rid), "w"), indent=1); print(json.dumps(stat["decode_check"]))
