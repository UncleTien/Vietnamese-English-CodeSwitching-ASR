#!/usr/bin/env python3
"""G4 diagnosis, tensor level only (no audio, no decoding, no training): (1) interpolation compatibility + endpoint identity,
(2) relative weight displacement per module block, (3) CSSVD / LoRA adaptation size and the spectral energy of the rotated tail.
usage (isolated env with torch): weight_diagnostics.py PRETRAINED_model.pt OUT.json"""
import hashlib, json, math, os, sys, collections
import torch
torch.set_num_threads(4)
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")); CK = os.path.join(REPO, "checkpoints", "g3")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
man = {os.path.basename(r["path"]): r for r in json.load(open(os.path.join(REPO, "checkpoints", "manifest.json")))["checkpoints"]} if isinstance(json.load(open(os.path.join(REPO, "checkpoints", "manifest.json"))), dict) else {os.path.basename(r["path"]): r for r in json.load(open(os.path.join(REPO, "checkpoints", "manifest.json")))}
base = {k: v for k, v in torch.load(sys.argv[1], map_location="cpu", weights_only=True)["model"].items() if not k.startswith("ctc_output.")}
OUT = {"schema": "g4.weight_diagnostics/1", "pretrained_sha256": sha(sys.argv[1]), "base_keys": len(base), "base_dtypes": dict(collections.Counter(str(v.dtype) for v in base.values())), "interpolation": {}, "displacement": {}, "adapters": {}}
def block(k):
    p = k.split(".")
    if p[0] == "encoder" and len(p) > 2 and p[1] == "encoders": return "encoder.stack%s" % p[2]
    if p[0] == "encoder": return "encoder.other"
    if p[0] == "encoder_embed": return "encoder_embed"
    if p[0] in ("decoder", "joiner"): return p[0]
    return "proj"
def displacement(sd):
    num = collections.Counter(); den = collections.Counter()
    for k, v0 in base.items():
        if not v0.is_floating_point() or v0.ndim < 2: continue          # weight matrices / conv kernels only: scalars and 1-D scales are not comparable in norm
        d = (sd[k].double() - v0.double()); b = block(k)
        for g in (b, "ALL"): num[g] += float((d ** 2).sum()); den[g] += float((v0.double() ** 2).sum())
    return {g: math.sqrt(num[g] / den[g]) for g in sorted(den)}
full = {"A1_hi_4ep": "stageB/g3_ckpt_StageB1core/g3b-A1-u-s0.pt", "A1_lo_4ep": "stageB/g3_ckpt_StageB1abl/g3b-A1sup-lrp00045-u-s0.pt", "A1_kbs_4ep": "stageB/g3_ckpt_StageB1abl/g3b-A1-kbs-s0.pt",
        "A1_hi_1ep": "stageA/g3_ckpt_StageA1/g3a-A1-lrp0045-u-s0.pt", "A1_lo_1ep": "stageA/g3_ckpt_StageA1/g3a-A1-lrp00045-u-s0.pt", "A3a_hi_4ep": "stageB/g3_ckpt_StageB1core/g3b-A3a-u-s0.pt"}
for name, rel in full.items():
    p = os.path.join(CK, rel); P = torch.load(p, map_location="cpu", weights_only=True); st = P["state"]
    sd = dict(base) if P["kind"] == "partial" else {}; sd.update(st)
    C = {"file": rel, "sha256": sha(p), "kind": P["kind"], "base_checkpoint_sha256_matches": P["base_checkpoint_sha256"] == OUT["pretrained_sha256"],
         "same_key_set": set(sd) == set(base), "shape_mismatches": sum(sd[k].shape != base[k].shape for k in base if k in sd), "dtype_mismatches": sum(sd[k].dtype != base[k].dtype for k in base if k in sd),
         "nonfinite_tensors": sum(not bool(torch.isfinite(v).all()) for v in sd.values() if v.is_floating_point()),
         "non_floating_tensors": [k for k, v in sd.items() if not v.is_floating_point()], "tensors_changed": sum(not torch.equal(sd[k], base[k]) for k in base)}
    e = {}
    for form in ("convex", "delta"):
        for a in (0.0, 1.0):
            bad = 0
            for k, v0 in base.items():
                v1 = sd[k]
                if not v0.is_floating_point(): continue
                m = (1.0 - a) * v0 + a * v1 if form == "convex" else v0 + a * (v1 - v0)
                bad += not torch.equal(m, v0 if a == 0.0 else v1)
            e["%s_alpha%d_tensors_not_bit_identical" % (form, int(a))] = bad
    C["endpoint_identity"] = e; OUT["interpolation"][name] = C; OUT["displacement"][name] = displacement(sd)
    print(name, C["same_key_set"], C["shape_mismatches"], C["dtype_mismatches"], C["tensors_changed"], e, "disp ALL %.4f" % OUT["displacement"][name]["ALL"], flush=True)
# ---- adapters ------------------------------------------------------------------------------------------------------
def targets(ad):  return sorted({k.rsplit(".provider.", 1)[0] for k in ad if ".provider." in k})
for name, rel in {"L_4ep": "stageB/g3_ckpt_StageB1core/g3b-L-u-s0.pt", "C_4ep": "stageB/g3_ckpt_StageB1core/g3b-C-u-s0.pt", "C_kbs_4ep": "stageB/g3_ckpt_StageB1abl/g3b-C-kbs-s0.pt",
                  "L_1ep": "stageA/g3_ckpt_StageA1/g3a-L-lrp045-u-s0.pt", "C_1ep": "stageA/g3_ckpt_StageA1/g3a-C-lrp045-u-s0.pt"}.items():
    P = torch.load(os.path.join(CK, rel), map_location="cpu", weights_only=True); ad = P["state"]; per = []
    keys = list(ad)
    if not any(".provider." in k for k in keys): print("unexpected adapter key format", keys[:4]); sys.exit(2)
    for t in targets(ad):
        wk = t + ".weight"; assert wk in base, wk; W = base[wk].double(); nW = float(torch.linalg.norm(W))
        if P["method"] == "L":
            A = ad[t + ".provider.A"].double(); B = ad[t + ".provider.B"].double(); dn = float(torch.linalg.norm(B @ A)); per.append({"module": t, "rel": dn / nW, "w2": nW ** 2, "d2": dn ** 2})
        else:
            a = ad[t + ".provider.A"].double(); k = int(round((1 + math.sqrt(1 + 8 * a.numel())) / 2)); K = torch.zeros(k, k, dtype=torch.float64); iu = torch.triu_indices(k, k, 1); K[iu[0], iu[1]] = a; K = K - K.T
            S = torch.linalg.svdvals(W); Ss = S[len(S) - k:]
            dn = float(2 * torch.linalg.norm(Ss[:, None] * K))                # ||U S (2K) V^T||_F = 2||S K||_F : independent of the SVD sign convention
            G = torch.eye(k, dtype=torch.float64) - 2 * K
            per.append({"module": t, "rel": dn / nW, "w2": nW ** 2, "d2": dn ** 2, "k": k, "tail_energy_fraction": float((Ss ** 2).sum() / (S ** 2).sum()),
                        "K_spectral_norm": float(torch.linalg.matrix_norm(K, ord=2)), "orthogonality_error_spectral": float(torch.linalg.matrix_norm(G.T @ G - torch.eye(k, dtype=torch.float64), ord=2))})
    med = lambda key: float(torch.tensor([x[key] for x in per], dtype=torch.float64).median())
    R = {"file": rel, "layers": len(per), "adapter_tensors": len(keys), "delta_rel_aggregate": math.sqrt(sum(x["d2"] for x in per) / sum(x["w2"] for x in per)), "delta_rel_median_layer": med("rel")}
    if P["method"] == "C":
        for key in ("tail_energy_fraction", "K_spectral_norm", "orthogonality_error_spectral"):
            R[key + "_median"] = med(key); R[key + "_max"] = max(x[key] for x in per)
        R["tail_norm_over_weight_norm_aggregate"] = math.sqrt(sum(x["tail_energy_fraction"] * x["w2"] for x in per) / sum(x["w2"] for x in per))
    blk = collections.defaultdict(lambda: [0.0, 0.0])
    for x in per: b = block(x["module"]); blk[b][0] += x["d2"]; blk[b][1] += x["w2"]
    R["delta_rel_by_block_adapted_layers_only"] = {b: math.sqrt(v[0] / v[1]) for b, v in sorted(blk.items())}
    OUT["adapters"][name] = R; print(name, {k: v for k, v in R.items() if k not in ("file", "delta_rel_by_block_adapted_layers_only")}, flush=True)
# the same 288 layers measured on full fine-tuning, for a like-for-like comparison
tl = targets(torch.load(os.path.join(CK, "stageB/g3_ckpt_StageB1core/g3b-C-u-s0.pt"), map_location="cpu", weights_only=True)["state"])
OUT["full_ft_on_the_288_adapted_layers"] = {}
for name in ("A1_hi_4ep", "A1_lo_4ep", "A1_hi_1ep", "A1_lo_1ep"):
    sd = torch.load(os.path.join(CK, full[name]), map_location="cpu", weights_only=True)["state"]
    n = sum(float(((sd[t + ".weight"].double() - base[t + ".weight"].double()) ** 2).sum()) for t in tl); d = sum(float((base[t + ".weight"].double() ** 2).sum()) for t in tl)
    OUT["full_ft_on_the_288_adapted_layers"][name] = math.sqrt(n / d)
# ---- merged CSSVD (x86) is a stock-architecture state: frozen tensors identical, and weight interpolation == scaling K ---
for m in ("g3b-C-u-s0", "g3b-C-kbs-s0"):
    P = torch.load(os.path.join(CK, "merged_x86", m + ".merged.pt"), map_location="cpu")
    mg = P["merged"]; tkeys = {t + ".weight" for t in tl}
    OUT["interpolation"]["merged_x86_" + m] = {"format": "only the 288 adapted weights; full model = pretrained + these", "weights": len(mg), "keys_equal_to_288_targets": set(mg) == tkeys,
        "shape_mismatches": sum(mg[k].shape != base[k].shape for k in mg), "dtype_mismatches": sum(mg[k].dtype != base[k].dtype for k in mg),
        "relative_displacement_aggregate": math.sqrt(sum(float(((mg[k].double() - base[k].double()) ** 2).sum()) for k in mg) / sum(float((base[k].double() ** 2).sum()) for k in mg))}
    print(m, OUT["interpolation"]["merged_x86_" + m], flush=True)
OUT["adapter_scaling_equivalence_exact_arithmetic"] = {}
for name, rel in (("L", "stageB/g3_ckpt_StageB1core/g3b-L-u-s0.pt"), ("C", "stageB/g3_ckpt_StageB1core/g3b-C-u-s0.pt")):
    ad = torch.load(os.path.join(CK, rel), map_location="cpu", weights_only=True)["state"]; worst = 0.0
    for t in targets(ad):
        W = base[t + ".weight"].double()
        def delta(c):
            if name == "L": return ad[t + ".provider.B"].double() @ ad[t + ".provider.A"].double() * c        # s = alpha / r = 1
            a = ad[t + ".provider.A"].double() * c; k = int(round((1 + math.sqrt(1 + 8 * a.numel())) / 2)); K = torch.zeros(k, k, dtype=torch.float64); iu = torch.triu_indices(k, k, 1); K[iu[0], iu[1]] = a; K = K - K.T
            U, Sv, Vh = torch.linalg.svd(W, full_matrices=False); d = len(Sv)
            return -2 * (U[:, d - k:] * Sv[d - k:]) @ (K @ Vh[d - k:, :])
        full_delta = delta(1.0)
        for al in (0.25, 0.5, 0.75):
            lhs = (1 - al) * W + al * (W + full_delta); rhs = W + delta(al)
            worst = max(worst, float(torch.linalg.norm(lhs - rhs) / torch.linalg.norm(W)))
    OUT["adapter_scaling_equivalence_exact_arithmetic"][name] = {"max_layer_rel_difference_fp64": worst, "alphas": [0.25, 0.5, 0.75], "note": "same SVD basis on both sides (computed on this machine)"}
    print("equivalence", name, worst, flush=True)
print("full FT on 288 layers", OUT["full_ft_on_the_288_adapted_layers"])
json.dump(OUT, open(sys.argv[2], "w"), indent=1)
