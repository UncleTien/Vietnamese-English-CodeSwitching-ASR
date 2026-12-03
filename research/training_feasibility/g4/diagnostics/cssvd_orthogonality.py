#!/usr/bin/env python3
"""Orthogonality of the CSSVD matrix G = I - 2K in the G3 checkpoints, with several normalisations, and a numeric check of the identity G^T G = I + 4 K^T K.
usage: LH_PYTHON -I cssvd_orthogonality.py OUT.json"""
import json, math, os, sys
import torch
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")); out = {}
for name, rel in (("C_1ep_s0", "stageA/g3_ckpt_StageA1/g3a-C-lrp045-u-s0.pt"), ("C_4ep_s0", "stageB/g3_ckpt_StageB1core/g3b-C-u-s0.pt"), ("C_kbs_4ep_s0", "stageB/g3_ckpt_StageB1abl/g3b-C-kbs-s0.pt"), ("C_4ep_s1", "stageC/g3_ckpt_StageC1/g3c-C-u-s1.pt"), ("C_4ep_s2", "stageC/g3_ckpt_StageC1/g3c-C-u-s2.pt")):
    ad = torch.load(os.path.join(REPO, "checkpoints/g3", rel), map_location="cpu", weights_only=True)["state"]; per = []; worst_identity = 0.0
    for key, a in ad.items():
        a = a.double(); k = int(round((1 + math.sqrt(1 + 8 * a.numel())) / 2)); K = torch.zeros(k, k, dtype=torch.float64); iu = torch.triu_indices(k, k, 1); K[iu[0], iu[1]] = a; K = K - K.T
        I = torch.eye(k, dtype=torch.float64); G = I - 2 * K; E = G.T @ G - I; worst_identity = max(worst_identity, float(torch.linalg.norm(E - 4 * K.T @ K)))
        sv = torch.linalg.svdvals(G)
        per.append({"k": k, "spectral": float(torch.linalg.matrix_norm(E, 2)), "frobenius_over_sqrt_k": float(torch.linalg.norm(E)) / math.sqrt(k), "sv_min": float(sv.min()), "sv_max": float(sv.max()), "sv_rms": float(torch.sqrt((sv ** 2).mean()))})
    med = lambda x: float(torch.tensor([p[x] for p in per], dtype=torch.float64).median())
    out[name] = {"layers": len(per), "k_median": med("k"), "identity_check_max_abs_residual": worst_identity, **{x + "_median": med(x) for x in ("spectral", "frobenius_over_sqrt_k", "sv_rms", "sv_max")}, "spectral_max": max(p["spectral"] for p in per), "sv_min_over_layers": min(p["sv_min"] for p in per), "sv_max_over_layers": max(p["sv_max"] for p in per)}
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[name].items()})
json.dump(out, open(sys.argv[1], "w"), indent=1)
