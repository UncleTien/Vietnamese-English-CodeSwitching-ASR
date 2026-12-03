"""CP3.3 core (torch only; no icefall/k2 import at module level). Project-owned, written independently from the
published formulas (P2 arXiv 2606.09342 Eqs.1-3, LoRA). NO source copied from the P2 repository (unlicensed).

Contents: numerical tolerances (fixed BEFORE any run), target-module selection, LoRA / CSSVD weight providers,
module wrapper (nn.Linear and ActivationDropoutAndLinear), merge/unwrap, adapter-only state, weighted-loss maths,
spectral statistics. Everything here is verified on CPU by tests/test_cp33_core.py (LOCAL_TEST_ONLY) and re-run on
Kaggle by cp33_stage.py (actual evidence).
"""
import math
import re
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

TOL_VERSION = "cp33-tol-v1"
# Tolerances: fixed before running (derived from fp32 eps=1.19e-7, fp64 eps=2.2e-16, dims<=1536). Never relaxed
# after seeing results; a changed tolerance requires a new TOL_VERSION and a new acceptance_criteria.json version.
TOL = {
    "identity_rel_fro_fp32": 1e-5,      # ||W'(K=0)-W_pre||_F / ||W_pre||_F, fp32 provider
    "identity_rel_fro_fp64": 1e-12,
    "svd_recon_rel_fro_fp64": 1e-12,    # ||U S V^T - W||_F/||W||_F computed in fp64
    "skew_abs": 0.0,                    # K + K^T must be exactly 0 by construction
    "orthog_dev_scale": 4.0,            # G=I-2K: G^T G - I = -4K^2 exactly, so ||G^T G - I||_F <= 4||K||_F^2 (+1e-6 fp slack)
    "merge_rel_fro_fp32": 1e-6,         # merged weight vs provider weight
    "forward_equiv_rel_fp32": 1e-5,     # factorised vs full reconstruction forward (relative max abs)
    "grad_equiv_rel_fp32": 1e-4,        # gradient wrt A, factorised vs full
    "wsum_rel_fp32": 1e-6,              # weighted-loss w==1 vs stock sum, relative
    "wgrad_rel_fp32": 1e-5,             # w==1 gradient vs stock, relative L2 of the gradient difference
    "ddp_grad_rel_fp32": 1e-4,          # distributed vs single-process reference gradient
    "frozen_exact": 0.0,                # frozen tensors must be bit-identical
    "fp16_finite": True,
    "model_identity_rel_fp32": 1e-4,    # model-level loss at adapter init vs stock loss (eval mode, same batch)
    "batch_invariance_rel": 1e-3,       # per-utterance loss alone vs inside a padded batch (informational)
    "ckpt_roundtrip_exact": 0.0,
    # ---- additive keys introduced by remediation attempt 1 (nothing above was relaxed) ----
    "ddp_avg_grad_rel_fp32": 1e-5,      # DDP gradient vs manual average of identically-seeded local gradients (same RNG stream)
    "ddp_loss_equiv_rel": 1e-3,         # sum of rank-local global-normalised losses vs single-process loss (eval, deterministic; padding effects ~1e-4)
    "fd_directional_rel": 2e-2,         # remediation 2: analytic directional derivative of the weighted loss vs central finite difference of the STOCK per-utterance reference objective (fp32 FD noise)
    "shared_graph_grad_rel": 1e-5,      # two gradients taken from ONE forward graph (stock vs overlay; per-utterance sum vs weighted)        # optimizer/scheduler state after save/load must be bit-identical
}

ACT_DROP_NAME = "ActivationDropoutAndLinear"


# ----------------------------------------------------------------------------- target selection
def family_of(name):
    if ".self_attn_weights." in name:
        return "attn_weights"
    if ".self_attn1." in name or ".self_attn2." in name:
        return "attn_value"
    if ".nonlin_attention." in name:
        return "nonlin_attention"
    if ".feed_forward" in name:
        return "feed_forward"
    if ".conv_module" in name:
        return "conv_linear"
    return "other"


def stack_of(name):
    m = re.match(r"^(?:module\.)?encoder\.encoders\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def is_target_class(m):
    return isinstance(m, nn.Linear) or type(m).__name__ == ACT_DROP_NAME


def encoder_linear_modules(model):
    """name -> module for every nn.Linear / ActivationDropoutAndLinear under encoder.encoders (expected 288)."""
    return {n: m for n, m in model.named_modules()
            if n.startswith("encoder.encoders.") and is_target_class(m) and getattr(m, "weight", None) is not None
            and m.weight.ndim == 2}


TARGET_SETS = {
    "T-all": lambda n: True,
    "T-ff": lambda n: family_of(n) == "feed_forward",
    "T-ff+conv": lambda n: family_of(n) in ("feed_forward", "conv_linear"),
    "T-s3": lambda n: stack_of(n) == 3,
    "T-s2-4": lambda n: stack_of(n) in (2, 3, 4),
    "T-up": lambda n: stack_of(n) in (3, 4, 5),
}


def select_targets(model, target_set):
    f = TARGET_SETS[target_set]
    return {n: m for n, m in encoder_linear_modules(model).items() if f(n)}


def cssvd_k(p, d):
    return int(p * d)  # paper: fraction p of the rank d=min(m,n); floor, same convention as peft_budget.py


def cssvd_budget(shapes, p):
    return sum(cssvd_k(p, min(m, n)) * (cssvd_k(p, min(m, n)) - 1) // 2 for m, n in shapes)


def lora_budget(shapes, r):
    return sum(r * (m + n) for m, n in shapes)


# ----------------------------------------------------------------------------- providers
class _Provider(nn.Module):
    kind = "base"

    def adapter_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters()}

    def load_adapter_state(self, sd):
        with torch.no_grad():
            for k, p in self.named_parameters():
                p.copy_(sd[k].to(p.device, p.dtype))


class LoRAWeight(_Provider):
    """W' = W + s*B@A, s = alpha/r. init='zeroB' (standard) or 'nonzero_identity' (PROJECT_VARIANT: B,A random
    non-zero, and the constant offset -s*B0@A0 is folded into W' so the function is identical at init; the offset is
    a non-persistent buffer. Purpose: parameters with non-zero RMS for ScaledAdam)."""
    kind = "lora"

    def __init__(self, weight_ref, r, alpha=None, init="zeroB", std=0.02, seed=0):
        super().__init__()
        self._ref = [weight_ref]  # reference, not registered (no duplicate parameter / state)
        m, n = weight_ref.shape
        self.r, self.scale, self.init = r, (alpha if alpha is not None else r) / r, init
        g = torch.Generator().manual_seed(seed)
        if init == "zeroB":
            A = torch.randn(r, n, generator=g) / math.sqrt(n)
            B = torch.zeros(m, r)
            off = None
        elif init == "nonzero_identity":
            A = torch.randn(r, n, generator=g) * std
            B = torch.randn(m, r, generator=g) * std
            off = (-self.scale * (B @ A)).to(weight_ref.dtype)
        else:
            raise ValueError(init)
        dev = weight_ref.device
        self.A = nn.Parameter(A.to(dev, torch.float32))
        self.B = nn.Parameter(B.to(dev, torch.float32))
        if off is None:
            self.offset = None
        else:
            self.register_buffer("offset", off.to(dev), persistent=False)

    def delta(self):
        return self.scale * (self.B @ self.A)

    def weight(self):
        w = self._ref[0].float() + self.delta()
        if self.offset is not None:
            w = w + self.offset.float()
        return w

    def merged_weight(self):
        with torch.no_grad():
            return self.weight()


class CSSVDWeight(_Provider):
    """CSSVD single-task provider. mode:
      'tail_rot'        : rotate the bottom-k singular directions (CSSVD, P2).  params k(k-1)/2
      'head_rot'        : rotate the top-k directions, no rescale (R4 control).  params k(k-1)/2
      'head_rot_rescale': top-k directions, rotation + learnable singular-value shifts (SSVD-inner-like, backup). k(k+1)/2
    W_pre = W_rest + U_S S_S V_S^T where the selected set S is tail or head; W_rest = W_pre - U_S S_S V_S^T is the
    'other' part (named W_head for tail mode). W' = W_rest + U_S (S_S + dS) (G V_S^T), G = I - 2K, K skew-symmetric
    built from A (strict upper triangle). G is an APPROXIMATE rotation (not Cayley)."""
    kind = "cssvd"

    def __init__(self, weight, p, mode="tail_rot", init_std=1e-4, seed=0, need_rest=True):
        super().__init__()
        assert mode in ("tail_rot", "head_rot", "head_rot_rescale"), mode
        self.mode = mode
        W64 = weight.detach().double().cpu()
        m, n = W64.shape
        d = min(m, n)
        k = cssvd_k(p, d)
        self.k, self.m, self.n, self.p = k, m, n, p
        U, S, Vh = torch.linalg.svd(W64, full_matrices=False)
        self.svd_recon_rel_fro_fp64 = float(torch.linalg.norm(U @ torch.diag(S) @ Vh - W64) / torch.linalg.norm(W64))
        sl = slice(d - k, d) if mode == "tail_rot" else slice(0, k)
        Us, Ss, Vs = U[:, sl], S[sl], Vh[sl, :].T
        rest = W64 - (Us * Ss) @ Vs.T          # no double counting of the selected set
        dev = weight.device
        # need_rest=False (factorised nn.Linear path): the cached pretrained weight lives in the base module.
        self.register_buffer("W_rest", rest.float().to(dev) if need_rest else None, persistent=False)
        self.register_buffer("U_s", Us.float().to(dev), persistent=False)
        self.register_buffer("S_s", Ss.float().to(dev), persistent=False)
        self.register_buffer("V_s", Vs.float().to(dev), persistent=False)
        g = torch.Generator().manual_seed(seed)
        self.A = nn.Parameter((torch.randn(k * (k - 1) // 2, generator=g) * init_std).to(dev))
        self.dS = nn.Parameter(torch.zeros(k, device=dev)) if mode == "head_rot_rescale" else None
        if k >= 2:
            iu = torch.triu_indices(k, k, 1)
            self.register_buffer("_iu", iu.to(dev), persistent=False)
        else:
            self.register_buffer("_iu", torch.zeros(2, 0, dtype=torch.long, device=dev), persistent=False)

    def K(self):
        k = self.k
        Km = torch.zeros(k, k, device=self.A.device, dtype=self.A.dtype)
        if k >= 2:
            Km = Km.index_put((self._iu[0], self._iu[1]), self.A)
        return Km - Km.T

    def G(self):
        return torch.eye(self.k, device=self.A.device, dtype=self.A.dtype) - 2.0 * self.K()

    def weight(self):
        assert self.W_rest is not None, "need_rest=False provider cannot reconstruct W'"
        with torch.autocast(device_type=self.A.device.type, enabled=False):
            S = self.S_s if self.dS is None else self.S_s + self.dS
            return self.W_rest + (self.U_s * S) @ (self.G() @ self.V_s.T)

    def delta_weight_factorised(self):
        """Delta W = U S (G-I) V^T = -2 U S K V^T (rotation-only modes)."""
        assert self.dS is None
        return -2.0 * (self.U_s * self.S_s) @ (self.K() @ self.V_s.T)

    def factorised_apply(self, x):
        """x @ Delta W^T computed without materialising W' or Delta W: (-2) * ((x V) K^T * S) U^T."""
        assert self.dS is None
        t = (x.float() @ self.V_s) @ self.K().T
        return -2.0 * ((t * self.S_s) @ self.U_s.T)

    def merged_weight(self):
        with torch.no_grad():
            return self.weight()

    def pre_weight(self):
        return self.W_rest + (self.U_s * self.S_s) @ self.V_s.T


# ----------------------------------------------------------------------------- wrapper
class AdaptedLinear(nn.Module):
    """Wraps a frozen nn.Linear / ActivationDropoutAndLinear and replaces its weight by the provider's non-leaf W'.
    mode 'full': W' reconstructed every forward. mode 'factorised' (CSSVD rotation-only, nn.Linear only):
    y = base(x) + x Delta W^T  (cached pretrained weight, base is the frozen original module)."""

    def __init__(self, base, provider, mode="full"):
        super().__init__()
        self.base = base
        self.provider = provider
        self.mode = mode
        self.is_act = type(base).__name__ == ACT_DROP_NAME
        if mode == "factorised":
            if self.is_act or provider.kind != "cssvd" or provider.dS is not None:
                raise ValueError("factorised mode: CSSVD rotation-only on plain nn.Linear only")
        for p_ in self.base.parameters():
            p_.requires_grad_(False)

    def forward(self, x):
        b = self.base
        if self.mode == "factorised":
            return b(x) + self.provider.factorised_apply(x)
        W = self.provider.weight()
        if not self.is_act:
            return F.linear(x, W, b.bias)
        mod = sys.modules[type(b).__module__]
        if not self.training or torch.jit.is_scripting() or torch.jit.is_tracing():
            fwd = {"SwooshL": mod.SwooshLForward, "SwooshR": mod.SwooshRForward}[b.activation]
            return F.linear(fwd(x), W, b.bias)
        return mod.ActivationDropoutAndLinearFunction.apply(x, W, b.bias, b.activation, float(b.dropout_p),
                                                            b.dropout_shared_dim)


def _parent(model, name):
    parts = name.split(".")
    par = model
    for p_ in parts[:-1]:
        par = getattr(par, p_)
    return par, parts[-1]


def inject(model, targets, make_provider, mode="full"):
    """Replace each target module by AdaptedLinear. Returns dict name -> wrapper. Freeze everything else
    is the caller's job (see freeze_all_but_adapters)."""
    out = {}
    for name, m in targets.items():
        prov = make_provider(name, m)
        w = AdaptedLinear(m, prov, mode=mode)
        par, leaf = _parent(model, name)
        setattr(par, leaf, w)
        out[name] = w
    return out


def freeze_all_but_adapters(model):
    for n, p in model.named_parameters():
        p.requires_grad_(".provider." in n)


def merge_and_unwrap(model):
    """Write W' into every wrapped base module and restore the original modules (same state_dict keys as stock)."""
    wrapped = [(n, m) for n, m in model.named_modules() if isinstance(m, AdaptedLinear)]
    for n, w in wrapped:
        with torch.no_grad():
            w.base.weight.copy_(w.provider.merged_weight().to(w.base.weight.dtype))
        par, leaf = _parent(model, n)
        setattr(par, leaf, w.base)
    return len(wrapped)


def adapter_state_dict(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if ".provider." in n}


def load_adapter_state_dict(model, sd):
    params = dict(model.named_parameters())
    missing = [k for k in sd if k not in params]
    if missing:
        raise KeyError(missing[:3])
    with torch.no_grad():
        for k, v in sd.items():
            params[k].copy_(v.to(params[k].device, params[k].dtype))


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------- weighted loss maths
def validate_weights(w, batch):
    w = torch.as_tensor(w, dtype=torch.float64).flatten()
    if w.numel() != batch:
        raise ValueError("weights shape %s != batch %d" % (tuple(w.shape), batch))
    if not torch.isfinite(w).all():
        raise ValueError("non-finite weight")
    if (w < 0).any():
        raise ValueError("negative weight")
    if float(w.sum()) <= 0.0:
        raise ValueError("all weights zero")
    return w


def normalised_weights(w, mode="rank", global_sum=None, global_n=None):
    """Return w_hat with  sum_i w_hat_i = N (N = local batch for 'rank', global batch for 'global').
    rank  : w_hat_i = w_i * N_loc / sum_loc w     (no communication; each rank's loss scale equals the stock sum)
    global: w_hat_i = w_i * N_glob / sum_glob w   (requires all-reduced sums; one global objective)
    Reference objective (single process, global batch): L_ref = sum_i w_hat_i * l_i  with 'global' normalisation.
    DDP averages rank gradients (1/R sum_r grad L_r) -> with 'global' normalisation DDP == (1/R) grad L_ref, the
    same 1/R convention as stock sum-reduction under DDP."""
    w = torch.as_tensor(w, dtype=torch.float64).flatten()
    if mode == "rank":
        return w * (w.numel() / float(w.sum()))
    if mode == "global":
        return w * (float(global_n) / float(global_sum))
    raise ValueError(mode)


def weighted_sum(per_utt, w_hat):
    return (per_utt * w_hat.to(per_utt.dtype).to(per_utt.device)).sum()


# ----------------------------------------------------------------------------- spectral statistics
P_LIST = (0.1, 0.2, 0.4, 0.5)


def spectral_stats(W):
    s = torch.linalg.svdvals(W.detach().double().cpu())
    d = s.numel()
    e = s ** 2
    tot = float(e.sum())
    pr = s / s.sum()
    ent = float(-(pr * torch.log(pr.clamp_min(1e-300))).sum())
    row = {
        "shape": list(W.shape), "d": d, "params": W.numel(),
        "sigma_max": float(s[0]), "sigma_min": float(s[-1]),
        "stable_rank": tot / float(e[0]),
        "effective_rank_entropy": math.exp(ent),   # Roy & Vetterli: exp(H(sigma/sum sigma))
        "effective_rank_95pct_energy": int((torch.cumsum(e, 0) / tot < 0.95).sum()) + 1,
    }
    for p in P_LIST:
        k = cssvd_k(p, d)
        row["k@p=%.1f" % p] = k
        row["tail_energy_frac@p=%.1f" % p] = float(e[d - k:].sum()) / tot if k else 0.0
        row["head_energy_frac@p=%.1f" % p] = float(e[:k].sum()) / tot if k else 0.0
        row["tail_over_head_energy@p=%.1f" % p] = (float(e[d - k:].sum()) / float(e[:k].sum())) if k else 0.0
    return row, s.tolist()
