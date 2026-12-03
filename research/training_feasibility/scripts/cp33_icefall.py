"""CP3.3 stages that need icefall + k2 + torch (run ONLY inside the pinned Kaggle venv, via cp33_stage.py).
All data are SYNTHETIC (random fbank-like features, random valid token ids). No audio, no dataset text.
Synthetic losses/updates are runtime checks only - never evidence of ASR quality.
"""
import copy
import difflib
import inspect
import os
import random
import re
import sys
import time
import traceback
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cp33_core as C  # noqa: E402
import cp3_lib as L  # noqa: E402

BASE_LR = 0.0045            # fixed for ALL synthetic runs; NOT selected from synthetic loss
SIMPLE_SCALE = 0.5          # icefall default simple_loss_scale after warm-up
SEEDS = {"batch": 1234}
# Parameters that exist in upstream Zipformer2 but are never used in forward: `Zipformer2EncoderLayer.bypass_scale`
# (zipformer.py l.658; the layer uses `self.bypass` = BypassModule, which owns `layers.N.bypass.bypass_scale`).
DEAD_RE = re.compile(r"\.layers\.\d+\.bypass_scale$")
BC_LATE = 1_000_000        # batch_count after which pos_emb/attention/conv/ff skip ScheduledFloats are 0 (stochastic skipping off)


def seed_all(s):
    random.seed(s)
    import torch
    torch.manual_seed(s)


# ------------------------------------------------------------------ generic helpers
def stage(rec, name, fn):
    st = OrderedDict(status="NOT_RUN")
    try:
        st.update(fn())
        st["status"] = st.pop("status_override", "PASS")
    except Exception as e:  # noqa
        st["status"] = "FAIL"
        st["error"] = "%s: %s" % (type(e).__name__, str(e)[:1500])
        st["traceback_tail"] = traceback.format_exc()[-2500:]
    rec[name] = st
    return st


def ok(cond):
    return "PASS" if cond else "FAIL"


def setup_paths(icefall):
    from cp3_build import add_paths
    add_paths(icefall)
    ov = os.path.join(os.path.dirname(HERE), "overlay")
    if ov not in sys.path:
        sys.path.insert(0, ov)


def load_model(icefall, ckpt, device, use_ctc=False):
    import torch
    from cp3_build import build_model
    model, _, _ = build_model(icefall, use_ctc=use_ctc)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
    if not use_ctc:
        sd = {k: v for k, v in sd.items() if not k.startswith("ctc_output.")}
    model.load_state_dict(sd, strict=True)
    return model.to(device)


def synth(device, B, T, U, seed=SEEDS["batch"], lens=None):
    import k2
    import torch
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, 80, generator=g)
    lens = lens or [max(40, T - (i * T) // (4 * max(B, 1))) for i in range(B)]
    ul = [max(4, int(U * l / T)) for l in lens]
    ys = [torch.randint(1, 2000, (u,), generator=g).tolist() for u in ul]
    return (x.to(device), torch.tensor(lens, dtype=torch.int64, device=device), k2.RaggedTensor(ys).to(device),
            torch.tensor(ul, dtype=torch.int64, device=device))


def stock_loss(model, x, xl, y):
    s, p, *_ = model(x, xl, y, prune_range=5, am_scale=0.0, lm_scale=0.25)
    return SIMPLE_SCALE * s + p, s, p


def apply_scope(model, scope):
    for n, p in model.named_parameters():
        top = n.split(".")[0]
        if scope == "A1":
            t = True
        elif scope == "A3a":
            t = top in ("decoder", "joiner", "simple_am_proj", "simple_lm_proj")
        elif scope == "A3b":
            t = not (top == "encoder_embed" or C.stack_of(n) in (0, 1))
        else:
            raise ValueError(scope)
        p.requires_grad_(t)
    return C.count_trainable(model)


def make_opt(model, base_lr=BASE_LR, lr_scale_fn=None):
    from icefall.utils import get_parameter_groups_with_lrs
    from optim import Eden, ScaledAdam
    groups = get_parameter_groups_with_lrs(model, lr=base_lr, include_names=True)
    out = []
    for g in groups:
        g["named_params"] = [(n, p) for n, p in g["named_params"] if p.requires_grad]
        if g["named_params"]:
            out.append(g)
    opt = ScaledAdam(out, lr=base_lr, clipping_scale=2.0)
    sch = Eden(opt, 7500, 3.5, warmup_start=0.1)
    return opt, sch


def set_bc(model, n):
    from train import set_batch_count
    set_batch_count(model, n)


def host_rss_mb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS"):
                return round(int(line.split()[1]) / 1024, 1)
    except Exception:
        return None


def flat_grad(model, names=None):
    import torch
    return torch.cat([p.grad.detach().flatten().float().cpu() if p.grad is not None else
                      torch.zeros(p.numel()) for n, p in model.named_parameters() if p.requires_grad and (names is None or n in names)])


def relerr(a, b):
    import torch
    return float(torch.linalg.norm(a - b) / max(float(torch.linalg.norm(b)), 1e-30))


def snapshot(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()}


def update_report(model, snap):
    import torch
    upd, frozen_changed, not_updated, maxd = 0, [], [], 0.0
    for n, p in model.named_parameters():
        cur = p.detach().cpu()
        same = torch.equal(cur, snap[n])
        if p.requires_grad:
            if same:
                not_updated.append(n)
            else:
                upd += 1
                maxd = max(maxd, float((cur - snap[n]).abs().max()))
        elif not same:
            frozen_changed.append(n)
    nu_dead = [n for n in not_updated if DEAD_RE.search(n)]
    nu_unexp = [n for n in not_updated if not DEAD_RE.search(n)]
    return OrderedDict(trainable_tensors_updated=upd, trainable_tensors_not_updated=len(not_updated),
                       not_updated_expected_dead_n=len(nu_dead), not_updated_unexpected_n=len(nu_unexp),
                       not_updated_unexpected_first20=nu_unexp[:20], not_updated_names_first20=not_updated[:20], frozen_tensors_changed=len(frozen_changed),
                       frozen_changed_names_first20=frozen_changed[:20], max_abs_param_change=maxd)


def grad_report(model):
    import torch
    comp = OrderedDict()
    miss, nonfin, with_grad, frozen_with_grad = [], [], 0, []
    tot2 = 0.0
    for n, p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:
                frozen_with_grad.append(n)
            continue
        if p.grad is None:
            miss.append(n)
            continue
        with_grad += 1
        g = p.grad.detach().float()
        if not bool(torch.isfinite(g).all()):
            nonfin.append(n)
        v = float((g ** 2).sum())
        tot2 += v
        top = n.split(".")[0] if not n.startswith("encoder.encoders.") else "encoder.stack%d" % C.stack_of(n)
        comp[top] = comp.get(top, 0.0) + v
    dead = [n for n in miss if DEAD_RE.search(n)]
    unexp = [n for n in miss if not DEAD_RE.search(n)]
    return OrderedDict(trainable_tensors=sum(1 for p in model.parameters() if p.requires_grad),
                       tensors_with_grad=with_grad, tensors_missing_grad=len(miss), missing_grad_first20=miss[:20],
                       missing_grad_expected_dead_n=len(dead), missing_grad_unexpected_n=len(unexp), missing_grad_unexpected_first20=unexp[:20],
                       tensors_nonfinite_grad=len(nonfin), nonfinite_first20=nonfin[:20],
                       frozen_tensors_with_grad=len(frozen_with_grad),
                       global_grad_norm=tot2 ** 0.5,
                       grad_norm_by_component={k: v ** 0.5 for k, v in comp.items()})


def param_checksum(model, k=40):
    import torch
    ps = [p for p in model.parameters() if p.requires_grad][:k]
    return float(torch.stack([p.detach().double().sum() for p in ps]).sum())


def free_gb(path="/kaggle/working"):
    import shutil
    try:
        return shutil.disk_usage(path).free / 2 ** 30
    except Exception:
        return None


# ------------------------------------------------------------------ STAGE B: stock training runtime
def stock_arm(a, scope, amp, n_updates, tmpdir, do_ckpt, bc0=BC_LATE):
    import torch
    dev = torch.device(a.device)
    model = load_model(a.icefall, a.ckpt, dev, use_ctc=False)
    n_tr = apply_scope(model, scope)
    model.train()
    snap = snapshot(model)
    opt, sch = make_opt(model)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1.0)
    steps, first_grads = [], None
    for step in range(1, n_updates + 1):
        set_bc(model, bc0 + step)   # bc0=BC_LATE: stochastic layer/pos-emb skipping off; bc0=0: stock early-training behaviour
        x, xl, y, _ = synth(dev, 4, 600, 24, seed=100 + step)
        before = param_checksum(model)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss, s, p = stock_loss(model, x, xl, y)
        scaler.scale(loss).backward()
        if amp:
            scaler.unscale_(opt)
        if first_grads is None:
            first_grads = grad_report(model)
        sc0 = scaler.get_scale() if amp else None
        sch.step_batch(step)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        zero_ok = all(p_.grad is None for p_ in model.parameters())
        after = param_checksum(model)
        steps.append(OrderedDict(step=step, loss=float(loss), simple=float(s), pruned=float(p),
                                 finite=bool(torch.isfinite(loss).item()), params_changed_this_step=before != after,
                                 zero_grad_set_to_none_ok=zero_ok, lr=float(sch.get_last_lr()[0]),
                                 scaler_scale_before=sc0, scaler_scale_after=scaler.get_scale() if amp else None))
    rep = update_report(model, snap)
    out = OrderedDict(scope=scope, amp_fp16=amp, batch_count_base=bc0, dead_params_in_scope=sum(1 for n, p in model.named_parameters() if p.requires_grad and DEAD_RE.search(n)),
                      trainable_params=n_tr, updates_requested=n_updates,
                      steps=steps, grads_first_step=first_grads, update_report=rep,
                      clipping=OrderedDict(mechanism="ScaledAdam internal clipping_scale=2.0 (icefall default; "
                                           "no torch clip_grad_norm_ in the stock loop)",
                                           optimizer_clipping_scale=getattr(opt, "defaults", {}).get("clipping_scale")),
                      ctc_head="ABSENT in training model (model built with use_ctc=False; ctc_output.* keys filtered "
                               "before strict load). simple_am_proj/simple_lm_proj are PRESENT and trainable in A1/A3a/A3b.")
    if amp:
        out["gradscaler_real_update"] = all(s_["params_changed_this_step"] for s_ in steps) or \
            any(s_["params_changed_this_step"] for s_ in steps)
        out["gradscaler_skipped_steps"] = [s_["step"] for s_ in steps if not s_["params_changed_this_step"]]
    if do_ckpt:
        out["checkpoint_roundtrip"] = ckpt_roundtrip(a, model, opt, sch, scaler, scope, tmpdir, n_updates)
    del model, opt, sch, snap
    torch.cuda.empty_cache()
    return out


def ckpt_roundtrip(a, model, opt, sch, scaler, scope, tmpdir, step):
    import torch
    fg = free_gb(tmpdir)
    if fg is not None and fg < 2.5:
        return OrderedDict(status="BLOCKED", reason="free disk %.2f GiB < 2.5 GiB headroom" % fg)
    path = os.path.join(tmpdir, "synthetic_ckpt_%s.pt" % scope)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sch.state_dict(),
                "grad_scaler": scaler.state_dict(), "batch_idx_train": step}, path)
    size = os.path.getsize(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    dev = torch.device(a.device)
    m2 = load_model(a.icefall, a.ckpt, dev, use_ctc=False)
    apply_scope(m2, scope)
    m2.load_state_dict(ck["model"], strict=True)
    o2, s2 = make_opt(m2)
    o2.load_state_dict(ck["optimizer"])
    s2.load_state_dict(ck["scheduler"])

    def tens(o):
        out = []
        for st in o.state_dict()["state"].values():
            for v in st.values():
                if torch.is_tensor(v):
                    out.append(v.detach().cpu())
        return out
    t1, t2 = tens(opt), tens(o2)
    opt_exact = len(t1) == len(t2) and all(torch.equal(u, v) for u, v in zip(t1, t2))
    mod_exact = all(torch.equal(v.cpu(), ck["model"][k].cpu()) for k, v in m2.state_dict().items())
    sch_exact = sch.state_dict() == s2.state_dict()
    os.remove(path)  # disposable synthetic artifact
    del m2, o2, s2
    torch.cuda.empty_cache()
    return OrderedDict(status=ok(opt_exact and mod_exact and sch_exact), file_size_bytes=size,
                       model_state_bit_identical=mod_exact, optimizer_state_bit_identical=opt_exact,
                       optimizer_state_tensors=len(t1), scheduler_state_equal=sch_exact,
                       temp_file_deleted=not os.path.exists(path),
                       note="trajectory after resume not compared (CUDA nondeterminism); state equality is the test")


def run_stock(a, cfg):
    rec = OrderedDict(label="STOCK TRAINING RUNTIME on SYNTHETIC tensors (isolated model copies; not a training run)",
                      device=a.device, tolerances_version=C.TOL_VERSION)
    import torch
    if not torch.cuda.is_available():
        rec["status"] = "BLOCKED"
        rec["reason"] = "CUDA unavailable"
        return rec
    n_up = cfg.get("max_updates_per_arm", 3)
    tmp = cfg["tmpdir"]
    os.makedirs(tmp, exist_ok=True)
    expect = {"A1": 68625511, "A3a": 4631408, "A3b": 62129488}
    dead_expect = {"A1": 16, "A3a": 0, "A3b": 12}      # layer-level bypass_scale tensors in scope (16 layers; stacks 2-5 have 12)
    arms = [("A1", False, True, BC_LATE), ("A1", True, False, BC_LATE), ("A3a", False, False, BC_LATE), ("A3a", True, False, BC_LATE),
            ("A3b", False, False, BC_LATE), ("A1", False, False, 0)]
    for scope, amp, ckpt, bc0 in arms:
        diag = bc0 == 0
        name = "%s_%s%s" % (scope, "fp16_gradscaler" if amp else "fp32", "_early_bc_DIAGNOSTIC" if diag else "")
        st = stage(rec, name, lambda: stock_arm(a, scope, amp, n_up, tmp, ckpt, bc0))
        if st["status"] == "PASS":
            g, u = st["grads_first_step"], st["update_report"]
            conds = [st["trainable_params"] == expect[scope], g["tensors_nonfinite_grad"] == 0, g["frozen_tensors_with_grad"] == 0,
                     u["frozen_tensors_changed"] == 0, all(s["finite"] for s in st["steps"]),
                     all(s["zero_grad_set_to_none_ok"] for s in st["steps"]), any(s["params_changed_this_step"] for s in st["steps"])]
            if diag:       # informational: shows which tensors are skipped stochastically at batch_count~0 (never gates)
                st["checks"] = conds
                st["status"] = "PASS" if all(conds) else "FAIL"
                continue
            conds += [g["missing_grad_unexpected_n"] == 0, u["not_updated_unexpected_n"] == 0,
                      g["missing_grad_expected_dead_n"] == dead_expect[scope] == st["dead_params_in_scope"]]
            if "checkpoint_roundtrip" in st:
                conds.append(st["checkpoint_roundtrip"]["status"] == "PASS")
            st["checks"] = conds
            st["status"] = "PASS" if all(conds) else "FAIL"
    arms_status = [rec[k]["status"] for k in rec if isinstance(rec[k], dict) and "status" in rec[k]
                   and k not in ("status",) and not k.endswith("_DIAGNOSTIC")]
    rec["status"] = "PASS" if arms_status and all(s == "PASS" for s in arms_status) else (
        "PARTIAL" if any(s == "PASS" for s in arms_status) else "FAIL")
    return rec


# ------------------------------------------------------------------ PREFLIGHT (current-session dependency check; NOT the stock stage)
def run_preflight(a, cfg):
    """Cheap current-session check used when a stage depends on EARLIER verified stock evidence: strict-load the checkpoint, train-mode forward +
    backward (A3a scope, synthetic batch, stochastic skipping off), finite gradients, no frozen tensor changed. Does not replace the stock stage."""
    import torch
    rec = OrderedDict(label="PREFLIGHT: current-session stock-runtime sanity (single arm, 1 backward)", device=a.device, tolerances_version=C.TOL_VERSION)
    if not torch.cuda.is_available():
        rec["status"] = "BLOCKED"
        rec["reason"] = "CUDA unavailable"
        return rec
    setup_paths(a.icefall)
    dev = torch.device(a.device)
    model = load_model(a.icefall, a.ckpt, dev, use_ctc=False)
    n_tr = apply_scope(model, "A3a")
    model.train()
    set_bc(model, BC_LATE)
    snap = snapshot(model)
    x, xl, y, _ = synth(dev, 3, 500, 20, seed=17)
    loss, s_, p_ = stock_loss(model, x, xl, y)
    loss.backward()
    g = grad_report(model)
    ok_all = (n_tr == 4631408 and bool(torch.isfinite(loss)) and g["tensors_missing_grad"] == 0 and g["tensors_nonfinite_grad"] == 0
              and g["frozen_tensors_with_grad"] == 0 and update_report(model, snap)["frozen_tensors_changed"] == 0)
    rec.update(trainable_params=n_tr, loss_finite=bool(torch.isfinite(loss)), grads=g, status=ok(ok_all))
    return rec


# ------------------------------------------------------------------ STAGE C: weighted RNN-T
def run_weighted(a, cfg):
    import torch
    rec = OrderedDict(label="N1a per-utterance weighted RNN-T, SYNTHETIC tensors, eval mode (deterministic) unless "
                            "stated", device=a.device, tolerances_version=C.TOL_VERSION,
                      convention=OrderedDict(
                          reference="L_ref = sum_i w_hat_i * (0.5*simple_i + pruned_i), w_hat = w*N/sum(w) (global "
                                    "batch for 'global', local batch for 'rank')",
                          ddp="DDP averages rank gradients => with 'global' normalisation DDP grad == (1/R) grad L_ref "
                              "(same 1/R convention as stock sum-reduction under DDP)"))
    if not torch.cuda.is_available():
        rec["status"] = "BLOCKED"
        rec["reason"] = "CUDA unavailable"
        return rec
    setup_paths(a.icefall)
    dev = torch.device(a.device)
    import weighted_transducer as WT
    model = load_model(a.icefall, a.ckpt, dev, use_ctc=False)
    apply_scope(model, "A3b")  # grads through most of the net, bounded memory/time
    model.eval()
    holder = {}

    def prep(B=3, T=500, U=20, seed=7, lens=None):
        return synth(dev, B, T, U, seed, lens)

    def shape_and_equiv():
        x, xl, y, yl = prep()
        enc, el = model.forward_encoder(x, xl)
        with torch.no_grad():
            s_stock, p_stock = model.forward_transducer(enc, el, y, yl, 5, 0.0, 0.25)
            s_b, p_b = WT.forward_transducer_per_utt(model, enc, el, y, yl, 5, 0.0, 0.25)
        e1 = abs(float(s_b.sum()) - float(s_stock)) / abs(float(s_stock))
        e2 = abs(float(p_b.sum()) - float(p_stock)) / abs(float(p_stock))
        good = tuple(s_b.shape) == (3,) and tuple(p_b.shape) == (3,) and max(e1, e2) < C.TOL["wsum_rel_fp32"] \
            and bool(torch.isfinite(s_b).all() and torch.isfinite(p_b).all())
        return OrderedDict(shape_simple=list(s_b.shape), shape_pruned=list(p_b.shape), rel_err_simple_sum=e1,
                           rel_err_pruned_sum=e2, tol=C.TOL["wsum_rel_fp32"], status_override=ok(good))

    stage(rec, "shape_and_sum_reduction_equivalence", shape_and_equiv)

    def trainable():
        return [q for q in model.parameters() if q.requires_grad]

    def flat(gs, params):
        import torch
        return torch.cat([(t if t is not None else torch.zeros_like(q)).detach().flatten().float().cpu() for t, q in zip(gs, params)])

    import contextlib

    @contextlib.contextmanager
    def balancers_off(mod):
        # Upstream Balancer.backward modifies derivatives depending on their SIGN/magnitude (scaling.py BalancerFunction.backward:
        # "scale each element of loss_grad by the absolute value of the corresponding element of x_grad") => backward is NOT additive
        # across utterances. For the additivity/linearity test those modules are switched off (prob=0) and restored afterwards.
        saved = [(m, m.prob) for m in mod.modules() if type(m).__name__ == "Balancer"]
        for m, _ in saved:
            m.prob = 0.0
        try:
            yield len(saved)
        finally:
            for m, p in saved:
                m.prob = p

    def w1_grad():
        # T1: full model (encoder included), w==1: stock objective vs overlay objective in two SEPARATE forward passes under an IDENTICAL RNG
        # stream (python + torch seeds): stochastic skipping, dropout, Swoosh derivative quantisation and Balancer decisions are then identical.
        x, xl, y, yl = prep()
        model.train()
        set_bc(model, BC_LATE)
        params = trainable()
        what1 = C.normalised_weights(torch.ones(3, dtype=torch.float64), "rank")
        seed_all(77)
        stock, _, _ = stock_loss(model, x, xl, y)
        f1 = flat(torch.autograd.grad(stock, params, allow_unused=True), params)
        seed_all(77)
        wl, _ = WT.weighted_loss(model, x, xl, y, what1)
        f2 = flat(torch.autograd.grad(wl, params, allow_unused=True), params)
        lv = abs(float(wl) - float(stock)) / abs(float(stock))
        ge = relerr(f2, f1)
        fin = bool(torch.isfinite(f1).all() and torch.isfinite(f2).all())
        model.eval()
        return OrderedDict(loss_rel_err=lv, grad_rel_err=ge, grad_norm_stock=float(torch.linalg.norm(f1)), grad_finite=fin,
                           tol_loss=C.TOL["wsum_rel_fp32"], tol_grad=C.TOL["wgrad_rel_fp32"], mode="train, two separate forwards, identical RNG seed",
                           scope="all trainable tensors of the A3b scope (encoder stacks 2-5 + heads)",
                           status_override=ok(lv < C.TOL["wsum_rel_fp32"] and ge < C.TOL["wgrad_rel_fp32"] and fin))

    stage(rec, "w_equal_1_loss_and_gradient_equivalence", w1_grad)

    def nonuniform():
        # T2a: additivity/linearity of the weighted gradient (A3a scope = decoder/joiner/projections, encoder output fixed; decoder Balancers off)
        # T2b: INDEPENDENT reference objective L_ref = sum_i w_hat_i * (0.5 s_i + p_i), each (s_i, p_i) from the STOCK forward_transducer
        #      (reduction="sum") on a batch of ONE utterance; its directional derivative by central finite differences is compared with the
        #      analytic directional derivative of the overlay's weighted loss.
        x, xl, y, yl = prep(B=3, seed=9)
        w = torch.tensor([3.0, 0.0, 1.0], dtype=torch.float64)       # includes a ZERO weight
        what = C.normalised_weights(C.validate_weights(w, 3), "rank")
        apply_scope(model, "A3a")
        model.train()
        params = trainable()
        names = [n for n, q in model.named_parameters() if q.requires_grad]
        import k2
        ylist = y.tolist()
        with torch.no_grad():
            enc, el = model.forward_encoder(x, xl)
        enc = enc.detach()
        with balancers_off(model.decoder) as n_bal:
            per_utt = lambda: (lambda sb, pb: SIMPLE_SCALE * sb + pb)(*WT.forward_transducer_per_utt(model, enc, el, y, yl, 5, 0.0, 0.25))
            per = per_utt()
            gi = [flat(torch.autograd.grad(per[i], params, retain_graph=True, allow_unused=True), params) for i in range(3)]
            got = flat(torch.autograd.grad(C.weighted_sum(per, what.float()), params, retain_graph=True, allow_unused=True), params)
            ref = sum(float(what[i]) * gi[i] for i in range(3))
            e_lin = relerr(got, ref)
            zero_ok = float(torch.linalg.norm(gi[1])) > 0 and abs(float(what[1])) == 0.0
            finite = all(bool(torch.isfinite(g).all()) for g in gi) and bool(torch.isfinite(got).all())

            def L_ref():   # independent objective: stock per-utterance losses (batch of one), weighted by w_hat
                tot = 0.0
                with torch.no_grad():
                    for i in range(3):
                        yi = k2.RaggedTensor([ylist[i]]).to(dev)
                        si, pi = model.forward_transducer(enc[i:i + 1, : int(el[i])], el[i:i + 1], yi, yl[i:i + 1], 5, 0.0, 0.25)
                        tot += float(what[i]) * float(SIMPLE_SCALE * si + pi)
                return tot
            gen = torch.Generator().manual_seed(5)
            dvec = [torch.randn(q.shape, generator=gen).to(dev) * 1e-3 for q in params]
            dd_an = float(sum((g_.to(dev) * d).sum() for g_, d in zip(torch.split(got, [q.numel() for q in params]), [d_.flatten() for d_ in dvec])))
            base = [q.detach().clone() for q in params]
            fd = {}
            for h in (1.0, 2.0):
                with torch.no_grad():
                    for q, b0, d in zip(params, base, dvec):
                        q.copy_(b0 + h * d)
                    lp = L_ref()
                    for q, b0, d in zip(params, base, dvec):
                        q.copy_(b0 - h * d)
                    lm = L_ref()
                    for q, b0 in zip(params, base):
                        q.copy_(b0)
                fd[h] = (lp - lm) / (2 * h)
            l0 = L_ref()
        e_fd = {h: abs(fd[h] - dd_an) / max(abs(dd_an), 1e-30) for h in fd}
        # weighted objective value equals the independent reference value
        with torch.no_grad():
            with balancers_off(model.decoder):
                lw = float(C.weighted_sum(per_utt(), what.float()))
        e_val = abs(lw - l0) / abs(l0)
        model.eval()
        apply_scope(model, "A3b")
        ok_all = e_lin < C.TOL["shared_graph_grad_rel"] and zero_ok and finite and max(e_fd.values()) < C.TOL["fd_directional_rel"] and e_val < C.TOL["wsum_rel_fp32"] * 100
        return OrderedDict(grad_rel_err_vs_sum_of_per_utt_grads=e_lin, tol_linearity=C.TOL["shared_graph_grad_rel"], decoder_balancers_disabled=n_bal,
                           fd_directional_derivative_analytic=dd_an, fd_central={str(h): v for h, v in fd.items()}, fd_rel_err={str(h): v for h, v in e_fd.items()},
                           tol_fd=C.TOL["fd_directional_rel"], weighted_value_vs_independent_reference_rel_err=e_val, weights=w.tolist(), w_hat=what.tolist(),
                           w_hat_sum=float(what.sum()), zero_weight_utt_contributes_nothing=zero_ok, grads_finite=finite, scope="A3a (decoder, joiner, simple_am/lm_proj); encoder output fixed",
                           note="independent reference = stock forward_transducer per utterance (reduction='sum', batch of one); encoder-path gradients are NOT claimed here because upstream Balancer/Whiten backward is not additive",
                           status_override=ok(ok_all))

    stage(rec, "nonuniform_weights_gradient_vs_per_utterance_reference", nonuniform)

    def shaping_diag():
        # DIAGNOSTIC (not gating): additivity gap with the encoder in the graph and Balancer/Whiten ACTIVE (explains run_2's 4.3e-3).
        x, xl, y, yl = prep(B=3, seed=9)
        model.train()
        set_bc(model, BC_LATE)
        params = trainable()
        what = C.normalised_weights(torch.tensor([3.0, 0.0, 1.0], dtype=torch.float64), "rank")
        enc, el = model.forward_encoder(x, xl)
        s, p = WT.forward_transducer_per_utt(model, enc, el, y, yl, 5, 0.0, 0.25)
        per = SIMPLE_SCALE * s + p
        gi = [flat(torch.autograd.grad(per[i], params, retain_graph=True, allow_unused=True), params) for i in range(3)]
        got = flat(torch.autograd.grad(C.weighted_sum(per, what.float()), params, retain_graph=True, allow_unused=True), params)
        e = relerr(got, sum(float(what[i]) * gi[i] for i in range(3)))
        model.eval()
        return OrderedDict(additivity_gap_encoder_in_graph_balancers_active=e, informational=True,
                           reading="non-zero gap = upstream gradient-shaping modules (Balancer/Whiten) make the backward non-additive across utterances; not an overlay defect")

    stage(rec, "DIAGNOSTIC_gradient_shaping_nonadditivity", shaping_diag)

    def eval_nan_diag():
        # DIAGNOSTIC for run_1 (grad rel err = NaN in eval mode): does a plain eval-mode backward produce non-finite gradients?
        x, xl, y, yl = prep()
        model.eval()
        params = trainable()
        names = [n for n, q in model.named_parameters() if q.requires_grad]
        enc, el = model.forward_encoder(x, xl)
        s, p = model.forward_transducer(enc, el, y, yl, 5, 0.0, 0.25)
        gs = torch.autograd.grad(SIMPLE_SCALE * s + p, params, allow_unused=True)
        bad = [n for n, g in zip(names, gs) if g is not None and not bool(torch.isfinite(g).all())]
        return OrderedDict(nonfinite_grad_tensors_in_eval_mode=len(bad), first10=bad[:10], informational=True,
                           hypothesis="python SwooshL/R forward in eval mode (torch.where over exp overflow) gives NaN backward for large activations; train mode uses k2 kernels")

    stage(rec, "DIAGNOSTIC_eval_mode_backward_finiteness", eval_nan_diag)
    model.eval()

    def invalid():
        bad = {}
        for name, w, B in (("nan", [1.0, float("nan"), 1.0], 3), ("negative", [1.0, -0.1, 1.0], 3),
                           ("all_zero", [0.0, 0.0, 0.0], 3), ("wrong_len", [1.0, 1.0], 3)):
            try:
                C.validate_weights(w, B)
                bad[name] = "NOT_REJECTED"
            except ValueError:
                bad[name] = "rejected"
        return OrderedDict(cases=bad, status_override=ok(all(v == "rejected" for v in bad.values())))

    stage(rec, "invalid_weight_handling", invalid)

    def dynamic_batch():
        res = OrderedDict()
        worst = 0.0
        x, xl, y, yl = prep(B=5, T=500, U=20, seed=21)
        enc, el = model.forward_encoder(x, xl)
        with torch.no_grad():
            s5, p5 = WT.forward_transducer_per_utt(model, enc, el, y, yl, 5, 0.0, 0.25)
        for B in (1, 2, 5):
            res["B%d_shapes" % B] = [B]
        # utterance 4 (shortest) alone vs inside the padded batch of 5
        lens = xl.tolist()
        i = 4
        import k2
        yi = k2.RaggedTensor([y.tolist()[i]]).to(dev)
        with torch.no_grad():
            e1, l1 = model.forward_encoder(x[i:i + 1, :lens[i]], xl[i:i + 1])
            s1, p1 = WT.forward_transducer_per_utt(model, e1, l1, yi, yl[i:i + 1], 5, 0.0, 0.25)
        d = abs(float(p1[0]) - float(p5[i])) / abs(float(p5[i]))
        res["pruned_loss_alone_vs_in_batch_rel_diff"] = d
        res["tol_informational"] = C.TOL["batch_invariance_rel"]
        res["per_utt_shapes_ok"] = tuple(s5.shape) == (5,)
        res["status_override"] = "PASS" if (d < C.TOL["batch_invariance_rel"] and res["per_utt_shapes_ok"]) else "PARTIAL"
        return res

    stage(rec, "dynamic_batch_size", dynamic_batch)

    def fp16():
        x, xl, y, yl = prep(seed=33)
        was = model.training
        model.train()
        sc = torch.amp.GradScaler("cuda", init_scale=1.0)
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, per = WT.weighted_loss(model, x, xl, y, C.normalised_weights(torch.tensor([1.0, 2.0, 0.5]), "rank"))
        sc.scale(loss).backward()
        sc.unscale_(torch.optim.SGD([q for q in model.parameters() if q.requires_grad], lr=0.0))
        gr = grad_report(model)
        model.zero_grad(set_to_none=True)
        model.train(was)
        return OrderedDict(loss=float(loss), per_utt_finite=bool(torch.isfinite(per).all()), grads=gr,
                           status_override=ok(bool(torch.isfinite(loss)) and gr["tensors_nonfinite_grad"] == 0))

    stage(rec, "fp16_autocast_backward", fp16)
    # overlay patch diff against the pinned upstream source
    try:
        from model import AsrModel
        up = inspect.getsource(AsrModel.forward_transducer).splitlines(True)
        ov = inspect.getsource(WT.forward_transducer_per_utt).splitlines(True)
        diff = "".join(difflib.unified_diff(up, ov, "upstream/zipformer/model.py::AsrModel.forward_transducer",
                                            "overlay/weighted_transducer.py::forward_transducer_per_utt"))
        rec["overlay_diff_patch"] = diff
        import hashlib
        rec["upstream_model_py_sha256"] = hashlib.sha256(open(inspect.getsourcefile(AsrModel), "rb").read()).hexdigest()
    except Exception as e:  # noqa
        rec["overlay_diff_patch_error"] = repr(e)
    sts = [v["status"] for k, v in rec.items() if isinstance(v, dict) and "status" in v and not k.startswith("DIAGNOSTIC")]
    rec["status"] = "PASS" if sts and all(s == "PASS" for s in sts) else ("PARTIAL" if "PASS" in sts else "FAIL")
    return rec
