"""CP3.3 stages D (LoRA), E (spectral), F (CSSVD), G (optimizer), I (resource). Venv-only; synthetic data only."""
import csv
import json
import os
import re
import sys
import threading
import time
import zlib
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cp33_core as C  # noqa: E402
import cp33_icefall as I  # noqa: E402
from cp33_icefall import ok, stage  # noqa: E402

EXPECT_BUDGET = {"cssvd_p0.4_all": 2231986, "lora_r8_all": 2067456, "n_targets": 288}   # from peft_budget_table.csv (DERIVED)
REAL_LINEAR = "encoder.encoders.3.encoder.layers.0.feed_forward1.in_proj"
REAL_ACTDROP = "encoder.encoders.3.encoder.layers.0.feed_forward1.out_proj"


def seed_of(name):
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def lora_builder(init="zeroB", r=8):
    return lambda n, m: C.LoRAWeight(m.weight, r, init=init, std=0.02, seed=seed_of(n))


def cssvd_builder(mode="tail_rot", p=0.4, std=1e-4, factorised=False):
    return lambda n, m: C.CSSVDWeight(m.weight, p, mode, init_std=std, seed=seed_of(n),
                                      need_rest=not (factorised and type(m).__name__ != C.ACT_DROP_NAME))


def get_mod(model, name):
    m = model
    for p in name.split("."):
        m = getattr(m, p)
    return m


def real_module_test(model, name, builder, device, amp):
    """Wrap ONE real module (clone of its parent state kept) and test identity/grad/frozen/merge. Restores model."""
    import torch
    base = get_mod(model, name)
    par, leaf = C._parent(model, name)
    w0 = base.weight.detach().clone()
    prov = builder(name, base)
    wrapper = C.AdaptedLinear(base, prov)
    setattr(par, leaf, wrapper)
    out = OrderedDict(module=name, cls=type(base).__name__, shape=list(w0.shape),
                      adapter_params=sum(p.numel() for p in prov.parameters()))
    try:
        if hasattr(prov, "A") and isinstance(prov, C.CSSVDWeight):
            keep = prov.A.detach().clone()
            with torch.no_grad():
                prov.A.zero_()
        x = torch.randn(2, 30, w0.shape[1], device=device)
        in_train = model.training
        res = {}
        for mode_train in (False, True):
            wrapper.train(mode_train)
            torch.manual_seed(0)           # identical dropout mask for both calls (icefall dropout_p can be > 0)
            y_ad = wrapper(x)
            torch.manual_seed(0)
            y_ref = base(x)
            res["identity_rel_err_%s" % ("train" if mode_train else "eval")] = float(
                (y_ad - y_ref).abs().max() / y_ref.abs().max().clamp_min(1e-12))
        if hasattr(prov, "A") and isinstance(prov, C.CSSVDWeight):
            with torch.no_grad():
                prov.A.copy_(keep)
        # grad flow + frozen integrity (SGD on adapter params only)
        wrapper.train(True)
        loss = wrapper(x).float().pow(2).mean()
        loss.backward()
        out["adapter_grad_finite"] = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in prov.parameters())
        out["adapter_grad_nonzero_tensors"] = sum(int(p.grad is not None and bool((p.grad != 0).any())) for p in prov.parameters())
        out["base_weight_grad_is_none"] = base.weight.grad is None
        opt = torch.optim.SGD(list(prov.parameters()), lr=1e-2)
        opt.step()
        out["frozen_exact"] = bool(torch.equal(base.weight.detach(), w0))
        W_adapt = prov.weight().detach().clone()
        y_adapted = wrapper.eval()(x).detach()
        # merge
        with torch.no_grad():
            base.weight.copy_(prov.merged_weight())
        setattr(par, leaf, base)
        y_merged = base.eval()(x).detach()
        out["merge_rel_err"] = float((y_merged - y_adapted).abs().max() / y_adapted.abs().max().clamp_min(1e-12))
        out["merge_weight_rel_fro"] = float(torch.linalg.norm(base.weight.detach() - W_adapt) / torch.linalg.norm(W_adapt))
        # fp16 autocast (GPU only)
        if amp:
            setattr(par, leaf, wrapper)
            wrapper.train(True)
            with torch.autocast("cuda", dtype=torch.float16):
                y16 = wrapper(x)
            out["fp16_finite"] = bool(torch.isfinite(y16).all())
            y16.float().sum().backward()
            out["fp16_adapter_grad_finite"] = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in prov.parameters())
            setattr(par, leaf, base)
        out.update(res)
        out["status"] = ok(
            res["identity_rel_err_eval"] < 1e-5 and res["identity_rel_err_train"] < 1e-5 and out["adapter_grad_finite"]
            and out["base_weight_grad_is_none"] and out["frozen_exact"] and out["merge_rel_err"] < 1e-4
            and out["merge_weight_rel_fro"] < C.TOL["merge_rel_fro_fp32"] and (not amp or (out["fp16_finite"] and out["fp16_adapter_grad_finite"])))
    finally:
        setattr(par, leaf, base)
        with torch.no_grad():
            base.weight.copy_(w0)
    return out


def model_level_test(a, builder, target_set, name, mode="full", set_A_zero=False, with_amp=True):
    """Inject over a target set into the REAL model; identity vs stock, frozen integrity, grads, adapter save/load,
    merge + strict load. Uses plain SGD on adapter params only (optimizer compatibility is stage G)."""
    import torch
    dev = torch.device(a.device)
    model = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
    stock_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    x, xl, y, _ = I.synth(dev, 3, 500, 20, seed=77)
    model.eval()
    with torch.no_grad():
        l_stock, _, _ = I.stock_loss(model, x, xl, y)
    targets = C.select_targets(model, target_set)
    shapes = [tuple(m.weight.shape) for m in targets.values()]
    t0 = time.perf_counter()
    wr = C.inject(model, targets, builder, mode=mode)
    build_s = time.perf_counter() - t0
    C.freeze_all_but_adapters(model)
    n_tr = C.count_trainable(model)
    out = OrderedDict(name=name, target_set=target_set, n_targets=len(targets),
                      n_actdrop=sum(1 for m in targets.values() if type(m).__name__ == C.ACT_DROP_NAME),
                      trainable_params=n_tr, build_seconds=round(build_s, 2))
    provs = [w.provider for w in wr.values()]
    if set_A_zero:
        with torch.no_grad():
            for p_ in provs:
                if isinstance(p_, C.CSSVDWeight):
                    p_.A.zero_()
    model.eval()
    with torch.no_grad():
        l_ad, _, _ = I.stock_loss(model, x, xl, y)
    out["identity_loss_rel_err"] = abs(float(l_ad) - float(l_stock)) / abs(float(l_stock))
    frozen0 = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if not p.requires_grad}
    model.train()
    loss, _, _ = I.stock_loss(model, x, xl, y)
    loss.backward()
    ad = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    out["adapter_tensors"] = len(ad)
    out["adapter_tensors_with_grad"] = sum(int(p.grad is not None) for _, p in ad)
    out["adapter_tensors_nonfinite_grad"] = sum(int(p.grad is not None and not bool(torch.isfinite(p.grad).all())) for _, p in ad)
    out["adapter_tensors_nonzero_grad"] = sum(int(p.grad is not None and bool((p.grad != 0).any())) for _, p in ad)
    out["frozen_tensors_with_grad"] = sum(int(p.grad is not None) for n, p in model.named_parameters() if not p.requires_grad)
    opt = torch.optim.SGD([p for _, p in ad], lr=1e-2)
    opt.step()
    opt.zero_grad(set_to_none=True)
    out["frozen_exact_after_step"] = all(torch.equal(p.detach().cpu(), frozen0[n]) for n, p in model.named_parameters() if not p.requires_grad)
    # adapter-only serialization
    ck = C.adapter_state_dict(model)
    import tempfile
    with tempfile.TemporaryDirectory(dir=os.path.dirname(a.out) or None) as td:
        pth = os.path.join(td, "adapter_only.pt")
        torch.save(ck, pth)
        out["adapter_only_file_bytes"] = os.path.getsize(pth)
        loaded = torch.load(pth, map_location="cpu", weights_only=True)
    out["adapter_only_roundtrip_exact"] = all(torch.equal(loaded[k], v) for k, v in ck.items())
    model.eval()
    with torch.no_grad():
        l_after, _, _ = I.stock_loss(model, x, xl, y)
        if with_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                l16, _, _ = I.stock_loss(model, x, xl, y)
            out["fp16_eval_loss_finite"] = bool(torch.isfinite(l16))
    # merge -> stock-shaped model
    n_merged = C.merge_and_unwrap(model)
    out["merged_modules"] = n_merged
    with torch.no_grad():
        l_merged, _, _ = I.stock_loss(model, x, xl, y)
    out["merge_loss_rel_err"] = abs(float(l_merged) - float(l_after)) / abs(float(l_after))
    keys_ok = set(model.state_dict()) == set(stock_sd)
    out["post_merge_state_keys_equal_stock"] = keys_ok
    fresh = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
    try:
        fresh.load_state_dict({k: v for k, v in model.state_dict().items()}, strict=True)
        out["post_merge_strict_load"] = True
    except Exception as e:  # noqa
        out["post_merge_strict_load"] = False
        out["post_merge_strict_load_error"] = str(e)[:300]
    out["loss_changed_by_adapter_step"] = abs(float(l_after) - float(l_stock)) / abs(float(l_stock))
    del model, fresh
    torch.cuda.empty_cache()
    return out, shapes


def judge_model_level(o, expect_budget=None, allow_zero_grad=False):
    c = [o["identity_loss_rel_err"] < C.TOL["model_identity_rel_fp32"], o["adapter_tensors_with_grad"] == o["adapter_tensors"],
         o["adapter_tensors_nonfinite_grad"] == 0, o["frozen_tensors_with_grad"] == 0, o["frozen_exact_after_step"],
         o["adapter_only_roundtrip_exact"], o["merge_loss_rel_err"] < 1e-4, o["post_merge_state_keys_equal_stock"],
         o["post_merge_strict_load"], o["n_targets"] == EXPECT_BUDGET["n_targets"] or o["target_set"] != "T-all"]
    c.append(o["adapter_tensors_nonzero_grad"] > 0)   # LoRA zeroB: B tensors have non-zero grads even though dL/dA == 0
    if expect_budget is not None:
        c.append(o["trainable_params"] == expect_budget)
    return ok(all(c))


# ------------------------------------------------------------------ STAGE D: LoRA
def run_lora(a, cfg):
    import torch
    rec = OrderedDict(label="LoRA control (project-owned), SYNTHETIC tensors, real weights", device=a.device,
                      tolerances_version=C.TOL_VERSION)
    if not torch.cuda.is_available():
        rec["status"] = "BLOCKED"
        rec["reason"] = "CUDA unavailable"
        return rec
    I.setup_paths(a.icefall)
    dev = torch.device(a.device)
    holder = {}

    def budgets():
        model = I.load_model(a.icefall, a.ckpt, torch.device("cpu"), use_ctc=False)
        t = C.encoder_linear_modules(model)
        out = OrderedDict(n_targets=len(t), n_nn_linear=sum(1 for m in t.values() if isinstance(m, torch.nn.Linear)),
                          n_actdrop=sum(1 for m in t.values() if type(m).__name__ == C.ACT_DROP_NAME), sets=OrderedDict())
        for ts in C.TARGET_SETS:
            sh = [tuple(m.weight.shape) for n, m in t.items() if C.TARGET_SETS[ts](n)]
            out["sets"][ts] = OrderedDict(n=len(sh), weights=sum(o * i for o, i in sh),
                                          lora_r8=C.lora_budget(sh, 8), lora_r9=C.lora_budget(sh, 9),
                                          cssvd_p0_4=C.cssvd_budget(sh, 0.4), cssvd_p0_5=C.cssvd_budget(sh, 0.5))
        out["names_sha256"] = __import__("hashlib").sha256("\n".join(sorted(t)).encode()).hexdigest()
        out["expected"] = EXPECT_BUDGET
        good = out["n_targets"] == 288 and out["sets"]["T-all"]["cssvd_p0_4"] == EXPECT_BUDGET["cssvd_p0.4_all"] \
            and out["sets"]["T-all"]["lora_r8"] == EXPECT_BUDGET["lora_r8_all"] and out["n_actdrop"] == 80
        out["status_override"] = ok(good)
        return out

    stage(rec, "exact_budgets_and_target_inventory", budgets)

    def mods():
        model = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
        res = OrderedDict()
        for init in ("zeroB", "nonzero_identity"):
            res["nn.Linear_" + init] = real_module_test(model, REAL_LINEAR, lora_builder(init), dev, True)
            res["ActDrop_" + init] = real_module_test(model, REAL_ACTDROP, lora_builder(init), dev, True)
        res["status_override"] = ok(all(v["status"] == "PASS" for v in res.values()))
        return res

    stage(rec, "module_level_real_modules", mods)

    def full():
        res = OrderedDict()
        for init in ("zeroB", "nonzero_identity"):
            o, _ = model_level_test(a, lora_builder(init, 8), "T-all", "lora_r8_%s" % init)
            o["status"] = judge_model_level(o, EXPECT_BUDGET["lora_r8_all"], allow_zero_grad=(init == "zeroB"))
            res[init] = o
        # LoRA zeroB: dL/dA == 0 exactly at B=0 (expected, documented), so only B receives non-zero grads
        res["note_zeroB"] = "with B=0 the gradient of A is exactly zero at step 1; only B moves (standard LoRA)"
        res["status_override"] = ok(all(res[k]["status"] == "PASS" for k in ("zeroB", "nonzero_identity")))
        return res

    if rec["module_level_real_modules"]["status"] == "PASS":
        stage(rec, "model_level_T_all_r8", full)
    else:
        rec["model_level_T_all_r8"] = OrderedDict(status="BLOCKED", reason="module-level tests did not PASS")
    sts = [v["status"] for v in rec.values() if isinstance(v, dict) and "status" in v]
    rec["status"] = "PASS" if sts and all(s == "PASS" for s in sts) else ("PARTIAL" if "PASS" in sts else "FAIL")
    return rec


# ------------------------------------------------------------------ STAGE E: spectral
LIN_RE = re.compile(r"\.(in_proj|out_proj|linear_pos)\.weight$")


def run_spectral(a, cfg):
    import torch
    rec = OrderedDict(label="Singular-value spectra of encoder linear weights (diagnostic only; CPU)",
                      interpretation_rules=[
                          "diagnostic only: low tail energy does NOT prove the tail carries no important knowledge",
                          "head preservation in weight space does NOT prove Vietnamese ASR preservation",
                          "no tail-energy threshold is used as a gate", "no inference about which layer recognises "
                          "English can be drawn from spectra"],
                      p_to_rank="k = int(p*d), d=min(m,n) (floor; same as CSSVD budget)")
    torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)["model"]
    names = sorted(n for n, v in sd.items() if n.startswith("encoder.encoders.") and v.ndim == 2 and LIN_RE.search(n))
    rec["n_matrices"] = len(names)
    rec["names_sha256"] = __import__("hashlib").sha256("\n".join(n[:-len(".weight")] for n in names).encode()).hexdigest()
    rows, sv = [], OrderedDict()
    t0 = time.perf_counter()
    for n in names:
        mod = n[:-len(".weight")]
        r, s = C.spectral_stats(sd[n])
        r = OrderedDict(name=mod, stack=C.stack_of(n), family=C.family_of(n), **r)
        r["shape"] = "x".join(map(str, r["shape"]))
        rows.append(r)
        sv[mod] = [round(v, 6) for v in s]
    rec["svd_seconds"] = round(time.perf_counter() - t0, 1)
    out = os.path.dirname(a.out)
    with open(os.path.join(out, "spectral_per_matrix.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "spectral_singular_values.json"), "w") as f:
        json.dump(sv, f)
    import statistics as st
    groups = OrderedDict([("all", lambda r: True), ("attention(weights+value)", lambda r: r["family"] in ("attn_weights", "attn_value")),
                          ("feed_forward", lambda r: r["family"] == "feed_forward"),
                          ("conv_linear", lambda r: r["family"] == "conv_linear"),
                          ("nonlin_attention", lambda r: r["family"] == "nonlin_attention"),
                          ("stack3", lambda r: r["stack"] == 3)] +
                         [("stack%d" % s, (lambda s_: lambda r: r["stack"] == s_)(s)) for s in (0, 1, 2, 4, 5)])
    agg = []
    for g, f in groups.items():
        sel = [r for r in rows if f(r)]
        if not sel:
            continue
        row = OrderedDict(group=g, n=len(sel), params=sum(r["params"] for r in sel),
                          median_stable_rank=st.median(r["stable_rank"] for r in sel),
                          median_effective_rank_entropy=st.median(r["effective_rank_entropy"] for r in sel),
                          median_effective_rank_95pct_energy=st.median(r["effective_rank_95pct_energy"] for r in sel))
        for p in C.P_LIST:
            k = "tail_energy_frac@p=%.1f" % p
            row["median_" + k] = st.median(r[k] for r in sel)
            row["min_" + k] = min(r[k] for r in sel)
            row["max_" + k] = max(r[k] for r in sel)
        agg.append(row)
    with open(os.path.join(out, "spectral_group_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0]))
        w.writeheader()
        w.writerows(agg)
    rec["group_summary"] = agg
    rec["status"] = ok(len(names) == 288 and all(r["sigma_max"] > 0 for r in rows))
    return rec


# ------------------------------------------------------------------ STAGE F: CSSVD
def run_cssvd(a, cfg):
    import torch
    rec = OrderedDict(label="CSSVD single-task tail rotation (project-owned, from published formulas), SYNTHETIC "
                            "tensors, real weights. PROJECT_VARIANT: W_head_eff = W_pre - U_T S_T V_T^T (algebraically "
                            "= head, avoids SVD-error double counting)", device=a.device,
                      tolerances_version=C.TOL_VERSION, tolerances=C.TOL)
    if not torch.cuda.is_available():
        rec["status"] = "BLOCKED"
        rec["reason"] = "CUDA unavailable"
        return rec
    I.setup_paths(a.icefall)
    dev = torch.device(a.device)

    def synthetic_math():
        res = OrderedDict()
        for shape in ((96, 40), (40, 96), (64, 64)):
            for dt in (torch.float64, torch.float32):
                g = torch.Generator().manual_seed(1)
                W = torch.randn(*shape, generator=g, dtype=dt)
                prov = C.CSSVDWeight(W, 0.5, "tail_rot", init_std=0.05)
                k = prov.k
                pre = prov.pre_weight().double()
                with torch.no_grad():
                    A_keep = prov.A.clone()
                    prov.A.zero_()
                ident = float(torch.linalg.norm(prov.weight().double() - W.double()) / torch.linalg.norm(W.double()))
                prov.A.data.copy_(A_keep)
                Kk, G = prov.K(), prov.G()
                orth = float(torch.linalg.norm(G.T @ G - torch.eye(k)))
                res["%s_%s" % ("x".join(map(str, shape)), str(dt).split(".")[-1])] = OrderedDict(
                    k=k, svd_recon_rel_fro_fp64=prov.svd_recon_rel_fro_fp64,
                    identity_rel_fro=ident, pre_weight_rel_fro=float(torch.linalg.norm(pre - W.double()) / torch.linalg.norm(W.double())),
                    skew_max_abs=float((Kk + Kk.T).abs().max()), orth_dev=orth, orth_bound=4 * float(torch.linalg.norm(Kk)) ** 2 + 1e-6,
                    params=sum(p.numel() for p in prov.parameters()), params_expected=k * (k - 1) // 2)
        good = all(v["svd_recon_rel_fro_fp64"] < C.TOL["svd_recon_rel_fro_fp64"] and v["identity_rel_fro"] < C.TOL["identity_rel_fro_fp32"]
                   and v["skew_max_abs"] == C.TOL["skew_abs"] and 0 < v["orth_dev"] <= v["orth_bound"] and v["params"] == v["params_expected"]
                   for v in res.values())
        res["status_override"] = ok(good)
        return res

    stage(rec, "1_synthetic_linear_math", synthetic_math)

    def real_linear():
        model = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
        res = OrderedDict()
        base = get_mod(model, REAL_LINEAR)
        W = base.weight.detach()
        for mode in ("tail_rot", "head_rot", "head_rot_rescale"):          # R4 variants
            prov = C.CSSVDWeight(W, 0.4, mode, init_std=1e-3, seed=5)
            r = real_module_test(model, REAL_LINEAR, lambda n, m, mode=mode: C.CSSVDWeight(m.weight, 0.4, mode, init_std=1e-3, seed=5), dev, True)
            r["svd_recon_rel_fro_fp64"] = prov.svd_recon_rel_fro_fp64
            r["k"] = prov.k
            res[mode] = r
        # factorised vs full (tail_rot, nn.Linear): forward + gradient equivalence on real weights, fp32
        x = torch.randn(2, 30, W.shape[1], device=dev)
        outs, grads = {}, {}
        for fm in ("full", "factorised"):
            b = get_mod(model, REAL_LINEAR)
            prov = C.CSSVDWeight(W, 0.4, "tail_rot", init_std=1e-2, seed=9, need_rest=(fm == "full"))
            wr = C.AdaptedLinear(b, prov, mode=fm)
            y = wr(x)
            y.pow(2).mean().backward()
            outs[fm], grads[fm] = y.detach(), prov.A.grad.clone()
        fe = float((outs["full"] - outs["factorised"]).abs().max() / outs["full"].abs().max())
        ge = float(torch.linalg.norm(grads["full"] - grads["factorised"]) / torch.linalg.norm(grads["full"]))
        res["factorised_vs_full"] = OrderedDict(forward_rel=fe, grad_rel=ge, status=ok(fe < C.TOL["forward_equiv_rel_fp32"] and ge < C.TOL["grad_equiv_rel_fp32"]))
        res["status_override"] = ok(all(v.get("status") == "PASS" for v in res.values()))
        return res

    stage(rec, "2_real_nn_Linear", real_linear)

    def real_actdrop():
        model = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
        r = real_module_test(model, REAL_ACTDROP, cssvd_builder("tail_rot", 0.4, 1e-3), dev, True)
        r["is_actdrop_class"] = r["cls"] == C.ACT_DROP_NAME
        r["status_override"] = ok(r["status"] == "PASS" and r["is_actdrop_class"])
        return r

    stage(rec, "3_real_ActivationDropoutAndLinear", real_actdrop)
    gate = rec["1_synthetic_linear_math"]["status"] == "PASS" and rec["2_real_nn_Linear"]["status"] == "PASS" \
        and rec["3_real_ActivationDropoutAndLinear"]["status"] == "PASS"
    if not gate:
        rec["4_small_group_stack3_ff"] = OrderedDict(status="BLOCKED", reason="module-level tests did not PASS")
        rec["5_full_target_set"] = OrderedDict(status="BLOCKED", reason="module-level tests did not PASS")
        rec["status"] = "FAIL" if any(rec[k]["status"] == "FAIL" for k in ("1_synthetic_linear_math", "2_real_nn_Linear", "3_real_ActivationDropoutAndLinear")) else "BLOCKED"
        rec["module_level"] = "FAIL"
        rec["full_model"] = "NOT_EXECUTED"
        return rec

    def group():
        o, _ = model_level_test(a, cssvd_builder("tail_rot", 0.4, 1e-3), "T-s3", "cssvd_p0.4_stack3", set_A_zero=True)
        o["status"] = judge_model_level(o)
        return o

    stage(rec, "4_small_group_stack3_ff", group)

    def full():
        o, shapes = model_level_test(a, cssvd_builder("tail_rot", 0.4, 1e-4), "T-all", "cssvd_p0.4_all", set_A_zero=True)
        o["expected_budget"] = EXPECT_BUDGET["cssvd_p0.4_all"]
        o["status"] = judge_model_level(o, EXPECT_BUDGET["cssvd_p0.4_all"])
        return o

    if rec["4_small_group_stack3_ff"]["status"] == "PASS":
        stage(rec, "5_full_target_set", full)
    else:
        rec["5_full_target_set"] = OrderedDict(status="BLOCKED", reason="small-group test did not PASS")
    rec["module_level"] = ok(all(rec[k]["status"] == "PASS" for k in ("1_synthetic_linear_math", "2_real_nn_Linear", "3_real_ActivationDropoutAndLinear")))
    rec["full_model"] = rec["5_full_target_set"]["status"]

    def efficiency():
        # A: full reconstruction vs B: cached pretrained weight + factorised update (nn.Linear only; ActDrop stays
        # full because the fused function needs the post-activation input => semantics would change).
        res = OrderedDict(note="mixed = factorised for the 208 nn.Linear targets, full reconstruction for the 80 "
                               "ActivationDropoutAndLinear targets (fused autograd Function needs W'). Dropout/activation "
                               "semantics are unchanged in both modes.")
        outs = OrderedDict()
        for label, fact in (("A_full_reconstruction", False), ("B_mixed_factorised", True)):
            model = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
            tg = C.select_targets(model, "T-s3")
            C.inject(model, tg, cssvd_builder("tail_rot", 0.4, 1e-2, factorised=fact), mode="full")
            # factorised mode only for plain nn.Linear wrappers
            if fact:
                for n_, m_ in list(model.named_modules()):
                    if isinstance(m_, C.AdaptedLinear) and not m_.is_act:
                        m_.mode = "factorised"
            C.freeze_all_but_adapters(model)
            model.train()            # train mode (k2 Swoosh kernels); identical RNG seed before every pass => stochastic skips/dropout/derivative-quantisation are identical in A and B
            I.set_bc(model, I.BC_LATE)
            x, xl, y, _ = I.synth(dev, 4, 800, 30, seed=5)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
            buf = sum(b.numel() * b.element_size() for n, b in model.named_buffers() if ".provider." in n)
            times = []
            for it in range(4):
                I.seed_all(11)
                t0 = time.perf_counter()
                loss, _, _ = I.stock_loss(model, x, xl, y)
                loss.backward()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
                if it < 3:
                    model.zero_grad(set_to_none=True)
            g = torch.cat([p.grad.flatten().float().cpu() for n, p in model.named_parameters() if p.requires_grad])
            outs[label] = (float(loss), g)
            res[label] = OrderedDict(provider_buffer_MiB=round(buf / 2 ** 20, 1), peak_allocated_MiB=round(torch.cuda.max_memory_allocated(dev) / 2 ** 20, 1),
                                     peak_reserved_MiB=round(torch.cuda.max_memory_reserved(dev) / 2 ** 20, 1),
                                     step_seconds_median_fwd_bwd=round(sorted(times[1:])[1], 4), loss=float(loss))
            del model
            torch.cuda.empty_cache()
        la, ga = outs["A_full_reconstruction"]
        lb, gb = outs["B_mixed_factorised"]
        res["forward_loss_rel_diff"] = abs(la - lb) / abs(la)
        res["gradient_rel_diff"] = I.relerr(gb, ga)
        res["gradient_finite"] = all(bool(torch.isfinite(g).all()) for g in (ga, gb))
        res["status_override"] = ok(res["gradient_finite"] and res["forward_loss_rel_diff"] < C.TOL["forward_equiv_rel_fp32"] and res["gradient_rel_diff"] < C.TOL["grad_equiv_rel_fp32"])
        return res

    if rec["4_small_group_stack3_ff"]["status"] == "PASS":
        stage(rec, "6_efficiency_full_vs_factorised_stack3", efficiency)
    sts = [v["status"] for v in rec.values() if isinstance(v, dict) and "status" in v]
    rec["status"] = "PASS" if rec["module_level"] == "PASS" and rec["full_model"] == "PASS" else (
        "PARTIAL" if rec["module_level"] == "PASS" else "FAIL")
    return rec
