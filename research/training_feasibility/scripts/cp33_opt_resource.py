"""CP3.3 stages G (optimizer compatibility) and I (resource profiling). Venv-only; synthetic data only.
Nothing here selects a real fine-tuning learning rate: all LR values are fixed constants chosen BEFORE the run."""
import os
import sys
import threading
import time
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cp33_core as C  # noqa: E402
import cp33_icefall as I  # noqa: E402
import cp33_peft_stages as P  # noqa: E402
from cp33_icefall import ok, stage  # noqa: E402

ADAMW_LR = 1e-3            # fixed constants (not tuned)
SCALEDADAM_ADAPTER_LR_MULT = 10.0
N_STEPS = 4
EPS_ABS_RMS = 1e-8         # relative update size is reported only if param RMS >= this; otherwise absolute only


def rms(ts):
    import torch
    n = sum(t.numel() for t in ts)
    return float((sum(float((t.double() ** 2).sum()) for t in ts) / max(n, 1)) ** 0.5)


def opt_state_bytes(opts):
    import torch
    tot = 0
    for o in opts:
        for st in o.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    tot += v.numel() * v.element_size()
    return tot


def build_peft_model(a, kind, target_set="T-ff"):
    import torch
    dev = torch.device(a.device)
    model = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
    tg = C.select_targets(model, target_set)
    if kind == "lora_zeroB":
        C.inject(model, tg, P.lora_builder("zeroB", 8))
    elif kind == "lora_nonzero_identity":
        C.inject(model, tg, P.lora_builder("nonzero_identity", 8))
    elif kind == "cssvd":
        C.inject(model, tg, P.cssvd_builder("tail_rot", 0.4, 1e-4))
    else:
        raise ValueError(kind)
    C.freeze_all_but_adapters(model)
    return model


def make_adapter_optimizer(model, which):
    import torch
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if which == "adamw":
        return torch.optim.AdamW([p for _, p in named], lr=ADAMW_LR, weight_decay=0.0), None
    from optim import Eden, ScaledAdam
    from icefall.utils import get_parameter_groups_with_lrs
    scale = 1.0 if which == "scaledadam_default" else SCALEDADAM_ADAPTER_LR_MULT
    # adapter-specific LR scale through the module attribute `lr_scale` honoured by get_parameter_groups_with_lrs
    for n, m in model.named_modules():
        if n.endswith(".provider"):
            m.lr_scale = scale
    groups = get_parameter_groups_with_lrs(model, lr=I.BASE_LR, include_names=True)
    out = []
    for g in groups:
        g["named_params"] = [(n, p) for n, p in g["named_params"] if p.requires_grad]
        if g["named_params"]:
            out.append(g)
    opt = ScaledAdam(out, lr=I.BASE_LR, clipping_scale=2.0)
    return opt, Eden(opt, 7500, 3.5, warmup_start=0.1)


def combo_run(a, kind, which):
    import torch
    dev = torch.device(a.device)
    model = build_peft_model(a, kind)
    opt, sch = make_adapter_optimizer(model, which)
    ad = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    x, xl, y, _ = I.synth(dev, 3, 500, 20, seed=11)
    model.eval()
    with torch.no_grad():
        l_before, _, _ = I.stock_loss(model, x, xl, y)
    lrs = sorted({float(g["lr"]) for g in opt.param_groups})
    steps = []
    for step in range(1, N_STEPS + 1):
        model.train()
        I.set_bc(model, step)
        torch.manual_seed(step)
        loss, _, _ = I.stock_loss(model, x, xl, y)
        loss.backward()
        grms = rms([p.grad for _, p in ad if p.grad is not None])
        prms0 = rms([p.detach() for _, p in ad])
        before = [p.detach().clone() for _, p in ad]
        if sch is not None:
            sch.step_batch(step)
        opt.step()
        opt.zero_grad(set_to_none=True)
        upd = rms([p.detach() - b for (_, p), b in zip(ad, before)])
        steps.append(OrderedDict(step=step, loss=float(loss), grad_rms=grms, param_rms_before=prms0, update_rms=upd,
                                 relative_update=(upd / prms0) if prms0 >= EPS_ABS_RMS else None,
                                 relative_update_note=None if prms0 >= EPS_ABS_RMS else "param RMS < %.0e: absolute update only" % EPS_ABS_RMS,
                                 finite=all(bool(torch.isfinite(p).all()) for _, p in ad)))
    model.eval()
    with torch.no_grad():
        l_after, _, _ = I.stock_loss(model, x, xl, y)
    out = OrderedDict(adapter_kind=kind, optimizer=which, group_lrs=lrs, adapter_params=sum(p.numel() for _, p in ad),
                      eval_loss_before=float(l_before), eval_loss_after=float(l_after),
                      eval_loss_decreased=float(l_after) < float(l_before),
                      optimizer_state_bytes=opt_state_bytes([opt]), steps=steps,
                      effective=steps[0]["update_rms"] > 0 and all(s["finite"] for s in steps),
                      note="loss decrease on a fixed synthetic batch is NOT evidence of ASR improvement; LR not selected from it")
    del model, opt
    torch.cuda.empty_cache()
    return out


def mixed_run(a):
    import torch
    dev = torch.device(a.device)
    model = build_peft_model(a, "lora_nonzero_identity")
    for n, p in model.named_parameters():       # heads trainable too (A3a-like) => two optimizer groups
        if n.split(".")[0] in ("decoder", "joiner", "simple_am_proj", "simple_lm_proj"):
            p.requires_grad_(True)
    ad = [(n, p) for n, p in model.named_parameters() if p.requires_grad and ".provider." in n]
    hd = [(n, p) for n, p in model.named_parameters() if p.requires_grad and ".provider." not in n]
    from optim import Eden, ScaledAdam
    o_ad = torch.optim.AdamW([p for _, p in ad], lr=ADAMW_LR, weight_decay=0.0)
    o_hd = ScaledAdam([{"named_params": hd, "lr": I.BASE_LR}], lr=I.BASE_LR, clipping_scale=2.0)
    sch = Eden(o_hd, 7500, 3.5, warmup_start=0.1)
    ids_a, ids_h = {id(p) for _, p in ad}, {id(p) for _, p in hd}
    out = OrderedDict(ownership_disjoint=not (ids_a & ids_h), adapter_params=sum(p.numel() for _, p in ad),
                      head_params=sum(p.numel() for _, p in hd),
                      all_trainable_owned=len(ids_a | ids_h) == sum(1 for p in model.parameters() if p.requires_grad))
    scaler = torch.amp.GradScaler("cuda", init_scale=1.0)
    x, xl, y, _ = I.synth(dev, 3, 500, 20, seed=11)
    rec_steps = []
    snap_a = [p.detach().clone() for _, p in ad]
    snap_h = [p.detach().clone() for _, p in hd]
    for step in (1, 2):
        model.train()
        I.set_bc(model, step)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _, _ = I.stock_loss(model, x, xl, y)
        scaler.scale(loss).backward()
        g_ad_before = [p.grad.detach().clone() for _, p in ad if p.grad is not None]
        scaler.unscale_(o_ad)
        scaler.unscale_(o_hd)
        sch.step_batch(step)
        lr_before = float(o_hd.param_groups[0]["lr"])
        scaler.step(o_ad)
        scaler.step(o_hd)
        scaler.update()
        o_ad.zero_grad(set_to_none=True)
        o_hd.zero_grad(set_to_none=True)
        rec_steps.append(OrderedDict(step=step, loss=float(loss), scaler_scale=scaler.get_scale(),
                                     scaledadam_lr=lr_before, adamw_lr=float(o_ad.param_groups[0]["lr"])))
    out["adapter_params_changed"] = any(not torch.equal(p.detach(), s) for (_, p), s in zip(ad, snap_a))
    out["head_params_changed"] = any(not torch.equal(p.detach(), s) for (_, p), s in zip(hd, snap_h))
    out["steps"] = rec_steps
    out["scheduler_behaviour"] = "Eden drives ScaledAdam lr only; AdamW lr stays %.1e (no scheduler attached)" % ADAMW_LR
    out["clipping_semantics"] = ("ScaledAdam clipping_scale=2.0 applies only to ScaledAdam-owned parameters; AdamW-owned "
                                 "adapter gradients are NOT clipped unless clip_grad_norm_ is added explicitly")
    out["gradscaler_semantics"] = "scaler.unscale_/step called once per optimizer, scaler.update once per iteration"
    import tempfile
    with tempfile.TemporaryDirectory(dir=os.path.dirname(a.out) or None) as td:
        pth = os.path.join(td, "mixed_opt.pt")
        torch.save({"a": o_ad.state_dict(), "h": o_hd.state_dict(), "sch": sch.state_dict(), "scaler": scaler.state_dict()}, pth)
        ck = torch.load(pth, map_location="cpu", weights_only=False)
    o_ad2 = torch.optim.AdamW([p for _, p in ad], lr=ADAMW_LR, weight_decay=0.0)
    o_hd2 = ScaledAdam([{"named_params": hd, "lr": I.BASE_LR}], lr=I.BASE_LR, clipping_scale=2.0)
    o_ad2.load_state_dict(ck["a"])
    o_hd2.load_state_dict(ck["h"])

    def same(o1, o2):
        t1 = [v for st in o1.state_dict()["state"].values() for v in st.values() if torch.is_tensor(v)]
        t2 = [v for st in o2.state_dict()["state"].values() for v in st.values() if torch.is_tensor(v)]
        return len(t1) == len(t2) and all(torch.equal(u.cpu(), v.cpu()) for u, v in zip(t1, t2))
    out["resume_state_bit_identical"] = same(o_ad, o_ad2) and same(o_hd, o_hd2)
    out["status"] = ok(out["ownership_disjoint"] and out["all_trainable_owned"] and out["adapter_params_changed"]
                       and out["head_params_changed"] and out["resume_state_bit_identical"]
                       and all(map(lambda s: s["loss"] == s["loss"], rec_steps)))
    del model
    torch.cuda.empty_cache()
    return out


def run_optimizer(a, cfg):
    import torch
    rec = OrderedDict(label="Optimizer compatibility with near-zero-initialised adapters (SYNTHETIC batch, real weights)",
                      device=a.device, fixed_constants=OrderedDict(base_lr_scaledadam=I.BASE_LR, adamw_lr=ADAMW_LR,
                                                                   scaledadam_adapter_lr_mult=SCALEDADAM_ADAPTER_LR_MULT,
                                                                   steps=N_STEPS, eps_abs_param_rms=EPS_ABS_RMS),
                      target_set="T-ff (same set for LoRA and CSSVD; budgets within ~1%)")
    if not torch.cuda.is_available():
        rec["status"] = "BLOCKED"
        rec["reason"] = "CUDA unavailable"
        return rec
    I.setup_paths(a.icefall)
    for kind in ("lora_zeroB", "lora_nonzero_identity", "cssvd"):
        for which in ("scaledadam_default", "scaledadam_adapter_lr_x10", "adamw"):
            def f(kind=kind, which=which):
                o = combo_run(a, kind, which)
                o["status_override"] = ok(o["effective"])
                return o
            stage(rec, "%s__%s" % (kind, which), f)
    stage(rec, "mixed_two_optimizers_fp16_gradscaler", lambda: mixed_run(a))
    # honest summary: 'effective' = parameters moved and stayed finite (NOT a quality claim)
    rec["summary_effective_update_by_combo"] = {k: v.get("effective") for k, v in rec.items() if isinstance(v, dict) and "effective" in v}
    sts = [v["status"] for v in rec.values() if isinstance(v, dict) and "status" in v]
    rec["status"] = "PASS" if sts and all(s == "PASS" for s in sts) else ("PARTIAL" if "PASS" in sts else "FAIL")
    rec["interpretation"] = ("A combo with status FAIL means 'no parameter movement or non-finite values in %d steps' - "
                             "that is itself the finding (e.g. ScaledAdam with ~0-RMS parameters); it is not a defect of "
                             "the verification." % N_STEPS)
    return rec


# ------------------------------------------------------------------ STAGE I: resource profiling
class GpuSampler(threading.Thread):
    def __init__(self, period=0.5, cap=2400):
        super().__init__(daemon=True)
        self.p, self.cap, self.samples, self._halt = period, cap, [], threading.Event()

    def run(self):
        import subprocess
        while not self._halt.is_set() and len(self.samples) < self.cap:
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5)
                self.samples.append([[int(v) for v in ln.split(",")] for ln in r.stdout.strip().splitlines()])
            except Exception:
                pass
            self._halt.wait(self.p)

    def stop(self):
        self._halt.set()
        self.join(timeout=3)


def profile_arm(a, arm, ladder_s, cap_s):
    import gc
    import torch
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    torch.zeros(1, device=dev)             # initialise the CUDA context BEFORE touching memory statistics (run_1: "Invalid device argument")
    out = OrderedDict(arm=arm, workloads=[])
    try:
        model = build_arm(a, arm)
        opt, sch = (I.make_opt(model) if arm in ("A1", "A3a") else make_adapter_optimizer(model, "scaledadam_default"))
        scaler = torch.amp.GradScaler("cuda", init_scale=1.0)
        out["trainable_params"] = C.count_trainable(model)
        out["static_allocated_MiB_after_build"] = round(torch.cuda.memory_allocated(dev) / 2 ** 20, 1)
    except Exception as e:  # noqa
        out["build_error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
        return out
    for sec in ladder_s:
        if sec > cap_s:
            break
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        w = OrderedDict(batch_audio_seconds=sec)
        try:
            B = max(1, int(sec // 10))
            x, xl, y, _ = I.synth(dev, B, 1000, 40, seed=3, lens=[1000] * B)
            samp = GpuSampler()
            samp.start()
            t_f, t_b, t_o, t_e = [], [], [], []
            torch.cuda.synchronize()
            rss0 = I.host_rss_mb()
            for it in range(6):
                model.train()
                I.set_bc(model, it + 1)
                e0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16):
                    loss, _, _ = I.stock_loss(model, x, xl, y)
                torch.cuda.synchronize()
                f1 = time.perf_counter()
                scaler.scale(loss).backward()
                torch.cuda.synchronize()
                b1 = time.perf_counter()
                if sch is not None:
                    sch.step_batch(it + 1)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                o1 = time.perf_counter()
                if it >= 2:   # 2 warm-up steps excluded
                    t_f.append(f1 - e0)
                    t_b.append(b1 - f1)
                    t_o.append(o1 - b1)
                    t_e.append(o1 - e0)
            samp.stop()
            med = lambda v: sorted(v)[len(v) // 2]
            util = [s[0][1] for s in samp.samples if s]
            w.update(status="PASS", batch_utterances=B, peak_allocated_MiB=round(torch.cuda.max_memory_allocated(dev) / 2 ** 20, 1),
                     peak_reserved_MiB=round(torch.cuda.max_memory_reserved(dev) / 2 ** 20, 1),
                     forward_s=round(med(t_f), 4), backward_s=round(med(t_b), 4), optimizer_s=round(med(t_o), 4),
                     step_s=round(med(t_e), 4), timed_active_seconds=round(sum(t_e), 3),
                     gpu0_util_pct_mean=round(sum(util) / len(util), 1) if util else None,
                     host_rss_MiB=I.host_rss_mb(), host_rss_delta_MiB=None if rss0 is None else round(I.host_rss_mb() - rss0, 1),
                     step_s_per_audio_s=round(med(t_e) / sec, 5), final_loss_finite=bool(torch.isfinite(loss).item()),
                     note="synthetic fp16-autocast steps (6 iters, 2 warm-up); NOT a dataset-training throughput")
            del x, xl, y, loss
        except torch.cuda.OutOfMemoryError as e:  # noqa
            w.update(status="OOM", error=str(e)[:300])
            out["workloads"].append(w)
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            break
        except Exception as e:  # noqa
            w.update(status="FAIL", error="%s: %s" % (type(e).__name__, str(e)[:300]))
        out["workloads"].append(w)
        gc.collect()
        torch.cuda.empty_cache()
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return out


def build_arm(a, arm):
    import torch
    dev = torch.device(a.device)
    if arm in ("A1", "A3a"):
        m = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
        I.apply_scope(m, arm)
        return m
    model = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
    tg = C.select_targets(model, "T-all")
    if arm == "lora_r8":
        C.inject(model, tg, P.lora_builder("nonzero_identity", 8))
    elif arm == "cssvd_p0.4_full":
        C.inject(model, tg, P.cssvd_builder("tail_rot", 0.4, 1e-4))
    elif arm == "cssvd_p0.4_mixed":
        C.inject(model, tg, P.cssvd_builder("tail_rot", 0.4, 1e-4, factorised=True))
        for _, m_ in model.named_modules():
            if isinstance(m_, C.AdaptedLinear) and not m_.is_act:
                m_.mode = "factorised"
    else:
        raise ValueError(arm)
    C.freeze_all_but_adapters(model)
    return model


def run_resource(a, cfg):
    import torch
    ladder = cfg.get("resource_ladder_seconds", [50, 100, 200, 300])
    cap = cfg.get("resource_cap_seconds", 300)
    rec = OrderedDict(label="Resource profiling on SYNTHETIC tensors (fp16 autocast + GradScaler + ScaledAdam), bounded",
                      device=a.device, workload_cap_seconds_of_audio_per_step=cap, ladder_seconds=ladder,
                      free_gb_before=I.free_gb(), policy="stop an arm's ladder at the first OOM; cleanup; continue next arm")
    if not torch.cuda.is_available():
        rec["status"] = "BLOCKED"
        rec["reason"] = "CUDA unavailable"
        return rec
    I.setup_paths(a.icefall)
    t0 = time.perf_counter()
    rec["arms"] = OrderedDict()
    for arm in ("A1", "A3a", "lora_r8", "cssvd_p0.4_full", "cssvd_p0.4_mixed"):
        rec["arms"][arm] = profile_arm(a, arm, ladder, cap)
    rec["wall_seconds_total"] = round(time.perf_counter() - t0, 1)
    rec["estimated_gpu_active_seconds"] = round(sum(w.get("timed_active_seconds", 0) for v in rec["arms"].values() for w in v["workloads"]), 1)
    rec["estimated_gpu_hours_note"] = ("ESTIMATE from timed active steps only (model load/optimizer build excluded); not the "
                                       "Kaggle account quota consumption")
    # checkpoint disk usage (synthetic, deleted)
    try:
        import tempfile
        m = I.load_model(a.icefall, a.ckpt, torch.device("cpu"), use_ctc=False)
        I.apply_scope(m, "A1")
        sizes = OrderedDict()
        with tempfile.TemporaryDirectory(dir=os.path.dirname(a.out) or None) as td:
            torch.save(m.state_dict(), os.path.join(td, "model.pt"))
            sizes["model_state_only_bytes"] = os.path.getsize(os.path.join(td, "model.pt"))
        rec["checkpoint_disk_usage"] = sizes
    except Exception as e:  # noqa
        rec["checkpoint_disk_usage"] = {"error": repr(e)}
    rec["free_gb_after"] = I.free_gb()
    ok_cnt = sum(1 for v in rec["arms"].values() for w in v["workloads"] if w.get("status") == "PASS")
    rec["status"] = "PASS" if ok_cnt >= len(rec["arms"]) else ("PARTIAL" if ok_cnt else "FAIL")
    return rec
