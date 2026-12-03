"""G4-E2 stage: layer-wise learning rates + per-epoch checkpoint retention. Reuses the unchanged G3 stage module (data, features, loss, precision, augmentation, decoding, smoke gate, orchestrator) and replaces ONLY:
(1) make_optimizer (two LR groups via the pinned icefall lr_scale mechanism), (2) the per-step log (both group LRs), (3) run_job (per-epoch model + train-state files, per-epoch FLEURS, reload check of every epoch).
usage: identical to g3_stage_train.py"""
import hashlib, json, os, shutil, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(os.path.dirname(HERE), "g3")):
    if os.path.isfile(os.path.join(p, "g3_stage_train.py")) and p not in sys.path: sys.path.insert(0, p)
import g3_stage_train as G

OUTPUT_MODULES = ("decoder", "joiner", "simple_am_proj", "simple_lm_proj")
EXPECTED = {"total": 68625511, "output_side": 4631408, "encoder_side": 63994103}
CUR = {"output_lr": None}                      # set per job / smoke before the optimizer is built
MIN_FREE_GIB = 9.0

def is_output(name): return name.split(".")[0] in OUTPUT_MODULES

def make_optimizer(model, lr):
    """base lr = encoder lr; the four output-side top-level modules carry lr_scale = output_lr / encoder_lr. -> (ScaledAdam, Eden), with the grouping asserted."""
    from icefall.utils import get_parameter_groups_with_lrs
    from optim import Eden, ScaledAdam
    out_lr = CUR["output_lr"]; assert out_lr is not None and out_lr > 0 and lr > 0
    pre = [n for n, m in model.named_modules() if hasattr(m, "lr_scale") and n not in OUTPUT_MODULES]
    assert not pre, "unexpected lr_scale on %s" % pre[:5]
    for n in OUTPUT_MODULES: getattr(model, n).lr_scale = out_lr / lr
    groups = []
    for g in get_parameter_groups_with_lrs(model, lr=lr, include_names=True):
        g["named_params"] = [(n, p) for n, p in g["named_params"] if p.requires_grad]
        if g["named_params"]: groups.append(g)
    report = check_groups(model, groups, lr, out_lr)
    opt = G_ScaledAdam(groups, lr, ScaledAdam); opt.g4_report = report
    return opt, Eden(opt, 100000.0, 100.0)

def G_ScaledAdam(groups, lr, cls): return cls(groups, lr=lr, clipping_scale=2.0)

def check_groups(model, groups, enc_lr, out_lr):
    names = [n for g in groups for n, _ in g["named_params"]]; ids = [id(p) for g in groups for _, p in g["named_params"]]
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert len(names) == len(set(names)) and len(ids) == len(set(ids)), "a parameter appears in more than one optimizer group"
    assert set(names) == trainable, ("parameters missing from or extra in the optimizer", sorted(trainable ^ set(names))[:5])
    assert len(groups) == (1 if enc_lr == out_lr else 2), len(groups)
    rep = {"groups": [], "total": 0, "output_side": 0, "encoder_side": 0}
    for g in groups:
        sides = {is_output(n) for n, _ in g["named_params"]}
        if enc_lr != out_lr:
            assert len(sides) == 1, "a group mixes output-side and encoder-side parameters"
            want = out_lr if sides == {True} else enc_lr
            assert abs(g["lr"] - want) <= 1e-12 * want, ("group lr", g["lr"], want)
        rep["groups"].append({"lr": g["lr"], "side": "output" if sides == {True} else "encoder" if sides == {False} else "both", "tensors": len(g["named_params"]), "parameters": sum(p.numel() for _, p in g["named_params"]),
                              "top_level_modules": sorted({n.split(".")[0] for n, _ in g["named_params"]})})
    for g in groups:
        for n, p in g["named_params"]: rep["total"] += p.numel(); rep["output_side" if is_output(n) else "encoder_side"] += p.numel()
    for k, v in EXPECTED.items(): assert rep[k] == v, (k, rep[k], v)
    return rep

class Trainer(G.Trainer):
    def step(self, ids, seed):
        row = super().step(ids, seed)
        by = {}
        for g, info in zip(self.opt.param_groups, self.opt.g4_report["groups"]): by[info["side"]] = g["lr"]
        row["lr_encoder"] = by.get("encoder", by.get("both")); row["lr_output"] = by.get("output", by.get("both"))
        return row

def hidden_state(model):
    """state the recipe mutates during training but that is NOT in state_dict: CutoffEstimator counters (Balancer) and runtime gradient-modification probabilities (Whiten/Balancer)."""
    out = {}
    for n, m in model.named_modules():
        e = {}
        for a, v in vars(m).items():
            if type(v).__name__ == "CutoffEstimator": e[a] = {k: (float(x) if isinstance(x, float) else int(x)) for k, x in vars(v).items()}
            elif a == "prob" and isinstance(v, (int, float)): e[a] = float(v)
        if e: out[n] = e
    return out

def load_hidden_state(model, saved):
    mods = dict(model.named_modules()); assert set(saved) == set(hidden_state(model)), "hidden-state module set differs"
    for n, e in saved.items():
        for a, v in e.items():
            if isinstance(v, dict):
                for k, x in v.items(): setattr(getattr(mods[n], a), k, x)
            else: setattr(mods[n], a, v)

def train_state(tr, next_epoch, plan_sha, model_sha):
    return {"format": "g4.trainstate/1", "optimizer": tr.opt.state_dict(), "scheduler": tr.sched.state_dict(), "scaler": tr.scaler.state_dict(), "step_no": tr.step_no, "bad": tr.bad, "skipped": tr.skipped,
            "next_epoch": next_epoch, "hidden_module_state": hidden_state(tr.model), "plan_sha256": plan_sha, "model_file_sha256": model_sha,
            "resume_note": "load model state, build Trainer, load optimizer/scheduler/scaler, restore step_no, then call set_batch_count with the last multiple of 10 (restore() does this); the training RNG is re-seeded from step_no at every step"}

def restore(tr, state):
    from train import set_batch_count
    tr.opt.load_state_dict(state["optimizer"]); tr.sched.load_state_dict(state["scheduler"]); tr.scaler.load_state_dict(state["scaler"]) if state["scaler"] else None
    tr.step_no, tr.bad, tr.skipped = state["step_no"], state["bad"], state["skipped"]; load_hidden_state(tr.model, state["hidden_module_state"])
    if tr.step_no > 0: set_batch_count(tr.model, ((tr.step_no - 1) // 10) * 10 * 300 / 600 + 100000)

def save_new(torch, obj, path):
    if os.path.exists(path): raise FileExistsError("refusing to overwrite a checkpoint: " + path)
    torch.save(obj, path + ".part"); os.replace(path + ".part", path); return {"file": os.path.relpath(path, os.path.dirname(os.path.dirname(path))), "bytes": os.path.getsize(path), "sha256": G.sha_file(path)}

def free_gib(path):
    p = path
    while not os.path.isdir(p): p = os.path.dirname(p)
    return shutil.disk_usage(p).free / 2 ** 30

def run_job(J):
    X = G.Ctx(J); torch, np = X.torch, X.np; out = J["out_dir"]; os.makedirs(out, exist_ok=True)
    job = J["job"]; job["pins"] = J["pins"]; method = job["method"]; assert method == "A1" and job["lr"] == job["encoder_lr"]; CUR["output_lr"] = job["output_lr"]
    ckd = os.path.join(J["ckpt_dir"], job["run_id"]); os.makedirs(ckd, exist_ok=True); T0 = time.time()
    S = {"run_id": job["run_id"], "method": method, "lr": job["lr"], "encoder_lr": job["encoder_lr"], "output_lr": job["output_lr"], "sampler": job["sampler"], "epochs_planned": job["epochs"], "seed_index": job["seed_index"], "seed": job["seed"], "status": "RUNNING", "epochs": [], "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
         "device_name": torch.cuda.get_device_name(0) if X.dev.type == "cuda" else "cpu"}
    save = lambda: G.jdump(os.path.join(out, "run.json"), S)
    evl = lambda split: X.eval_batches(split)
    try:
        plans = json.load(open(J["plan_file"]))[: job["epochs"]]
        S["plan_sha256"] = hashlib.sha256(json.dumps(plans).encode()).hexdigest(); S["steps_planned"] = sum(len(p) for p in plans)
        full_sha = hashlib.sha256(json.dumps(json.load(open(J["plan_file"]))).encode()).hexdigest()
        if job.get("expected_plan_sha256"): assert full_sha == job["expected_plan_sha256"], ("batch plan differs from the G3 plan", full_sha)
        S["plan_file_sha256"] = full_sha
        G.seed_all(torch, np, job["seed"])
        model = X.stock_model(); S["trainable_params"] = X.apply_method(model, method); S["total_params_in_memory"] = sum(p.numel() for p in model.parameters())
        fd0, S["frozen_tensors"] = X.frozen_digest(model)
        tr = Trainer(X, model, method, job["lr"]); S["optimizer"] = {"class": "ScaledAdam", "clipping_scale": 2.0, "scheduler": "Eden(100000, 100)", "grouping": tr.opt.g4_report}
        lossf = open(os.path.join(out, "train_log.jsonl"), "w"); evb = evl("validation")
        S["val_loss_per_frame_step0"] = X.eval_loss(model, evb)
        S["epoch0_reference"] = {"checkpoint": "pinned pretrained", "sha256": J["pins"]["MODEL_SHA256"]}
        train_seconds = 0.0; audio = 0.0; peak = 0.0; hist = []; memhyp = {}; ratio_dev = 0.0; want_ratio = job["output_lr"] / job["encoder_lr"]
        dur = {r["sample_id"]: r["num_samples"] / 16000 for r in X.sets["train"]}
        for ep, batches in enumerate(plans, 1):
            if ep > 1:
                per = train_seconds / (ep - 1) + 120
                if time.time() + per * 1.15 > J["deadline"]: S["status_reason"] = "deadline: epoch %d not started" % ep; break
            tr.sched.step_epoch(ep - 1)
            if X.dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
            t = time.time(); acc = []; ep_audio = 0.0
            for bi, b in enumerate(batches):
                row = tr.step(b, job["seed"]); row.update(epoch=ep, utterances=len(b)); ep_audio += sum(dur[i] for i in b); row["audio_seconds_cum"] = round(audio + ep_audio, 1)
                lr_e = tr.opt.param_groups[0]["lr"]  # always present
                by = {i["side"]: g["lr"] for g, i in zip(tr.opt.param_groups, tr.opt.g4_report["groups"])}
                re_, ro_ = by.get("encoder", by.get("both", lr_e)), by.get("output", by.get("both", lr_e))
                ratio_dev = max(ratio_dev, abs(ro_ / re_ / want_ratio - 1.0)); assert ratio_dev <= 1e-9, ("learning-rate ratio drifted", ro_ / re_, want_ratio)
                hist.append([tr.step_no, re_, ro_])
                lossf.write(json.dumps(row) + "\n"); acc.append(row)
                if bi % 25 == 0:
                    lossf.flush(); print("[%s] ep %d step %d/%d loss/frame %s %.0fs" % (job["run_id"], ep, bi + 1, len(batches), row.get("loss_per_frame"), time.time() - t), flush=True)
                if time.time() > J["deadline"]: raise TimeoutError("hard deadline inside epoch %d" % ep)
            if X.dev.type == "cuda": torch.cuda.synchronize(); peak = max(peak, torch.cuda.max_memory_allocated() / 2 ** 20)
            wall = time.time() - t; train_seconds += wall; audio += ep_audio; lossf.flush()
            fin = [r for r in acc if r["finite"]]
            E = {"epoch": ep, "global_step": tr.step_no, "steps": len(batches), "audio_seconds": round(ep_audio, 1), "train_wall_seconds": round(wall, 1), "train_loss_per_frame": sum(r["loss_per_frame"] * r["frames"] for r in fin) / sum(r["frames"] for r in fin), "nonfinite_steps": len(acc) - len(fin),
                 "lr_first": hist[-len(batches)][1:], "lr_last": hist[-1][1:], "lr_ratio_max_relative_deviation": ratio_dev}
            # ---- persistence first (one new file per epoch, never overwritten)
            payload = G.checkpoint_payload(X, model, method, job)
            payload.update(epoch=ep, global_step=tr.step_no, plan_sha256=S["plan_sha256"], optimizer_config=S["optimizer"], lr_history=hist, run_config={k: job[k] for k in ("run_id", "encoder_lr", "output_lr", "sampler", "epochs", "seed_index", "seed")})
            E["model_checkpoint"] = save_new(torch, payload, os.path.join(ckd, "epoch%d.pt" % ep))
            E["train_state"] = save_new(torch, train_state(tr, ep + 1, S["plan_sha256"], E["model_checkpoint"]["sha256"]), os.path.join(ckd, "trainstate_epoch%d.pt" % ep))
            S["epochs"].append(E); S["epochs_completed"] = ep; S["steps_completed"] = tr.step_no; save()
            E["val_loss_per_frame"] = X.eval_loss(model, evb)
            hv = X.decode(model, "validation", evb); X.dump_hyps(os.path.join(out, "hyps_val_epoch%d.jsonl" % ep), hv); E["validation"] = X.score("validation", hv)
            memhyp[ep] = {"validation": hv}
            if "fleurs" in X.sets:
                hf = X.decode(model, "fleurs", evl("fleurs")); X.dump_hyps(os.path.join(out, "hyps_fleurs_epoch%d.jsonl" % ep), hf); E["fleurs"] = X.score("fleurs", hf); memhyp[ep]["fleurs"] = hf
            save(); print("[%s] epoch %d done: WER %.2f KW %s VI %s train %.0fs" % (job["run_id"], ep, E["validation"]["wer"], E["validation"]["kw_strict_recall"], (E.get("fleurs") or {}).get("wer"), wall), flush=True)
        lossf.close()
        S.update(train_wall_seconds=round(train_seconds, 1), audio_exposure_seconds=round(audio, 1), peak_train_vram_mib=peak, amp_skipped_steps=tr.skipped, frozen_unchanged=X.frozen_digest(model)[0] == fd0, lr_ratio_max_relative_deviation=ratio_dev)
        last = S.get("epochs_completed", 0); assert last >= 1, "no epoch completed"
        S["checkpoint"] = S["epochs"][-1]["model_checkpoint"]
        del model, tr
        if X.dev.type == "cuda": torch.cuda.empty_cache()
        # ---- every epoch checkpoint is reloaded from disk and decoded; final numbers = the last reloaded checkpoint
        for ep in sorted(range(1, last + 1), reverse=True):
            E = S["epochs"][ep - 1]; path = os.path.join(ckd, "epoch%d.pt" % ep); assert G.sha_file(path) == E["model_checkpoint"]["sha256"]
            reloaded = G.load_for_inference(X, path)
            agree = {}
            for split in ("validation", "fleurs"):
                if split not in X.sets: continue
                h = X.decode(reloaded, split, evl(split)); X.dump_hyps(os.path.join(out, "hyps_%s_epoch%d_reloaded.jsonl" % ("val" if split == "validation" else "fleurs", ep)), h)
                agree[split] = {"compared": len(h), "identical": sum(h[i] == memhyp[ep][split][i] for i in h)}
                if ep == last:
                    X.dump_hyps(os.path.join(out, "hyps_%s_final.jsonl" % ("val" if split == "validation" else "fleurs")), h); S["final_validation" if split == "validation" else "final_fleurs"] = X.score(split, h)
            E["reload_agreement"] = agree
            if ep == last: S["reload_agreement_with_in_memory"] = agree["validation"]
            del reloaded
            save()
        S["status"] = "COMPLETE" if last == job["epochs"] else "PARTIAL"
    except Exception as e:
        S["status"] = "FAILED"; S["error"] = "%s: %s" % (type(e).__name__, str(e)[:600]); S["traceback"] = traceback.format_exc()[-2500:]
    S["job_wall_seconds"] = round(time.time() - T0, 1); save()
    print("[job]", job["run_id"], S["status"], S.get("error", ""), flush=True)

_g3_smoke = G.run_smoke
def run_smoke(J):
    """disk preflight + grouping assertions for BOTH E2 configurations, then the unchanged G3 smoke gate (with the E2b grouping for its optimizer steps). Any failure = no training."""
    out = J["out_dir"]; os.makedirs(out, exist_ok=True); cfg = J["g4"]
    pre = {"free_gib_checkpoint_filesystem": round(free_gib(cfg["ckpt_dir"]), 2), "required_gib": cfg["min_free_gib"], "grouping": {}}
    try:
        assert pre["free_gib_checkpoint_filesystem"] >= cfg["min_free_gib"], "not enough disk for per-epoch retention: %s GiB free" % pre["free_gib_checkpoint_filesystem"]
        X = G.Ctx(J); stock = X.stock_model(); X.apply_method(stock, "A1")
        for j in cfg["jobs"]:
            import copy as _c
            m = _c.deepcopy(stock); CUR["output_lr"] = j["output_lr"]; opt, sched = make_optimizer(m, j["encoder_lr"]); pre["grouping"][j["run_id"]] = opt.g4_report
            ratio = j["output_lr"] / j["encoder_lr"]
            for step, ep in ((1, 0), (250, 0), (500, 0), (1000, 2), (1512, 3)):
                sched.step_epoch(ep); sched.step_batch(step); by = {i["side"]: g["lr"] for g, i in zip(opt.param_groups, opt.g4_report["groups"])}
                assert abs(by["output"] / by["encoder"] / ratio - 1) <= 1e-9, ("Eden does not keep the ratio", step, by)
            del m, opt, sched
        del stock, X; pre["status"] = "PASS"
    except Exception as e:
        pre["status"] = "FAIL"; pre["error"] = "%s: %s" % (type(e).__name__, str(e)[:600])
    G.jdump(os.path.join(out, "g4_preflight.json"), pre); print("[g4 preflight]", pre["status"], pre.get("error", ""), flush=True)
    if pre["status"] != "PASS":
        G.jdump(os.path.join(out, "smoke.json"), {"status": "FAILED_PREFLIGHT", "methods": {}}); return
    smoke_job = [j for j in cfg["jobs"] if j["encoder_lr"] == J["smoke_lr"]["A1"]][0]; CUR["output_lr"] = smoke_job["output_lr"]
    _g3_smoke(J)

def install():
    G.make_optimizer = make_optimizer; G.Trainer = Trainer; G.run_job = run_job; G.__file__ = os.path.abspath(__file__)
    _jd = G.jdump
    def run_smoke_with_cfg(J):
        J = dict(J, g4=json.load(open(os.path.join(os.path.dirname(J["out_dir"]), "g4_job_config.json")))); run_smoke(J)
    G.run_smoke = run_smoke_with_cfg

if __name__ == "__main__":
    install()
    if sys.argv[1] == "--worker":
        J = json.load(open(sys.argv[2]))
        (G.run_smoke if J["kind"] == "smoke" else G.run_job)(J)
    else:
        cfg = json.loads(sys.argv[7]); rep = os.path.dirname(sys.argv[1]); os.makedirs(rep, exist_ok=True)
        G.jdump(os.path.join(rep, "g4_job_config.json"), {"jobs": cfg["jobs"], "ckpt_dir": cfg["ckpt_dir"], "min_free_gib": cfg.get("min_free_gib", MIN_FREE_GIB)})
        G.main()
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
