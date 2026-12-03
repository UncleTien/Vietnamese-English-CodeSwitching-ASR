"""Stage `g3_train`: real-data fine-tuning of Gipformer 1.5 (protocol g3_protocol_v1). One orchestrator + one subprocess per job per GPU.
usage (orchestrator): g3_stage_train.py OUT.json EXEC_ID WORKDIR SRC_DIR DATASET_DIR RIGHTS_JSON G3_JSON GATES_JSON PINS_JSON ASSETS_DIR ICEFALL_DIR CP3_SCRIPTS_DIR
usage (worker):       g3_stage_train.py --worker JOB.json"""
import collections, copy, hashlib, io, json, math, os, random, shutil, subprocess, sys, tarfile, time, traceback, zipfile

LOG_EPS = math.log(1e-10)
BUDGET = {"L": 2067456, "C": 2231986}

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def git_blob_sha1(p):
    d = open(p, "rb").read(); return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()

def jdump(p, o):
    with open(p + ".part", "w", encoding="utf-8") as f: json.dump(o, f, indent=1, sort_keys=True, ensure_ascii=False, default=str)
    os.replace(p + ".part", p)

def jlines(p, rows):
    with open(p + ".part", "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(p + ".part", p)

def setup_paths(J):
    for p in (J["src_dir"], J["scripts_dir"]):
        if p not in sys.path: sys.path.insert(0, p)

# ============================================================================ worker side
class Ctx:
    """everything a job needs: features (memory-mapped), references, tokenizer, model factory, decoder."""
    def __init__(self, J):
        setup_paths(J)
        import numpy as np, torch, sentencepiece as spm
        from prep_v2 import textnorm
        from g3 import metrics as M
        import cp33_core as C
        from cp3_build import add_paths
        add_paths(J["icefall"])
        self.np, self.torch, self.M, self.C, self.textnorm = np, torch, M, C, textnorm
        self.J = J; self.dev = torch.device(J["device"]); torch.set_num_threads(2)
        self.sp = spm.SentencePieceProcessor(model_file=J["bpe"]); self.ncfg = json.load(open(J["normalize_cfg"]))
        D = J["data_dir"]; self.feats = np.load(os.path.join(D, "features.npy"), mmap_mode="r"); self.index = json.load(open(os.path.join(D, "index.json")))
        self.sets = {k: json.load(open(os.path.join(D, k + ".json"), encoding="utf-8")) for k in ("train", "validation", "fleurs") if os.path.isfile(os.path.join(D, k + ".json"))}
        self.by = {k: {r["sample_id"]: r for r in v} for k, v in self.sets.items()}
        self.vocab_first = M.by_first(M.train_vocabulary(self.sets["train"]))
        self.ck_state = None

    def feat(self, key):
        o, n = self.index[key]; return self.torch.from_numpy(self.np.array(self.feats[o:o + n]))

    def pad(self, keys):
        F = [self.feat(k) for k in keys]
        return self.torch.nn.utils.rnn.pad_sequence(F, batch_first=True, padding_value=LOG_EPS), self.torch.tensor([f.shape[0] for f in F], dtype=self.torch.int64)

    def base_state(self):
        if self.ck_state is None:
            sd = self.torch.load(self.J["checkpoint"], map_location="cpu", weights_only=True)["model"]
            self.ck_state = {k: v for k, v in sd.items() if not k.startswith("ctc_output.")}
        return self.ck_state

    def stock_model(self):
        from cp3_build import build_model
        model, params, _ = build_model(self.J["icefall"], use_ctc=False); model.load_state_dict(self.base_state(), strict=True)
        model.to(self.dev); model.unk_id = self.sp.piece_to_id("<unk>"); return model

    def apply_method(self, model, method):
        """inject adapters / select the trainable scope. -> trainable parameter count"""
        C = self.C
        if method in ("L", "C"):
            builder = (lambda n, m: C.LoRAWeight(m.weight, 8, init="zeroB", seed=seed_of(n))) if method == "L" else (lambda n, m: C.CSSVDWeight(m.weight, 0.4, "tail_rot", init_std=1e-4, seed=seed_of(n)))
            targets = C.select_targets(model, "T-all")
            if len(targets) != 288: raise RuntimeError("expected 288 target modules, got %d" % len(targets))
            C.inject(model, targets, builder, mode="full"); C.freeze_all_but_adapters(model); model.to(self.dev)
            if C.count_trainable(model) != BUDGET[method]: raise RuntimeError("adapter budget %d != %d" % (C.count_trainable(model), BUDGET[method]))
        else:
            for n, p in model.named_parameters():
                p.requires_grad_(True if method == "A1" else n.split(".")[0] in ("decoder", "joiner", "simple_am_proj", "simple_lm_proj"))
        return C.count_trainable(model)

    def frozen_digest(self, model):
        h = hashlib.sha256(); frozen = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
        for n, t in sorted(frozen + [("buf:" + n, b) for n, b in model.named_buffers()], key=lambda x: x[0]):
            h.update(n.encode()); h.update(t.detach().float().cpu().numpy().tobytes())
        return h.hexdigest(), len(frozen)

    def decode(self, model, split, batches):
        from beam_search import greedy_search_batch
        torch = self.torch; model.eval(); hyps = {}
        with torch.no_grad():
            for b in batches:
                x, lens = self.pad([split + "/" + i for i in b])
                eo, el = model.forward_encoder(x.to(self.dev), lens.to(self.dev))
                for i, h in zip(b, greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el)): hyps[i] = [int(v) for v in h]
        return hyps

    def eval_batches(self, split):
        from g3 import plan
        dur = {r["sample_id"]: r["num_samples"] for r in self.sets[split]}
        return plan.cut_batches(sorted(dur, key=lambda i: (-dur[i], i)), dur, 30000)          # same composition as G2

    def text(self, ids): return " ".join(self.textnorm.normalize(self.sp.decode(ids), self.ncfg)["normalized_text"].split())

    def score(self, split, hyps):
        rows = self.by[split]; refs = {i: rows[i]["text"] for i in hyps}; H = {i: self.text(h) for i, h in hyps.items()}
        lab = {i: rows[i].get("normalized_target_words", []) for i in hyps}
        return self.M.quick_scores(refs, H, lab, self.vocab_first if split == "validation" else None)

    def dump_hyps(self, path, hyps): jlines(path, [{"id": i, "tokens": hyps[i], "text": self.sp.decode(hyps[i])} for i in sorted(hyps)])

    # ---- loss exactly as finetune.py compute_loss
    def loss(self, model, ids, batch_idx_train, augment=None, split="train"):
        import k2
        torch = self.torch; x, lens = self.pad([split + "/" + i for i in ids])
        if augment is not None:
            seg = torch.stack([torch.arange(len(ids)), torch.zeros(len(ids), dtype=torch.int64), lens], dim=1).to(torch.int32)
            x = augment(x, supervision_segments=seg)
        y = k2.RaggedTensor(self.sp.encode([self.by[split][i]["text"] for i in ids], out_type=int)).to(self.dev)
        out = model(x=x.to(self.dev), x_lens=lens.to(self.dev), y=y, prune_range=5, am_scale=0.0, lm_scale=0.25)
        simple, pruned = out[0], out[1]; warm, s = 2000, 0.5
        ss = s if batch_idx_train >= warm else 1.0 - (batch_idx_train / warm) * (1.0 - s)
        ps = 1.0 if batch_idx_train >= warm else 0.1 + 0.9 * (batch_idx_train / warm)
        frames = int((lens // 4).sum())
        return ss * simple + ps * pruned, simple, pruned, frames

    def eval_loss(self, model, batches):
        """validation loss per frame, eval mode, fp32, final loss scales (curve only; never used for selection)."""
        torch = self.torch; model.eval(); tot = fr = 0.0
        with torch.no_grad():
            for b in batches:
                l, _, _, f = self.loss(model, b, 10 ** 9, split="validation"); tot += float(l); fr += f
        return tot / fr

def seed_of(name):
    import zlib
    return zlib.crc32(name.encode()) & 0x7FFFFFFF

def seed_all(torch, np, s):
    random.seed(s); np.random.seed(s % (2 ** 32)); torch.manual_seed(s)

def make_optimizer(model, lr):
    from icefall.utils import get_parameter_groups_with_lrs
    from optim import Eden, ScaledAdam
    groups = []
    for g in get_parameter_groups_with_lrs(model, lr=lr, include_names=True):
        g["named_params"] = [(n, p) for n, p in g["named_params"] if p.requires_grad]
        if g["named_params"]: groups.append(g)
    opt = ScaledAdam(groups, lr=lr, clipping_scale=2.0)
    return opt, Eden(opt, 100000.0, 100.0)

class Trainer:
    def __init__(self, X, model, method, lr):
        from lhotse.dataset import SpecAugment
        torch = X.torch; self.X, self.model, self.method = X, model, method; self.amp = X.dev.type == "cuda"
        self.opt, self.sched = make_optimizer(model, lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp, init_scale=1.0)
        self.aug = SpecAugment(time_warp_factor=80, num_frame_masks=10, features_mask_size=27, num_feature_masks=2, frames_mask_size=100)
        self.step_no = 0; self.bad = 0; self.skipped = 0

    def step(self, ids, seed):
        from train import set_batch_count
        X, torch, model = self.X, self.X.torch, self.model
        if (self.step_no % 10) == 0: set_batch_count(model, self.step_no * 300 / 600 + 100000)
        self.step_no += 1; model.train()
        seed_all(torch, X.np, seed * 100003 + self.step_no)          # identical augmentation / dropout stream for every arm
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            loss, simple, pruned, frames = X.loss(model, ids, self.step_no, augment=self.aug)
        if not bool(torch.isfinite(loss.detach())):
            self.bad += 1; self.opt.zero_grad()
            if self.bad >= 10: raise FloatingPointError("non-finite loss on 10 consecutive steps")
            return {"step": self.step_no, "finite": False}
        self.bad = 0
        self.scaler.scale(loss).backward(); self.sched.step_batch(self.step_no)
        before = self.scaler.get_scale(); self.scaler.step(self.opt); self.scaler.update(); self.opt.zero_grad()
        scale = self.scaler.get_scale(); self.skipped += scale < before
        if self.amp and (self.step_no - 1) % 100 == 0:
            if scale < 8.0 or (scale < 32.0 and (self.step_no - 1) % 400 == 0): self.scaler.update(scale * 2.0)
            if scale < 1e-5: raise FloatingPointError("grad scale too small")
        return {"step": self.step_no, "finite": True, "loss_per_frame": float(loss.detach()) / frames, "simple_per_frame": float(simple.detach()) / frames, "pruned_per_frame": float(pruned.detach()) / frames,
                "frames": frames, "lr": max(self.sched.get_last_lr()), "grad_scale": self.scaler.get_scale()}

# ---------------------------------------------------------------- checkpoints
def checkpoint_payload(X, model, method, job):
    torch = X.torch
    if method == "A1": kind, state = "full", {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    elif method == "A3a": kind, state = "partial", {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    else: kind, state = "adapter", X.C.adapter_state_dict(model)
    return {"format": "g3.checkpoint/1", "kind": kind, "method": method, "state": state,
            "config": {k: job[k] for k in ("run_id", "method", "lr", "sampler", "epochs", "seed_index")}, "base_checkpoint_sha256": job["pins"]["MODEL_SHA256"], "bpe_sha256": job["pins"]["BPE_SHA256"], "icefall_commit": job["pins"]["ICEFALL_COMMIT"],
            "adapter_spec": {"L": {"type": "LoRA", "r": 8, "init": "zeroB", "targets": "T-all"}, "C": {"type": "CSSVD", "p": 0.4, "mode": "tail_rot", "targets": "T-all"}}.get(method)}

def save_checkpoint(X, payload, path):
    X.torch.save(payload, path + ".part"); os.replace(path + ".part", path)

def load_for_inference(X, path):
    """fresh pretrained model + checkpoint -> a STOCK-architecture model (adapters merged)."""
    P = X.torch.load(path, map_location="cpu", weights_only=True); model = X.stock_model()
    if P["kind"] == "full": model.load_state_dict(P["state"], strict=True)
    elif P["kind"] == "partial":
        params = dict(model.named_parameters())
        with X.torch.no_grad():
            for k, v in P["state"].items(): params[k].copy_(v.to(params[k].device))
    else:
        X.apply_method(model, P["method"]); X.C.load_adapter_state_dict(model, P["state"]); X.C.merge_and_unwrap(model)
        model.load_state_dict(model.state_dict(), strict=True)
    return model.eval()

# ---------------------------------------------------------------- smoke test (G3.0 + NS1)
def run_smoke(J):
    X = Ctx(J); torch = X.torch; out = J["out_dir"]; os.makedirs(out, exist_ok=True); R = {"status": "RUNNING", "methods": {}}; T0 = time.time()
    save = lambda: jdump(os.path.join(out, "smoke.json"), R)
    stock = X.stock_model(); R["base_parameters_rnnt"] = sum(p.numel() for p in stock.parameters())
    t = time.time(); hv = X.decode(stock, "validation", X.eval_batches("validation")); R["A0_validation"] = X.score("validation", hv); R["A0_validation"]["decode_seconds"] = round(time.time() - t, 1); X.dump_hyps(os.path.join(out, "hyps_val_A0.jsonl"), hv)
    g2 = {r["id"]: r["tokens"] for r in map(json.loads, open(J["g2_hyps"], encoding="utf-8"))} if J.get("g2_hyps") else {}
    R["A0_identical_to_G2"] = {"compared": len(g2), "identical": sum(hv.get(i) == v for i, v in g2.items())}
    if "fleurs" in X.sets:
        hf = X.decode(stock, "fleurs", X.eval_batches("fleurs")); R["A0_fleurs"] = X.score("fleurs", hf); X.dump_hyps(os.path.join(out, "hyps_fleurs_A0.jsonl"), hf)
    plan0 = J["plan_first_epoch"]; probe = plan0[0]; evb = X.eval_batches("validation")[:2]
    longest = max(range(len(plan0)), key=lambda i: len(plan0[i]) * max(X.index["train/" + s][1] for s in plan0[i]))
    stock.eval()
    with torch.no_grad(): l0 = float(X.loss(stock, probe, 10 ** 9)[0])
    h0 = X.decode(stock, "validation", evb); del stock
    if X.dev.type == "cuda": torch.cuda.empty_cache()
    save()
    for method in J["methods"]:
        m = {"status": "RUNNING"}; R["methods"][method] = m
        try:
            model = X.stock_model(); m["trainable_params"] = X.apply_method(model, method); model.eval()
            if method == "C":
                # CSSVD structural identity is tested with A = 0 (as in CP3.3); the deviation of the real N(0, 1e-4) init is recorded separately
                with torch.no_grad(): l_init = float(X.loss(model, probe, 10 ** 9)[0])
                h_init = X.decode(model, "validation", evb); m["actual_init_loss_rel_diff"] = abs(l_init - l0) / abs(l0); m["actual_init_hyps_identical"] = sum(h_init[i] == h0[i] for i in h0)
                keep = {n: p.detach().clone() for n, p in model.named_parameters() if ".provider." in n}
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in keep: p.zero_()
                model.eval()
            with torch.no_grad(): l1 = float(X.loss(model, probe, 10 ** 9)[0])
            m["step0_loss_rel_diff"] = abs(l1 - l0) / abs(l0); h1 = X.decode(model, "validation", evb); m["step0_hyps_identical"] = sum(h1[i] == h0[i] for i in h0); m["step0_hyps_compared"] = len(h0)
            if method == "C":
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in keep: p.copy_(keep[n])
            fd0, m["frozen_tensors"] = X.frozen_digest(model); before = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
            lr = J["smoke_lr"][method]; tr = Trainer(X, model, method, lr); logs = []
            if X.dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
            seq = [plan0[longest]] + plan0[1:J["smoke_steps"]]; times = []
            for k, b in enumerate(seq):
                t = time.time(); logs.append(tr.step(b, 424242))
                if X.dev.type == "cuda": torch.cuda.synchronize()
                times.append(time.time() - t)
            tail = sorted(times[2:]) or times
            m["steps"] = len(seq); m["all_losses_finite"] = all(l["finite"] for l in logs); m["amp_skipped_steps"] = tr.skipped; m["seconds_per_step_median"] = tail[len(tail) // 2]
            m["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20 if X.dev.type == "cuda" else None; m["loss_log"] = logs
            # one more backward to check that gradients are finite (unscaled)
            model.train(); model.zero_grad(set_to_none=True); l, _, _, _ = X.loss(model, probe, 10 ** 9); l.backward()
            gr = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            m["grad_tensors"] = len(gr); m["grads_finite"] = bool(gr) and all(bool(torch.isfinite(g).all()) for g in gr); m["frozen_has_grad"] = any(p.grad is not None for p in model.parameters() if not p.requires_grad); model.zero_grad(set_to_none=True)
            changed = [n for n, p in model.named_parameters() if p.requires_grad and not torch.equal(p.detach().cpu(), before[n])]
            m["trainable_tensors"] = len(before); m["trainable_tensors_changed"] = len(changed)
            m["frozen_unchanged"] = X.frozen_digest(model)[0] == fd0
            ckp = os.path.join(J["scratch"], "smoke_%s.pt" % method); job = {"run_id": "smoke", "method": method, "lr": lr, "sampler": "uniform", "epochs": 0, "seed_index": 0, "pins": J["pins"]}
            save_checkpoint(X, checkpoint_payload(X, model, method, job), ckp); m["checkpoint_bytes"] = os.path.getsize(ckp)
            ha = X.decode(model, "validation", evb); model.eval()
            with torch.no_grad(): la = float(X.loss(model, probe, 10 ** 9)[0])
            reloaded = load_for_inference(X, ckp); hb = X.decode(reloaded, "validation", evb)
            with torch.no_grad(): lb = float(X.loss(reloaded, probe, 10 ** 9)[0])
            m["reload_loss_rel_diff"] = abs(la - lb) / abs(la); m["reload_hyps_identical"] = sum(ha[i] == hb[i] for i in ha); m["reload_hyps_compared"] = len(ha)
            checks = {"step0_loss": m["step0_loss_rel_diff"] <= J["tol"]["step0_loss_rel"], "step0_hyps": m["step0_hyps_identical"] == m["step0_hyps_compared"], "finite_loss": m["all_losses_finite"], "finite_grads": m["grads_finite"] and not m["frozen_has_grad"],
                      "trainable_changed": m["trainable_tensors_changed"] > 0, "frozen_unchanged": m["frozen_unchanged"], "reload_loss": m["reload_loss_rel_diff"] <= J["tol"]["reload_loss_rel"], "reload_hyps": m["reload_hyps_identical"] >= m["reload_hyps_compared"] - J["tol"].get("reload_hyps_allowed_diff", 0)}
            m["checks"] = checks; m["status"] = "PASS" if all(checks.values()) else "FAIL"
            os.remove(ckp); del model, reloaded, tr
        except Exception as e:
            m["status"] = "FAIL"; m["error"] = "%s: %s" % (type(e).__name__, str(e)[:600]); m["traceback"] = traceback.format_exc()[-2000:]
        if X.dev.type == "cuda": torch.cuda.empty_cache()
        print("[smoke]", method, m["status"], m.get("checks"), m.get("error", ""), "s/step", m.get("seconds_per_step_median"), flush=True); save()
    R["wall_seconds"] = round(time.time() - T0, 1); R["status"] = "DONE"; save()

# ---------------------------------------------------------------- one fine-tuning job
def run_job(J):
    X = Ctx(J); torch, np = X.torch, X.np; out = J["out_dir"]; os.makedirs(out, exist_ok=True); os.makedirs(J["ckpt_dir"], exist_ok=True)
    job = J["job"]; job["pins"] = J["pins"]; method = job["method"]; T0 = time.time()
    S = {"run_id": job["run_id"], "method": method, "lr": job["lr"], "sampler": job["sampler"], "epochs_planned": job["epochs"], "seed_index": job["seed_index"], "seed": job["seed"], "status": "RUNNING", "epochs": [], "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
         "device_name": torch.cuda.get_device_name(0) if X.dev.type == "cuda" else "cpu"}
    save = lambda: jdump(os.path.join(out, "run.json"), S)
    try:
        plans = json.load(open(J["plan_file"]))[: job["epochs"]]
        S["plan_sha256"] = hashlib.sha256(json.dumps(plans).encode()).hexdigest(); S["steps_planned"] = sum(len(p) for p in plans)
        seed_all(torch, np, job["seed"])
        model = X.stock_model(); S["trainable_params"] = X.apply_method(model, method); S["total_params_in_memory"] = sum(p.numel() for p in model.parameters())
        fd0, S["frozen_tensors"] = X.frozen_digest(model)
        tr = Trainer(X, model, method, job["lr"]); lossf = open(os.path.join(out, "train_log.jsonl"), "w"); evb = X.eval_batches("validation")
        S["val_loss_per_frame_step0"] = X.eval_loss(model, evb)
        ckpt = os.path.join(J["ckpt_dir"], job["run_id"] + ".pt"); train_seconds = 0.0; audio = 0.0; peak = 0.0; last_hyps = None; save()
        dur = {r["sample_id"]: r["num_samples"] / 16000 for r in X.sets["train"]}
        for ep, batches in enumerate(plans, 1):
            if ep > 1:
                per = train_seconds / (ep - 1) + 90
                if time.time() + per * 1.15 > J["deadline"]: S["status_reason"] = "deadline: epoch %d not started" % ep; break
            tr.sched.step_epoch(ep - 1)
            if X.dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
            t = time.time(); acc = []; ep_audio = 0.0
            for bi, b in enumerate(batches):
                row = tr.step(b, job["seed"]); row.update(epoch=ep, utterances=len(b)); ep_audio += sum(dur[i] for i in b); row["audio_seconds_cum"] = round(audio + ep_audio, 1)
                lossf.write(json.dumps(row) + "\n"); acc.append(row)
                if bi % 25 == 0:
                    lossf.flush(); print("[%s] ep %d step %d/%d loss/frame %s %.0fs" % (job["run_id"], ep, bi + 1, len(batches), row.get("loss_per_frame"), time.time() - t), flush=True)
                if time.time() > J["deadline"]: raise TimeoutError("hard deadline inside epoch %d" % ep)
            if X.dev.type == "cuda": torch.cuda.synchronize(); peak = max(peak, torch.cuda.max_memory_allocated() / 2 ** 20)
            wall = time.time() - t; train_seconds += wall; audio += ep_audio; lossf.flush()
            fin = [r for r in acc if r["finite"]]
            E = {"epoch": ep, "steps": len(batches), "audio_seconds": round(ep_audio, 1), "train_wall_seconds": round(wall, 1), "train_loss_per_frame": sum(r["loss_per_frame"] * r["frames"] for r in fin) / sum(r["frames"] for r in fin), "nonfinite_steps": len(acc) - len(fin)}
            save_checkpoint(X, checkpoint_payload(X, model, method, job), ckpt)                      # periodic persistence (same run only)
            E["val_loss_per_frame"] = X.eval_loss(model, evb)
            last_hyps = X.decode(model, "validation", evb); E["validation"] = X.score("validation", last_hyps); X.dump_hyps(os.path.join(out, "hyps_val_epoch%d.jsonl" % ep), last_hyps)
            S["epochs"].append(E); S["epochs_completed"] = ep; S["steps_completed"] = tr.step_no; save()
            print("[%s] epoch %d done: WER %.2f KW %.2f train %.0fs" % (job["run_id"], ep, E["validation"]["wer"], E["validation"]["kw_strict_recall"], wall), flush=True)
        lossf.close()
        S.update(train_wall_seconds=round(train_seconds, 1), audio_exposure_seconds=round(audio, 1), peak_train_vram_mib=peak, amp_skipped_steps=tr.skipped, frozen_unchanged=X.frozen_digest(model)[0] == fd0)
        S["checkpoint"] = {"file": os.path.basename(ckpt), "bytes": os.path.getsize(ckpt), "sha256": sha_file(ckpt)}
        del model, tr
        if X.dev.type == "cuda": torch.cuda.empty_cache()
        # ---- final numbers come from the checkpoint reloaded from disk
        reloaded = load_for_inference(X, ckpt); hv = X.decode(reloaded, "validation", evb); X.dump_hyps(os.path.join(out, "hyps_val_final.jsonl"), hv)
        S["final_validation"] = X.score("validation", hv); S["reload_agreement_with_in_memory"] = {"compared": len(hv), "identical": sum(hv[i] == last_hyps[i] for i in hv)}
        if "fleurs" in X.sets:
            hf = X.decode(reloaded, "fleurs", X.eval_batches("fleurs")); X.dump_hyps(os.path.join(out, "hyps_fleurs_final.jsonl"), hf); S["final_fleurs"] = X.score("fleurs", hf)
        S["status"] = "COMPLETE" if S.get("epochs_completed") == job["epochs"] else "PARTIAL"
    except Exception as e:
        S["status"] = "FAILED"; S["error"] = "%s: %s" % (type(e).__name__, str(e)[:600]); S["traceback"] = traceback.format_exc()[-2500:]
    S["job_wall_seconds"] = round(time.time() - T0, 1); save()
    print("[job]", job["run_id"], S["status"], S.get("error", ""), flush=True)

# ============================================================================ orchestrator
def prepare_data(P, PINS, data, work, assets, R, summary, textnorm, ncfg):
    """verify hashes, decode audio, extract features once into a memory-mapped file."""
    import numpy as np, soundfile as sf
    from lhotse import Fbank, FbankConfig
    from huggingface_hub import hf_hub_download
    ex = Fbank(FbankConfig(num_mel_bins=80)); D = os.path.join(work, "data"); os.makedirs(D, exist_ok=True)
    sums_p = os.path.join(data, "SHA256SUMS"); want = {l.split("  ", 1)[1].strip(): l.split("  ", 1)[0] for l in open(sums_p) if l.strip()}
    need = sorted(n for n in want if n.startswith(("train_", "validation_")))
    bad = [n for n in need if sha_file(os.path.join(data, n)) != want[n]]
    ok = sha_file(sums_p) == PINS["EXPORT_SUMS_SHA256"] and not bad
    items, sets = [], {}; zips = {}
    for split in ("train", "validation"):
        rows = [json.loads(l) for l in open(os.path.join(data, split + "_manifest.jsonl"), encoding="utf-8")]
        if P.get("limit_" + split): rows = sorted(rows, key=lambda r: r["sample_id"])[:P["limit_" + split]]
        keep = ("sample_id", "num_samples", "text", "normalized_target_words", "channel_id", "youtube_id", "label_source")
        sets[split] = [{k: r.get(k) for k in keep} for r in rows]
        for r in rows: items.append((split + "/" + r["sample_id"], r))
    def audio_of(r):
        z = zips.get(r["shard"]) or zips.setdefault(r["shard"], zipfile.ZipFile(os.path.join(data, r["shard"] + ".flacshard")))
        b = z.read(r["member"])
        if hashlib.sha256(b).hexdigest() != r["flac_sha256"]: raise RuntimeError("member hash differs: " + r["sample_id"])
        x, sr = sf.read(io.BytesIO(b), dtype="float32"); assert sr == 16000 and len(x) == r["num_samples"]; return x
    total_frames = sum((r["num_samples"] + 80) // 160 for _, r in items)
    # ---- FLEURS (pinned files; never used for any selection)
    fl_rows, fl_audio = [], {}
    if P.get("fleurs"):
        fp = {n: hf_hub_download("google/fleurs", n, repo_type="dataset", revision=PINS["FLEURS_REVISION"], local_dir=os.path.join(work, "fleurs")) for n in ("data/vi_vn/dev.tsv", "data/vi_vn/audio/dev.tar.gz")}
        if not (git_blob_sha1(fp["data/vi_vn/dev.tsv"]) == PINS["FLEURS_TSV_GIT_SHA1"] and sha_file(fp["data/vi_vn/audio/dev.tar.gz"]) == PINS["FLEURS_TAR_SHA256"]): raise RuntimeError("FLEURS file hashes differ from the pins")
        wavs = {}
        with tarfile.open(fp["data/vi_vn/audio/dev.tar.gz"]) as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".wav"): wavs[os.path.basename(m.name)] = tf.extractfile(m).read()
        train_pcm = {json.loads(l)["pcm16_sha256"] for l in open(os.path.join(data, "train_manifest.jsonl"), encoding="utf-8")}; train_text = {r["text"] for r in sets["train"]}; excluded = 0
        for line in open(fp["data/vi_vn/dev.tsv"], encoding="utf-8"):
            c = line.rstrip("\n").split("\t")
            if len(c) < 4 or c[1] not in wavs: continue
            x16, sr = sf.read(io.BytesIO(wavs[c[1]]), dtype="int16"); x32, _ = sf.read(io.BytesIO(wavs[c[1]]), dtype="float32"); assert sr == 16000
            nt = " ".join(textnorm.normalize(c[3], ncfg)["normalized_text"].split())
            if hashlib.sha256(np.ascontiguousarray(x16, dtype="<i2").tobytes()).hexdigest() in train_pcm or nt in train_text: excluded += 1; continue
            uid = c[1][:-4]; fl_rows.append({"sample_id": uid, "num_samples": int(len(x32)), "text": nt, "sentence_id": c[0], "normalized_target_words": []}); fl_audio[uid] = x32
        sets["fleurs"] = fl_rows; total_frames += sum((r["num_samples"] + 80) // 160 for r in fl_rows); summary["fleurs"] = {"evaluated": len(fl_rows), "excluded_train_overlap": excluded}
        shutil.rmtree(os.path.join(work, "fleurs"), ignore_errors=True)
    mm = np.lib.format.open_memmap(os.path.join(D, "features.npy"), mode="w+", dtype=np.float32, shape=(total_frames + 16, 80)); index = {}; off = 0
    def put(key, x):
        nonlocal off
        f = np.asarray(ex.extract(x, 16000), dtype=np.float32); mm[off:off + len(f)] = f; index[key] = [off, len(f)]; off += len(f)
    for key, r in items: put(key, audio_of(r))
    for r in fl_rows: put("fleurs/" + r["sample_id"], fl_audio[r["sample_id"]])
    mm.flush(); del mm
    json.dump(index, open(os.path.join(D, "index.json"), "w"))
    for k, v in sets.items(): json.dump(v, open(os.path.join(D, k + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    summary["data"] = {"train": len(sets["train"]), "validation": len(sets["validation"]), "train_hours": round(sum(r["num_samples"] for r in sets["train"]) / 16000 / 3600, 3), "files_hash_checked": len(need), "bad_files": bad[:5], "feature_frames": off, "SHA256SUMS_sha256": sha_file(sums_p)}
    return D, sets, ok

def main():
    out, exec_id, work, src_dir, data, rights_json, cfg_json, gates_json, pins_json, assets, icefall, cp3 = sys.argv[1:13]
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, src_dir)
    from g12_common import Report
    from prep_v2 import rights_gate as RG
    R = Report("g3_train", exec_id, "REAL_AUDIO_PILOT", out); rep_dir = os.path.dirname(out); T0 = time.time(); summary = {"timing_seconds": {}, "jobs": []}
    def save():
        summary["elapsed_s"] = round(time.time() - T0, 1); jdump(os.path.join(rep_dir, "g3_summary.json"), summary)
    try:
        RG.require_cleared(json.loads(rights_json), "G3 fine-tuning")
        P = json.loads(cfg_json); gates = json.loads(gates_json); PINS = json.loads(pins_json); os.makedirs(work, exist_ok=True)
        R.add("A0.gates_open", all(gates.values()), json.dumps(gates), kind="REAL")
        deadline = T0 + P["stage_deadline_s"]
        import torch, sentencepiece as spm
        from huggingface_hub import hf_hub_download
        from prep_v2 import textnorm
        from g3 import plan, metrics as M
        n_gpu = torch.cuda.device_count() if P["device"] == "cuda" else 1
        names = [torch.cuda.get_device_name(i) for i in range(n_gpu)] if P["device"] == "cuda" else ["cpu"]
        summary["device"] = {"gpus": n_gpu, "names": names, "torch": torch.__version__}
        gpu_ok = P.get("rehearsal") or (n_gpu >= 1 and all("T4" in n for n in names))
        R.add("A0b.expected_device", gpu_ok, str(names), kind="REAL")
        if not gpu_ok: raise RuntimeError("not a T4: stopping before spending budget")
        bpe = os.path.join(assets, "tokenizer", "bpe.model"); ncfg = json.load(open(os.path.join(assets, "normalize_cfg.json")))
        ck = hf_hub_download(PINS["MODEL_REPO"], "model.pt", revision=PINS["MODEL_REVISION"], local_dir=os.path.join(work, "model"))
        head = subprocess.run(["git", "-C", icefall, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        t = time.time(); D, sets, ds_ok = prepare_data(P, PINS, data, work, assets, R, summary, textnorm, ncfg); summary["timing_seconds"]["data_and_features"] = round(time.time() - t, 1)
        pins_ok = ds_ok and sha_file(ck) == PINS["MODEL_SHA256"] and sha_file(bpe) == PINS["BPE_SHA256"] and head == PINS["ICEFALL_COMMIT"]
        R.add("A1.pins", pins_ok, "dataset=%s ckpt=%s bpe=%s icefall=%s" % (ds_ok, sha_file(ck)[:12], sha_file(bpe)[:12], head[:12]), kind="REAL")
        if not pins_ok: raise RuntimeError("a pin differs: stopping")
        if not P.get("rehearsal"): assert len(sets["train"]) == 12597 and len(sets["validation"]) == 1436
        # ---------------------------------------------------------------- batch plans (shared by all arms)
        clusters = json.load(open(os.path.join(assets, "train_neardup_clusters.json"))); ids_train = {r["sample_id"] for r in sets["train"]}; clusters = [[i for i in c if i in ids_train] for c in clusters]
        w, info = plan.keyword_weights(sets["train"], [c for c in clusters if len(c) > 1])
        plan_dir = os.path.join(rep_dir, "plans"); os.makedirs(plan_dir, exist_ok=True); plan_files = {}; summary["plans"] = {}
        need_plans = sorted({(j["sampler"], j["seed_index"]) for j in P["jobs"]} | {("uniform", 0)}); max_ep = max([j["epochs"] for j in P["jobs"]] + [1])
        for sampler, si in need_plans:
            seed = P["base_seed"] + 1000 * si
            uni = [plan.uniform_epoch(sets["train"], seed + e, P["max_batch_frames"]) for e in range(max_ep)]
            use = uni if sampler == "uniform" else [plan.kbs_epoch(sets["train"], w, seed + e, P["max_batch_frames"], len(uni[e])) for e in range(max_ep)]
            key = "%s_s%d" % (sampler, si); f = os.path.join(work, "plan_%s.json" % key); json.dump(use, open(f, "w")); plan_files[(sampler, si)] = f
            ex = plan.exposure(sets["train"], use, info); ex["plan_sha256"] = hashlib.sha256(json.dumps(use).encode()).hexdigest(); ex["steps_per_epoch"] = [len(e) for e in use]; summary["plans"][key] = ex
            jdump(os.path.join(plan_dir, "exposure_%s.json" % key), ex)
        summary["keyword_sampler"] = {k: v for k, v in info.items() if k not in ("strict", "f")}
        jlines(os.path.join(rep_dir, "kbs_weights.jsonl"), [{"id": i, "w": round(v, 6)} for i, v in sorted(w.items())])
        jlines(os.path.join(rep_dir, "fleurs_refs.jsonl"), [{k: r[k] for k in ("sample_id", "sentence_id", "text")} for r in sets.get("fleurs", [])])
        save()
        common = {"src_dir": src_dir, "scripts_dir": cp3, "icefall": icefall, "device": P["device"], "bpe": bpe, "normalize_cfg": os.path.join(assets, "normalize_cfg.json"), "data_dir": D, "checkpoint": ck, "pins": PINS}
        script = os.path.abspath(__file__)
        def spawn(J, gpu, logname):
            jf = os.path.join(work, logname + ".job.json"); jdump(jf, J); env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            lf = open(os.path.join(rep_dir, "logs", "worker_%s.log" % logname), "w"); return subprocess.Popen([sys.executable, script, "--worker", jf], stdout=lf, stderr=subprocess.STDOUT, env=env), lf
        os.makedirs(os.path.join(rep_dir, "logs"), exist_ok=True)
        gpu_seconds = 0.0
        # ---------------------------------------------------------------- G3.0 / NS1 smoke gate
        methods = sorted({j["method"] for j in P["jobs"]}, key=["A1", "A3a", "L", "C"].index)
        J = dict(common, kind="smoke", methods=methods, out_dir=os.path.join(rep_dir, "smoke"), scratch=work, tol=P["tol"], smoke_steps=P["smoke_steps"], smoke_lr=P["smoke_lr"], g2_hyps=None if P.get("rehearsal") else os.path.join(assets, "g2_hyps_val_greedy.jsonl"),
                 plan_first_epoch=json.load(open(plan_files[("uniform", 0)]))[0])
        t = time.time(); pr, lf = spawn(J, 0, "smoke")
        try: pr.wait(timeout=P["smoke_timeout_s"])
        except subprocess.TimeoutExpired: pr.kill()
        lf.close(); gpu_seconds += time.time() - t; summary["timing_seconds"]["smoke"] = round(time.time() - t, 1)
        sm = json.load(open(os.path.join(rep_dir, "smoke", "smoke.json"))) if os.path.isfile(os.path.join(rep_dir, "smoke", "smoke.json")) else {}
        passed = [m for m in methods if sm.get("methods", {}).get(m, {}).get("status") == "PASS"]
        a0 = sm.get("A0_validation", {})
        a0_ok = P.get("rehearsal") or (bool(a0) and abs(a0["wer"] - P["g2_a0_wer"]) <= P["tol"]["a0_wer_points"])
        R.add("G30.A0_reproduces_G2", a0_ok, "A0 WER %s vs G2 %s; identical hyps %s" % (a0.get("wer"), P["g2_a0_wer"], sm.get("A0_identical_to_G2")), kind="REAL")
        R.add("G30.smoke_methods_passed", bool(passed), "passed %s of %s" % (passed, methods), kind="REAL")
        summary["smoke_passed"] = passed; save()
        print("[smoke gate] passed:", passed, "A0 ok:", a0_ok, flush=True)
        if not a0_ok or not passed: raise RuntimeError("smoke gate failed: no training")
        # ---------------------------------------------------------------- job queue, one job per GPU
        sps = {m: sm["methods"][m]["seconds_per_step_median"] for m in passed}
        queue = []
        for j in P["jobs"]:
            j = dict(j, seed=P["base_seed"] + 1000 * j["seed_index"])
            if j["method"] not in passed: summary["jobs"].append({**j, "status": "NOT_EXECUTED", "reason": "smoke gate failed for this method"}); continue
            queue.append(j)
        running = {}
        steps_of = lambda j: sum(summary["plans"]["%s_s%d" % (j["sampler"], j["seed_index"])]["steps_per_epoch"][: j["epochs"]])
        while queue or running:
            for gpu in range(n_gpu):
                if gpu in running or not queue: continue
                j = queue.pop(0); first_epoch = steps_of(dict(j, epochs=1)) * sps[j["method"]] * 1.3 + 150
                if time.time() + first_epoch > deadline: summary["jobs"].append({**j, "status": "NOT_EXECUTED", "reason": "stage deadline"}); continue
                JJ = dict(common, kind="job", job=j, out_dir=os.path.join(rep_dir, "runs", j["run_id"]), ckpt_dir=P["ckpt_dir"], plan_file=plan_files[(j["sampler"], j["seed_index"])], deadline=deadline - 60)
                pr, lf = spawn(JJ, gpu, j["run_id"]); running[gpu] = (pr, lf, j, time.time()); print("[start]", j["run_id"], "on gpu", gpu, flush=True)
            time.sleep(5)
            for gpu, (pr, lf, j, t) in list(running.items()):
                if pr.poll() is None and time.time() < deadline + 120: continue
                if pr.poll() is None: pr.kill()
                lf.close(); dt = time.time() - t; gpu_seconds += dt; del running[gpu]
                rp = os.path.join(rep_dir, "runs", j["run_id"], "run.json"); rj = json.load(open(rp)) if os.path.isfile(rp) else {}
                st = rj.get("status", "FAILED"); st = "FAILED" if st == "RUNNING" else st
                summary["jobs"].append({**j, "status": st, "gpu": gpu, "wall_seconds": round(dt, 1), "error": rj.get("error"), "final_validation": rj.get("final_validation"), "final_fleurs": rj.get("final_fleurs")}); summary["gpu_device_seconds_used_by_jobs"] = round(gpu_seconds, 1); save()
                fv = rj.get("final_validation") or {}; print("[done]", j["run_id"], st, "WER", fv.get("wer"), "KW", fv.get("kw_strict_recall"), "VI", (rj.get("final_fleurs") or {}).get("wer"), "%.0fs" % dt, flush=True)
        summary["gpu_device_seconds_used_by_jobs"] = round(gpu_seconds, 1); save()
        done = [j for j in summary["jobs"] if j["status"] in ("COMPLETE", "PARTIAL")]
        R.add("B1.at_least_one_fine_tuning_run_completed", bool(done), "%d of %d jobs finished with a checkpoint" % (len(done), len(P["jobs"])), kind="REAL")
        R.add("B2.all_jobs_completed", all(j["status"] == "COMPLETE" for j in summary["jobs"]), json.dumps({j["run_id"]: j["status"] for j in summary["jobs"]}), hard=False, kind="REAL")
        shutil.rmtree(D, ignore_errors=True)
        save()
    except BaseException as e:
        R.add("X.stage_exception", False, "EXCEPTION %s: %s | %s" % (type(e).__name__, str(e)[:400], traceback.format_exc()[-1200:]), kind="REAL")
        try: save()
        except Exception: pass
    R.finalize()

if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        J = json.load(open(sys.argv[2]))
        (run_smoke if J["kind"] == "smoke" else run_job)(J)
    else:
        main()
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
