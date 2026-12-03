"""G6 paired E6 stage: E6-Control and E6-Diverse, one per GPU, same seed / steps / learning rates / scheduler.
Reuses the unchanged G3 worker code (features, loss, SpecAugment, smoke gate, checkpoint format) and the G4 layer-wise optimizer and Trainer.
No evaluation decoding on GPU: interpolation and scoring run locally on CPU. Pair is all-or-nothing: if one arm fails, the other is stopped.
Frozen batch plans are inputs; nothing is resampled here. Eden's epoch is a VIRTUAL epoch of VIRTUAL_EPOCH steps in BOTH arms, so the
learning-rate schedule is identical even though the corpora differ in size.
usage (orchestrator): g6_stage_train.py OUT.json EXEC_ID WORKDIR SRC_DIR DATASET_DIR RIGHTS_JSON CFG_JSON GATES_JSON PINS_JSON ASSETS_DIR ICEFALL_DIR CP3_SCRIPTS_DIR
usage (worker):       g6_stage_train.py --worker JOB.json"""
import gzip, hashlib, io, json, os, shutil, subprocess, sys, time, traceback, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(os.path.dirname(HERE), "g3"), os.path.join(os.path.dirname(HERE), "g4")):
    if os.path.isdir(p) and p not in sys.path: sys.path.append(p)
import g3_stage_train as G
import g4_stage_train as G4

ARMS = ("control", "diverse")


def plan_digest(batches):
    return hashlib.sha256(json.dumps(batches, sort_keys=True).encode()).hexdigest()


def load_plans(assets, spec, steps):
    """-> {arm: batches}; refuses any plan that differs from the frozen content hash."""
    out = {}
    for arm in ARMS:
        with gzip.open(os.path.join(assets, "G6_%s_batches.json.gz" % arm), "rt", encoding="utf-8") as f: b = json.load(f)
        if len(b) != steps or plan_digest(b) != spec[arm]["plan_sha256"]: raise RuntimeError("batch plan differs from the frozen plan: " + arm)
        if len({i for x in b for i in x}) != spec[arm]["samples"]: raise RuntimeError("unique sample count differs: " + arm)
        out[arm] = b
    c, d = ({i for x in out[a] for i in x} for a in ARMS)
    if not c <= d: raise RuntimeError("Control is not a subset of Diverse")
    return out


def check_files(data, sums_sha, prefixes):
    sums = os.path.join(data, "SHA256SUMS")
    if G.sha_file(sums) != sums_sha: raise RuntimeError("SHA256SUMS differs from the pin: " + data)
    want = {l.split("  ", 1)[1].strip(): l.split("  ", 1)[0] for l in open(sums) if l.strip()}
    need = sorted(n for n in want if n.startswith(prefixes))
    if not need: raise RuntimeError("nothing to verify in " + data)
    bad = [n for n in need if G.sha_file(os.path.join(data, n)) != want[n]]
    if bad: raise RuntimeError("dataset files differ: %s" % bad[:3])
    return len(need)


def prepare_data(P, PINS, pool_dir, new_dir, work, ids_needed):
    """features for exactly the planned train ids (+ the Pool A validation set used by the smoke gate)."""
    import numpy as np, soundfile as sf
    from lhotse import Fbank, FbankConfig
    checked = check_files(pool_dir, PINS["EXPORT_SUMS_SHA256"], ("train_", "validation_"))
    checked += check_files(new_dir, PINS["NEW_SUMS_SHA256"], ("train_",))
    keep = ("sample_id", "num_samples", "text", "normalized_target_words")
    rows = lambda d, n: [json.loads(l) for l in open(os.path.join(d, n), encoding="utf-8") if l.strip()]
    items, sets, seen = [], {"train": [], "validation": []}, set()
    for root, name, split in ((pool_dir, "train_manifest.jsonl", "train"), (new_dir, "train_manifest.jsonl", "train"), (pool_dir, "validation_manifest.jsonl", "validation")):
        for r in rows(root, name):
            sid = r["sample_id"]
            if split == "train" and sid not in ids_needed: continue
            if split == "validation" and P.get("limit_validation") and len(sets["validation"]) >= P["limit_validation"]: continue
            if (split, sid) in seen: raise RuntimeError("duplicate sample id: " + sid)
            seen.add((split, sid)); sets[split].append({k: r.get(k) for k in keep}); items.append((split + "/" + sid, root, r))
    have = {r["sample_id"] for r in sets["train"]}
    if have != ids_needed: raise RuntimeError("train membership differs from the plans: missing %d" % len(ids_needed - have))
    if not P.get("rehearsal") and len(sets["validation"]) != 1436: raise RuntimeError("validation set size differs")
    D = os.path.join(work, "data"); os.makedirs(D, exist_ok=True)
    total = sum((r["num_samples"] + 80) // 160 + 1 for _, _, r in items)
    free = shutil.disk_usage(D).free
    if free < total * 320 + 2 * 2 ** 30: raise RuntimeError("not enough disk for features: %.1f GiB free" % (free / 2 ** 30))
    ex = Fbank(FbankConfig(num_mel_bins=80)); mm = np.lib.format.open_memmap(os.path.join(D, "features.npy"), mode="w+", dtype=np.float32, shape=(total, 80))
    index, off, zips = {}, 0, {}
    for key, root, r in items:
        zk = (root, r["shard"]); z = zips.get(zk) or zips.setdefault(zk, zipfile.ZipFile(os.path.join(root, r["shard"] + ".flacshard")))
        b = z.read(r["member"])
        if hashlib.sha256(b).hexdigest() != r["flac_sha256"]: raise RuntimeError("member hash differs: " + r["sample_id"])
        x, sr = sf.read(io.BytesIO(b), dtype="float32")
        if sr != 16000 or len(x) != r["num_samples"]: raise RuntimeError("audio format differs: " + r["sample_id"])
        f = np.asarray(ex.extract(x, 16000), dtype=np.float32); mm[off:off + len(f)] = f; index[key] = [off, len(f)]; off += len(f)
    mm.flush(); del mm
    json.dump(index, open(os.path.join(D, "index.json"), "w"))
    for k, v in sets.items(): json.dump(v, open(os.path.join(D, k + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    return D, {"files_hash_checked": checked, "train": len(sets["train"]), "validation": len(sets["validation"]), "train_hours": round(sum(r["num_samples"] for r in sets["train"]) / 57600000, 4), "feature_frames": off}


def state_digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_arm(J):
    X = G.Ctx(J); torch, np = X.torch, X.np; out = J["out_dir"]; os.makedirs(out, exist_ok=True)
    job = J["job"]; job["pins"] = J["pins"]; G4.CUR["output_lr"] = job["output_lr"]; T0 = time.time()
    ckd = os.path.join(J["ckpt_dir"], job["run_id"]); os.makedirs(ckd, exist_ok=True)
    S = {k: job[k] for k in ("run_id", "arm", "encoder_lr", "output_lr", "seed", "seed_index", "steps_planned", "plan_sha256")}
    S.update(status="RUNNING", checkpoints=[], gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), device_name=torch.cuda.get_device_name(0) if X.dev.type == "cuda" else "cpu")
    save = lambda: G.jdump(os.path.join(out, "run.json"), S)
    try:
        save()
        batches = json.load(open(J["plan_file"]))
        if plan_digest(batches) != job["plan_sha256"] or len(batches) != job["steps_planned"]: raise RuntimeError("plan differs")
        G.seed_all(torch, np, job["seed"])
        model = X.stock_model(); S["trainable_params"] = X.apply_method(model, "A1"); S["initial_state_sha256"] = state_digest(model)
        tr = G4.Trainer(X, model, "A1", job["lr"]); S["optimizer"] = {"class": "ScaledAdam", "clipping_scale": 2.0, "scheduler": "Eden(100000, 100), virtual epoch %d steps" % J["virtual_epoch"], "grouping": tr.opt.g4_report}
        dur = {r["sample_id"]: r["num_samples"] / 16000 for r in X.sets["train"]}
        lossf = open(os.path.join(out, "train_log.jsonl"), "w"); audio = 0.0; n = len(batches); marks = sorted(set(range(J["virtual_epoch"], n, J["virtual_epoch"])) | {n})
        marks = [m for m in marks if n - m >= J["virtual_epoch"] // 2 or m == n]
        if X.dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
        t = time.time(); ratio = job["output_lr"] / job["encoder_lr"]
        for i, b in enumerate(batches):
            if i % J["virtual_epoch"] == 0: tr.sched.step_epoch(i // J["virtual_epoch"])
            row = tr.step(b, job["seed"]); audio += sum(dur[s] for s in b); row.update(utterances=len(b), audio_seconds_cum=round(audio, 1), elapsed=round(time.time() - t, 1))
            if abs(row["lr_output"] / row["lr_encoder"] / ratio - 1.0) > 1e-9: raise RuntimeError("learning-rate ratio drifted")
            lossf.write(json.dumps(row) + "\n"); done = i + 1
            if done % 25 == 0 or done == 1:
                lossf.flush(); print("[%s] step %d/%d loss/frame %s %.0fs" % (job["run_id"], done, n, row.get("loss_per_frame"), time.time() - t), flush=True)
            if time.time() > J["deadline"]: raise TimeoutError("hard deadline at step %d" % done)
            if done in J["project_at"]:
                eta = time.time() + (time.time() - t) / done * (n - done) + J["tail_seconds"]
                S.setdefault("projections", []).append({"step": done, "seconds_per_step": round((time.time() - t) / done, 3), "margin_seconds": round(J["deadline"] - eta, 1)}); save()
                if eta > J["deadline"]: raise TimeoutError("projected overrun at step %d by %.0f s: stopping early" % (done, eta - J["deadline"]))
            if done in marks:
                payload = G.checkpoint_payload(X, model, "A1", dict(job, sampler="frozen_plan", epochs=0))
                payload.update(global_step=tr.step_no, arm=job["arm"], plan_sha256=job["plan_sha256"], optimizer_config=S["optimizer"], run_config={k: job[k] for k in ("run_id", "encoder_lr", "output_lr", "seed", "seed_index", "steps_planned")})
                c = G4.save_new(torch, payload, os.path.join(ckd, "step%d.pt" % done)); c["step"] = done; S["checkpoints"].append(c); save()
        lossf.close()
        S.update(steps_completed=tr.step_no, nonfinite_steps=sum(1 for l in open(os.path.join(out, "train_log.jsonl")) if not json.loads(l)["finite"]), amp_skipped_steps=int(tr.skipped),
                 train_wall_seconds=round(time.time() - t, 1), audio_exposure_seconds=round(audio, 1), peak_train_vram_mib=torch.cuda.max_memory_allocated() / 2 ** 20 if X.dev.type == "cuda" else None)
        probe = X.eval_batches("validation")[:2]; mem = X.decode(model, "validation", probe)
        del model, tr
        if X.dev.type == "cuda": torch.cuda.empty_cache()
        last = os.path.join(ckd, "step%d.pt" % n)
        if G.sha_file(last) != S["checkpoints"][-1]["sha256"]: raise RuntimeError("final checkpoint hash differs")
        back = X.decode(G.load_for_inference(X, last), "validation", probe)
        S["reload_agreement"] = {"compared": len(mem), "identical": sum(mem[k] == back[k] for k in mem)}
        if S["reload_agreement"]["identical"] < len(mem) - 1: raise RuntimeError("reloaded checkpoint decodes differently")
        S["status"] = "COMPLETE" if S["steps_completed"] == n else "FAILED"
    except Exception as e:
        S["status"] = "FAILED"; S["error"] = "%s: %s" % (type(e).__name__, str(e)[:600]); S["traceback"] = traceback.format_exc()[-2500:]
    S["job_wall_seconds"] = round(time.time() - T0, 1); save()
    print("[job]", job["run_id"], S["status"], S.get("error", ""), flush=True)


def worker(J):
    G.make_optimizer = G4.make_optimizer; G.Trainer = G4.Trainer; G4.CUR["output_lr"] = J["output_lr"]
    (G.run_smoke if J["kind"] == "smoke" else run_arm)(J)


def main():
    out, exec_id, work, src_dir, data, rights_json, cfg_json, gates_json, pins_json, assets, icefall, cp3 = sys.argv[1:13]
    sys.path.insert(0, src_dir)
    from g12_common import Report
    from prep_v2 import rights_gate as RG
    R = Report("g6_train", exec_id, "REAL_AUDIO_PILOT", out); rep = os.path.dirname(out); T0 = time.time(); summary = {"timing_seconds": {}, "jobs": []}
    def save():
        summary["elapsed_s"] = round(time.time() - T0, 1); G.jdump(os.path.join(rep, "g6_summary.json"), summary)
    procs = {}
    try:
        RG.require_cleared(json.loads(rights_json), "G6 paired fine-tuning")
        P = json.loads(cfg_json); gates = json.loads(gates_json); PINS = json.loads(pins_json); os.makedirs(work, exist_ok=True)
        R.add("A0.gates_open", all(gates.values()), json.dumps(gates), kind="REAL")
        deadline = T0 + P["stage_deadline_s"]
        import torch
        from huggingface_hub import hf_hub_download
        n_gpu = torch.cuda.device_count() if P["device"] == "cuda" else 2
        names = [torch.cuda.get_device_name(i) for i in range(n_gpu)] if P["device"] == "cuda" else ["cpu", "cpu"]
        summary["device"] = {"gpus": n_gpu, "names": names, "torch": torch.__version__}
        ok = P.get("rehearsal") or (n_gpu == 2 and all("T4" in n for n in names))
        R.add("A0b.two_t4", ok, str(names), kind="REAL")
        if not ok: raise RuntimeError("two T4 are required for the paired budget: stopping before spending budget")
        bpe = os.path.join(assets, "tokenizer", "bpe.model"); ncfg = os.path.join(assets, "normalize_cfg.json")
        ck = P.get("checkpoint_file") or hf_hub_download(PINS["MODEL_REPO"], "model.pt", revision=PINS["MODEL_REVISION"], local_dir=os.path.join(work, "model"))
        head = subprocess.run(["git", "-C", icefall, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        pins_ok = G.sha_file(ck) == PINS["MODEL_SHA256"] and G.sha_file(bpe) == PINS["BPE_SHA256"] and (P.get("rehearsal") or head == PINS["ICEFALL_COMMIT"])
        R.add("A1.pins", pins_ok, "ckpt/bpe/icefall", kind="REAL")
        if not pins_ok: raise RuntimeError("a pin differs: stopping")
        plans = load_plans(assets, P["arms"], P["steps"]); R.add("A2.frozen_plans", True, json.dumps({a: plan_digest(plans[a])[:12] for a in ARMS}), kind="REAL")
        plan_files = {}
        for a in ARMS:
            plan_files[a] = os.path.join(work, "plan_%s.json" % a); json.dump(plans[a], open(plan_files[a], "w"))
        t = time.time(); D, info = prepare_data(P, PINS, data, P["new_data_dir"], work, {i for b in plans["diverse"] for i in b}); summary["data"] = info
        summary["timing_seconds"]["data_and_features"] = round(time.time() - t, 1); R.add("A3.data", True, json.dumps(info), kind="REAL"); save()
        common = {"src_dir": src_dir, "scripts_dir": cp3, "icefall": icefall, "device": P["device"], "bpe": bpe, "normalize_cfg": ncfg, "data_dir": D, "checkpoint": ck, "pins": PINS, "output_lr": P["output_lr"]}
        os.makedirs(os.path.join(rep, "logs"), exist_ok=True); os.makedirs(P["ckpt_dir"], exist_ok=True)
        free_ck = shutil.disk_usage(P["ckpt_dir"]).free / 2 ** 30; summary["free_gib"] = {"checkpoints": round(free_ck, 2), "work_after_features": round(shutil.disk_usage(work).free / 2 ** 30, 2)}
        R.add("A4.checkpoint_disk", free_ck >= P["min_ckpt_free_gib"], "%.2f GiB free, need %.2f" % (free_ck, P["min_ckpt_free_gib"]), kind="REAL")
        if free_ck < P["min_ckpt_free_gib"]: raise RuntimeError("not enough disk for checkpoints: no training")
        def spawn(J, gpu, name):
            jf = os.path.join(work, name + ".job.json"); G.jdump(jf, J); env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            lf = open(os.path.join(rep, "logs", "worker_%s.log" % name), "w")
            return subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", jf], stdout=lf, stderr=subprocess.STDOUT, env=env)
        # ---- smoke gate (step-0 identity, finite loss/grads, optimizer steps, reload, A0 reproduces G2)
        t = time.time()
        pr = spawn(dict(common, kind="smoke", methods=["A1"], out_dir=os.path.join(rep, "smoke"), scratch=work, tol=P["tol"], smoke_steps=P["smoke_steps"], smoke_lr={"A1": P["encoder_lr"]},
                        g2_hyps=None if P.get("rehearsal") else os.path.join(assets, "g2_hyps_val_greedy.jsonl"), plan_first_epoch=plans["diverse"][: P["virtual_epoch"]]), 0, "smoke")
        procs["smoke"] = pr
        try: pr.wait(timeout=P["smoke_timeout_s"])
        except subprocess.TimeoutExpired: pr.kill()
        summary["timing_seconds"]["smoke"] = round(time.time() - t, 1)
        sp = os.path.join(rep, "smoke", "smoke.json"); sm = json.load(open(sp)) if os.path.isfile(sp) else {}
        m = sm.get("methods", {}).get("A1", {}); a0 = sm.get("A0_validation", {})
        a0_ok = P.get("rehearsal") or (bool(a0) and abs(a0["wer"] - P["g2_a0_wer"]) <= P["tol"]["a0_wer_points"])
        R.add("G30.A0_reproduces_G2", a0_ok, "A0 WER %s" % a0.get("wer"), kind="REAL")
        R.add("G30.smoke_passed", m.get("status") == "PASS", json.dumps(m.get("checks") or m.get("error")), kind="REAL")
        if not a0_ok or m.get("status") != "PASS": raise RuntimeError("smoke gate failed: no training")
        # the smoke median is recorded only: in earlier runs it was ~2.5x the training average, so it cannot gate the pair. The pair is stopped early by the
        # in-training projections (project_at) and by the stage deadline.
        peak = m.get("peak_vram_mib"); R.add("G30.peak_vram", P.get("rehearsal") or (peak is not None and peak <= P["max_smoke_vram_mib"]), "peak %s MiB" % peak, kind="REAL")
        if not P.get("rehearsal") and (peak is None or peak > P["max_smoke_vram_mib"]): raise RuntimeError("peak VRAM too close to the device limit: no training")
        summary["smoke_seconds_per_step_median"] = m["seconds_per_step_median"]; summary["seconds_left_at_pair_start"] = round(deadline - time.time(), 1); save()
        R.add("G31.enough_time_for_pair", P.get("rehearsal") or deadline - time.time() >= P["min_seconds_for_pair"], "left %s s, need %s s" % (summary["seconds_left_at_pair_start"], P.get("min_seconds_for_pair")), kind="REAL")
        if not P.get("rehearsal") and deadline - time.time() < P["min_seconds_for_pair"]: raise RuntimeError("not enough time left for the pair: no training")
        # ---- the pair
        jobs = {}
        for gpu, a in enumerate(ARMS):
            job = {"run_id": "g6-e6-%s-s1" % a, "arm": a, "method": "A1", "lr": P["encoder_lr"], "encoder_lr": P["encoder_lr"], "output_lr": P["output_lr"], "seed": P["seed"], "seed_index": 1, "steps_planned": P["steps"], "plan_sha256": P["arms"][a]["plan_sha256"]}
            jobs[a] = (job, time.time())
            procs[a] = spawn(dict(common, kind="job", job=job, out_dir=os.path.join(rep, "runs", job["run_id"]), ckpt_dir=P["ckpt_dir"], plan_file=plan_files[a], deadline=deadline - 30,
                                  virtual_epoch=P["virtual_epoch"], project_at=P["project_at"], tail_seconds=P["tail_seconds"]), gpu, job["run_id"])
            print("[start]", job["run_id"], "on gpu", gpu, flush=True)
        def status_of(a):
            p = os.path.join(rep, "runs", jobs[a][0]["run_id"], "run.json")
            return json.load(open(p)) if os.path.isfile(p) else {}
        while any(procs[a].poll() is None for a in ARMS):
            time.sleep(P.get("poll_seconds", 5))
            failed = [a for a in ARMS if procs[a].poll() is not None and status_of(a).get("status") != "COMPLETE"]
            if failed or time.time() > deadline:
                summary["pair_stopped"] = "arm failed: %s" % failed if failed else "stage deadline"
                for a in ARMS:
                    if procs[a].poll() is None: procs[a].kill()
                break
        for a in ARMS:
            procs[a].wait(); rj = status_of(a); st = rj.get("status", "FAILED"); st = "FAILED" if st == "RUNNING" else st
            summary["jobs"].append(dict(jobs[a][0], status=st, error=rj.get("error"), steps_completed=rj.get("steps_completed"), audio_exposure_seconds=rj.get("audio_exposure_seconds"), train_wall_seconds=rj.get("train_wall_seconds"), checkpoints=rj.get("checkpoints")))
        done = [j for j in summary["jobs"] if j["status"] == "COMPLETE" and j["steps_completed"] == P["steps"]]
        R.add("B1.both_arms_completed_all_steps", len(done) == 2, json.dumps({j["arm"]: [j["status"], j["steps_completed"]] for j in summary["jobs"]}), kind="REAL")
        shutil.rmtree(D, ignore_errors=True); save()
    except BaseException as e:
        for p in procs.values():
            if p.poll() is None: p.kill()
        R.add("X.stage_exception", False, "EXCEPTION %s: %s | %s" % (type(e).__name__, str(e)[:400], traceback.format_exc()[-1200:]), kind="REAL")
        try: save()
        except Exception: pass
    R.finalize()


if __name__ == "__main__":
    if sys.argv[1] == "--worker": worker(json.load(open(sys.argv[2])))
    else: main()
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
