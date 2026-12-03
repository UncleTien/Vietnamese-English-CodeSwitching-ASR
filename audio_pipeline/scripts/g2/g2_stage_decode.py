"""Stage `g2_decode`: baseline decoding with the pretrained Gipformer 1.5 (no weight update, no LM, no hotword). DECODE ONLY: all scoring happens locally, so a scoring fix never costs GPU time.
Upstream icefall greedy_search_batch / modified_beam_search are used unmodified. Hypotheses are written phase by phase. Rights gate FIRST.
usage: g2_stage_decode.py OUT.json EXEC_ID WORKDIR SRC_DIR DATASET_DIR RIGHTS_JSON G2_JSON GATES_JSON PINS_JSON ASSETS_DIR ICEFALL_DIR CP3_SCRIPTS_DIR"""
import collections, hashlib, json, math, os, shutil, sys, tarfile, time, zipfile

LOG_EPS = math.log(1e-10)

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def git_blob_sha1(p):
    d = open(p, "rb").read(); return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()

def make_batches(items, max_frames):
    """items: [(id, n_samples)] -> deterministic batches, longest first, padded frames (count * longest) <= max_frames."""
    order = sorted(items, key=lambda x: (-x[1], x[0])); out, cur, longest = [], [], 0
    for i, n in order:
        T = (n + 80) // 160
        if cur and (len(cur) + 1) * max(longest, T) > max_frames: out.append(cur); cur, longest = [], 0
        cur.append(i); longest = max(longest, T)
    if cur: out.append(cur)
    return out

def word_errors(r, h):
    prev = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        c = [i]
        for j, y in enumerate(h, 1): c.append(min(prev[j] + 1, c[-1] + 1, prev[j - 1] + (x != y)))
        prev = c
    return prev[-1]

def main():
    out, exec_id, work, src_dir, data, rights_json, cfg_json, gates_json, pins_json, assets, icefall, cp3 = sys.argv[1:13]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, src_dir)
    from g12_common import Report
    from prep_v2 import rights_gate as RG
    R = Report("g2_decode", exec_id, "REAL_AUDIO_PILOT", out); rep_dir = os.path.dirname(out); T0 = time.time(); timing = {}; summary = {"phases": {}}
    def save_summary():
        summary["timing_seconds"] = timing; summary["elapsed_s"] = round(time.time() - T0, 1)
        with open(os.path.join(rep_dir, "g2_summary.json"), "w") as f: json.dump(summary, f, indent=1, sort_keys=True)
    def jl(name, rows):
        with open(os.path.join(rep_dir, name + ".part"), "w", encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(os.path.join(rep_dir, name + ".part"), os.path.join(rep_dir, name))
    try:
        RG.require_cleared(json.loads(rights_json), "G2 baseline decoding")
        P = json.loads(cfg_json); G = json.loads(gates_json); PINS = json.loads(pins_json); os.makedirs(work, exist_ok=True)
        R.add("A0.gates_open", all(G.values()), json.dumps(G), kind="REAL")
        deadline = T0 + P["stage_deadline_s"]; left = lambda: deadline - time.time()
        import numpy as np, soundfile as sf, torch
        from lhotse import Fbank, FbankConfig
        import sentencepiece as spm
        device = torch.device(P["device"]); gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        summary["device"] = {"type": device.type, "name": gpu, "count": torch.cuda.device_count() if device.type == "cuda" else 0, "torch": torch.__version__}
        R.add("A0b.expected_device", device.type == "cpu" if P.get("rehearsal") else (device.type == "cuda" and "T4" in gpu), gpu, kind="REAL")
        if not P.get("rehearsal") and not (device.type == "cuda" and "T4" in gpu): raise RuntimeError("not a T4 GPU: stopping before spending budget")
        # ---------------------------------------------------------------- pins: dataset (validation files), checkpoint, tokenizer
        t = time.time(); sums_p = os.path.join(data, "SHA256SUMS"); want = {l.split("  ", 1)[1].strip(): l.split("  ", 1)[0] for l in open(sums_p) if l.strip()}
        need = sorted(n for n in want if n.startswith("validation_"))
        bad = [n for n in need if sha_file(os.path.join(data, n)) != want[n]]
        ds_ok = sha_file(sums_p) == PINS["EXPORT_SUMS_SHA256"] and not bad and len(need) >= 3
        bpe = os.path.join(assets, "tokenizer", "bpe.model"); sp = spm.SentencePieceProcessor(model_file=bpe)
        from huggingface_hub import hf_hub_download
        ck = hf_hub_download(PINS["MODEL_REPO"], "model.pt", revision=PINS["MODEL_REVISION"], local_dir=os.path.join(work, "model")); ck_sha = sha_file(ck)
        import subprocess
        head = subprocess.run(["git", "-C", icefall, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        pins_ok = ds_ok and ck_sha == PINS["MODEL_SHA256"] and sha_file(bpe) == PINS["BPE_SHA256"] and head == PINS["ICEFALL_COMMIT"]
        summary["pins"] = {"checkpoint_sha256": ck_sha, "bpe_sha256": sha_file(bpe), "icefall_head": head, "SHA256SUMS_sha256": sha_file(sums_p), "validation_files_checked": len(need), "validation_files_bad": bad[:5]}
        R.add("A1.pins", pins_ok, json.dumps(summary["pins"]), kind="REAL")
        if not pins_ok: raise RuntimeError("a pin differs: stopping")
        sys.path.insert(0, cp3); from cp3_build import build_model
        model, params, diffs = build_model(icefall, use_ctc=True); sd = torch.load(ck, map_location="cpu", weights_only=True)["model"]; model.load_state_dict(sd, strict=True); del sd
        model.eval().to(device); model.unk_id = sp.piece_to_id("<unk>")
        for p in model.parameters(): p.requires_grad_(False)
        def weights_digest():
            h = hashlib.sha256()
            for k, v in sorted(model.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
            return h.hexdigest()
        w0 = weights_digest(); summary["model"] = {"parameters": sum(p.numel() for p in model.parameters()), "weights_sha256_before": w0}
        from beam_search import greedy_search_batch, modified_beam_search
        extractor = Fbank(FbankConfig(num_mel_bins=80)); timing["load"] = round(time.time() - t, 1); save_summary()
        # ---------------------------------------------------------------- validation features
        t = time.time(); rows = [json.loads(l) for l in open(os.path.join(data, "validation_manifest.jsonl"), encoding="utf-8")]
        if P.get("limit"): rows = sorted(rows, key=lambda r: r["sample_id"])[:P["limit"]]
        feats, zips = {}, {}
        for r in rows:
            z = zips.get(r["shard"]) or zips.setdefault(r["shard"], zipfile.ZipFile(os.path.join(data, r["shard"] + ".flacshard")))
            b = z.read(r["member"])
            if hashlib.sha256(b).hexdigest() != r["flac_sha256"]: raise RuntimeError("member hash differs: " + r["sample_id"])
            import io
            x, sr = sf.read(io.BytesIO(b), dtype="float32"); assert sr == 16000 and len(x) == r["num_samples"]
            feats[r["sample_id"]] = torch.from_numpy(np.array(extractor.extract(x, sr), dtype=np.float32))
        ref = {r["sample_id"]: r["text"].split() for r in rows}; nsamp = {r["sample_id"]: r["num_samples"] for r in rows}; audio_s = sum(nsamp.values()) / 16000
        timing["features_validation"] = round(time.time() - t, 1); summary["validation"] = {"utterances": len(rows), "audio_seconds": round(audio_s, 1)}; save_summary()

        def decode(batch_ids, F, method):
            x = torch.nn.utils.rnn.pad_sequence([F[i] for i in batch_ids], batch_first=True, padding_value=LOG_EPS).to(device)
            lens = torch.tensor([F[i].shape[0] for i in batch_ids], dtype=torch.int64, device=device)
            with torch.no_grad():
                eo, el = model.forward_encoder(x, lens)
                hy = greedy_search_batch(model=model, encoder_out=eo, encoder_out_lens=el) if method == "greedy" else modified_beam_search(model=model, encoder_out=eo, encoder_out_lens=el, beam=4)
            return [[int(v) for v in h] for h in hy]

        def run_phase(name, ids_samples, F, method, guard_refs=None):
            t0 = time.time(); batches = make_batches(ids_samples, P["max_batch_frames"]); hyps = {}
            if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
            for bi, b in enumerate(batches):
                if left() < 0: raise TimeoutError("stage deadline reached during %s" % name)
                for i, h in zip(b, decode(b, F, method)):
                    if i in hyps: raise RuntimeError("utterance decoded twice: " + i)
                    hyps[i] = h
                if bi == 0 and guard_refs is not None:
                    texts = [sp.decode(hyps[i]).split() for i in b]; empty = sum(not v for v in texts); wer = sum(word_errors(guard_refs[i], v) for i, v in zip(b, texts)) / max(1, sum(len(guard_refs[i]) for i in b))
                    summary["abort_guard"] = {"utterances": len(b), "empty": empty, "first_batch_wer": round(wer, 4)}; save_summary(); print("abort guard:", summary["abort_guard"], flush=True)
                    if (empty > len(b) / 2 or wer > 0.90) and not P.get("rehearsal_skip_guard"): raise RuntimeError("ABORT GUARD: the pipeline looks broken (empty %d/%d, WER %.3f)" % (empty, len(b), wer))
            wall = time.time() - t0
            jl("hyps_%s.jsonl" % name, [{"id": i, "tokens": hyps[i], "text": sp.decode(hyps[i])} for i in sorted(hyps)])
            sec = sum(n for _, n in ids_samples) / 16000
            summary["phases"][name] = {"status": "COMPLETE", "method": method, "utterances": len(hyps), "batches": len(batches), "wall_seconds": round(wall, 2), "audio_seconds": round(sec, 1), "rtf": round(wall / sec, 5),
                                       "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None}
            timing[name] = round(wall, 1); save_summary(); print("[phase]", name, summary["phases"][name], flush=True)
            return hyps, batches

        def determinism(name, hyps, batches, F, method, minimum):
            t0 = time.time(); n = diff = 0
            for b in batches:
                if n >= minimum: break
                for i, h in zip(b, decode(b, F, method)): n += 1; diff += h != hyps[i]
            summary.setdefault("determinism", {})[name] = {"utterances_redecoded": n, "different": diff}; timing["determinism_" + name] = round(time.time() - t0, 1); save_summary()
            return n >= min(minimum, len(hyps)) and diff == 0

        items = [(r["sample_id"], r["num_samples"]) for r in rows]
        g, gb = run_phase("val_greedy", items, feats, "greedy", guard_refs=ref)
        R.add("A2.greedy_every_validation_utterance_once", set(g) == set(ref) and len(g) == (P.get("limit") or PINS["VALIDATION_COUNT"]), "%d decoded" % len(g), kind="REAL")
        R.add("A3.greedy_determinism", determinism("val_greedy", g, gb, feats, "greedy", P["determinism_min"]), json.dumps(summary["determinism"]["val_greedy"]), kind="REAL")
        # batch-composition sensitivity (diagnostic only): single-utterance batches
        probe = sorted(g, key=lambda s: hashlib.sha256(s.encode()).hexdigest())[:20]
        summary["batch_size_one_agreement_diagnostic"] = {"utterances": len(probe), "identical": sum(decode([i], feats, "greedy")[0] == g[i] for i in probe)}; save_summary()
        try:
            if left() < P["min_seconds_left_for_beam"]: raise TimeoutError("not enough time left for beam search")
            b4, bb = run_phase("val_beam4", items, feats, "beam4")
            R.add("A2b.beam_every_validation_utterance_once", set(b4) == set(ref), "%d decoded" % len(b4), kind="REAL")
            R.add("A3b.beam_determinism", determinism("val_beam4", b4, bb, feats, "beam4", P["determinism_min_beam"]), json.dumps(summary["determinism"]["val_beam4"]), kind="REAL")
        except TimeoutError as e:
            summary["phases"]["val_beam4"] = {"status": "NOT_EXECUTED", "reason": str(e)}; save_summary(); R.add("A2b.beam_every_validation_utterance_once", None, "NOT_EXECUTED: %s" % e, hard=False, kind="REAL")
        # ---------------------------------------------------------------- FLEURS vi_vn dev (conditional; never used to select anything)
        try:
            if not P.get("fleurs"): raise LookupError("disabled")
            if left() < P["min_seconds_left_for_fleurs"]: raise TimeoutError("not enough time left for FLEURS")
            t = time.time(); fp = {n: hf_hub_download("google/fleurs", n, repo_type="dataset", revision=PINS["FLEURS_REVISION"], local_dir=os.path.join(work, "fleurs")) for n in ("data/vi_vn/dev.tsv", "data/vi_vn/audio/dev.tar.gz")}
            ok = git_blob_sha1(fp["data/vi_vn/dev.tsv"]) == PINS["FLEURS_TSV_GIT_SHA1"] and sha_file(fp["data/vi_vn/audio/dev.tar.gz"]) == PINS["FLEURS_TAR_SHA256"]
            if not ok: raise LookupError("FLEURS file hashes differ from the pins")
            xdir = os.path.join(work, "fleurs", "x"); os.makedirs(xdir, exist_ok=True); wavs = {}
            with tarfile.open(fp["data/vi_vn/audio/dev.tar.gz"]) as tf:
                for m in tf:
                    if not m.isfile() or not m.name.endswith(".wav"): continue
                    base = os.path.basename(m.name); dst = os.path.join(xdir, base)
                    with open(dst, "wb") as f: shutil.copyfileobj(tf.extractfile(m), f)
                    wavs[base] = dst
            meta = []
            for line in open(fp["data/vi_vn/dev.tsv"], encoding="utf-8"):
                c = line.rstrip("\n").split("\t")
                if len(c) >= 4 and c[1] in wavs: meta.append({"sentence_id": c[0], "file": c[1], "raw_transcription": c[2], "transcription": c[3], "gender": c[-1]})
            tr_rows = [json.loads(l) for l in open(os.path.join(data, "train_manifest.jsonl"), encoding="utf-8")]
            from prep_v2 import textnorm
            ncfg = json.load(open(os.path.join(assets, "normalize_cfg.json"))); train_pcm = {r["pcm16_sha256"] for r in tr_rows}; train_text = {r["text"] for r in tr_rows}
            ff, items_f, refs_f, excluded = {}, [], [], []
            for m in meta:
                x16, sr = sf.read(wavs[m["file"]], dtype="int16"); x32, _ = sf.read(wavs[m["file"]], dtype="float32")
                if sr != 16000 or x32.ndim != 1: raise LookupError("FLEURS audio is not 16 kHz mono")
                uid = m["file"][:-4]; pcm = hashlib.sha256(np.ascontiguousarray(x16, dtype="<i2").tobytes()).hexdigest(); nt = textnorm.normalize(m["transcription"], ncfg)["normalized_text"]
                row = {"id": uid, **m, "num_samples": int(len(x32)), "file_sha256": sha_file(wavs[m["file"]]), "pcm16_sha256": pcm, "overlap_train_pcm": pcm in train_pcm, "overlap_train_text": nt in train_text}
                refs_f.append(row)
                if row["overlap_train_pcm"] or row["overlap_train_text"]: excluded.append(uid); continue
                if uid in ff: raise LookupError("duplicate FLEURS id")
                ff[uid] = torch.from_numpy(np.array(extractor.extract(x32, sr), dtype=np.float32)); items_f.append((uid, int(len(x32))))
            jl("fleurs_vi_dev_refs.jsonl", refs_f)
            summary["fleurs"] = {"status": "ELIGIBLE", "tsv_rows_with_audio": len(meta), "excluded_train_overlap": len(excluded), "evaluated": len(items_f), "wav_files_in_tar": len(wavs)}; timing["fleurs_prepare"] = round(time.time() - t, 1); save_summary()
            fg, fgb = run_phase("fleurs_greedy", items_f, ff, "greedy"); R.add("A3c.fleurs_greedy_determinism", determinism("fleurs_greedy", fg, fgb, ff, "greedy", 50), json.dumps(summary["determinism"]["fleurs_greedy"]), kind="REAL")
            if left() < P["min_seconds_left_for_fleurs_beam"]: raise TimeoutError("not enough time left for FLEURS beam")
            fb, fbb = run_phase("fleurs_beam4", items_f, ff, "beam4"); R.add("A3d.fleurs_beam_determinism", determinism("fleurs_beam4", fb, fbb, ff, "beam4", 30), json.dumps(summary["determinism"]["fleurs_beam4"]), kind="REAL")
        except (TimeoutError, LookupError, OSError) as e:
            summary.setdefault("fleurs_not_completed", "%s: %s" % (type(e).__name__, str(e)[:300])); save_summary(); R.add("F0.fleurs_completed", None, str(e)[:300], hard=False, kind="REAL")
        w1 = weights_digest(); summary["model"]["weights_sha256_after"] = w1; save_summary()
        R.add("A5.weights_unchanged_and_no_gradients", w0 == w1 and all(p.grad is None for p in model.parameters()), "weights digest identical: %s" % (w0 == w1), kind="REAL")
        shutil.rmtree(os.path.join(work, "fleurs", "x"), ignore_errors=True)
        save_summary()
    except BaseException as e:
        import traceback; R.add("X.stage_exception", False, "EXCEPTION %s: %s | %s" % (type(e).__name__, str(e)[:400], traceback.format_exc()[-900:]), kind="REAL")
        try: save_summary()
        except Exception: pass
    R.finalize()

if __name__ == "__main__":
    main()
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0)               # report and hypotheses are on disk; skip library teardown
