"""Stage `g14_verify` (G1.4 cross-session reuse): a NEW CPU session mounts the private dataset, verifies it byte for byte against SHA256SUMS, reuses it with the native loader on a bounded subset, and runs a CPU k2 / RNN-T
forward-loss smoke test with the pinned base model. NO optimizer, NO backward, NO decoding, NO accuracy number; loss values are not reported.
usage: g14_stage_verify.py OUT.json EXEC_ID WORKDIR SRC_DIR DATASET_DIR RIGHTS_JSON VERIFY_JSON GATES_JSON PINS_JSON ASSETS_DIR ICEFALL_DIR CP3_SCRIPTS_DIR"""
import collections, hashlib, json, os, shutil, sys, time

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def main():
    out, exec_id, work, src_dir, data, rights_json, cfg_json, gates_json, pins_json, assets, icefall, cp3 = sys.argv[1:13]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, src_dir)
    from g12_common import Report
    from prep_v2 import rights_gate as RG
    R = Report("g14_verify", exec_id, "REAL_AUDIO_PILOT", out); rep_dir = os.path.dirname(out); T0 = time.time(); res = {}
    try:
        RG.require_cleared(json.loads(rights_json), "G1.4 reuse verification")
        from g14 import loader as L, core as C
        P = json.loads(cfg_json); G = json.loads(gates_json); PINS = json.loads(pins_json); os.makedirs(work, exist_ok=True)
        R.add("X0.gates_open", all(G.values()), json.dumps(G), kind="REAL")
        # ---- byte-for-byte integrity of the mounted dataset
        t = time.time(); sums_path = os.path.join(data, "SHA256SUMS"); want = {l.split("  ", 1)[1].strip(): l.split("  ", 1)[0] for l in open(sums_path) if l.strip()}
        have = sorted(os.path.relpath(os.path.join(r, f), data) for r, _, fs in os.walk(data) for f in fs); listed = sorted(list(want) + ["SHA256SUMS"])
        wrong = [n for n in want if n not in have or sha_file(os.path.join(data, n)) != want[n]]; sums_sha = sha_file(sums_path)
        res["mount"] = {"dir": data, "files_present": len(have), "files_listed": len(listed), "missing": sorted(set(listed) - set(have))[:10], "extra": sorted(set(have) - set(listed))[:10], "changed": wrong[:10], "SHA256SUMS_sha256": sums_sha, "bytes": sum(os.path.getsize(os.path.join(data, n)) for n in have), "hash_seconds": round(time.time() - t, 1)}
        R.add("X2.mounted_dataset_equals_SHA256SUMS", have == listed and not wrong and sums_sha == PINS["EXPORT_SUMS_SHA256"], json.dumps({k: res["mount"][k] for k in ("files_present", "files_listed", "missing", "extra", "changed")}), kind="REAL")
        if have != listed or wrong: raise RuntimeError("mounted dataset differs from SHA256SUMS: stopping")
        # ---- reuse with the native loader on a bounded subset (first train and first validation shard in seeded order)
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=os.path.join(assets, "tokenizer", "bpe.model")); assert sha_file(os.path.join(assets, "tokenizer", "bpe.model")) == PINS["BPE_SHA256"]
        man = {g: [json.loads(l) for l in open(os.path.join(data, "%s_manifest.jsonl" % g), encoding="utf-8")] for g in ("train", "validation")}
        view = L.make_view(data, os.path.join(work, "view")); loaders = {}; subset = {}
        for g in ("train", "validation"):
            first = L.order_of({r["shard"] for r in man[g]}, P["seed"])[:P["shards_per_split"]]; subset[g] = [r for r in man[g] if r["shard"] in first]
            for w in (0, 2): loaders["%s_workers%d" % (g, w)] = L.epoch(view, subset[g], os.path.join(work, "cache"), P["cache_bytes"], w, P["loader_max_duration"], P["seed"], sp, extract_check=True)
        res["loader"] = loaders; res["manifest_counts"] = {g: len(v) for g, v in man.items()}
        R.add("X3.reuse_loader_workers_0_and_2", all(v["pcm_hash_mismatch"] == 0 and v["coverage_each_sample_once"] for v in loaders.values()), json.dumps({k: [v["cuts"], v["expected"], v["pcm_hash_mismatch"]] for k, v in loaders.items()}), kind="REAL")
        R.add("C1.native_lhotse_cutsets", all(v["num_samples_mismatch"] == 0 and v["cuts"] == v["expected"] for v in loaders.values()), "", kind="REAL")
        R.add("C2.sampler_covers_each_cut_once", all(v["coverage_each_sample_once"] for v in loaders.values()), "", kind="REAL")
        R.add("C3.fbank_finite_and_consistent", all(v["nonfinite_batches"] == 0 and v["frame_mismatch"] == 0 for v in loaders.values()), "", kind="REAL")
        R.add("C4.targets_valid_and_not_longer_than_encoder_output", all(v["bad_token_ids"] == 0 and v["target_longer_than_encoder"] == 0 for v in loaders.values()), "", kind="REAL")
        det = L.determinism_and_resume(man["train"], P["loader_max_duration"], P["seed"]); res["determinism"] = det
        R.add("C5.deterministic_and_resumable_sampler", det["same_seed_identical"] and det["resume_identical"] and det["coverage_each_sample_once"], json.dumps(det), kind="REAL")
        inval = L.invalid_samples(os.path.join(work, "invalid")); res["invalid_samples"] = inval; R.add("C6.invalid_samples_raise", all(inval.values()), json.dumps(inval), kind="REAL")
        # ---- C7 (not a hard gate): k2 RaggedTensor + CPU forward / pruned RNN-T loss with the pinned base model
        smoke = {"status": "NOT_VERIFIED", "device": "cpu", "note": "no optimizer, no backward, no decoding; loss values are not reported"}
        try:
            t = time.time(); import torch, k2, soundfile as sf
            from lhotse import Fbank, FbankConfig
            from huggingface_hub import hf_hub_download
            assert not torch.cuda.is_available(), "a GPU is visible: this stage is CPU only"
            ck = hf_hub_download(PINS["MODEL_REPO"], "model.pt", revision=PINS["MODEL_REVISION"], local_dir=os.path.join(work, "model")); smoke["checkpoint_sha256"] = sha_file(ck); assert smoke["checkpoint_sha256"] == PINS["MODEL_SHA256"], "checkpoint hash differs from the pin"
            sys.path.insert(0, cp3); from cp3_build import build_model
            model, params, diffs = build_model(icefall, use_ctc=True); sd = torch.load(ck, map_location="cpu", weights_only=True)["model"]; model.load_state_dict(sd, strict=True); model.eval()
            for p in model.parameters(): p.requires_grad_(False)
            smoke["parameters"] = sum(p.numel() for p in model.parameters()); ex = Fbank(FbankConfig(num_mel_bins=80)); batches = []
            rows = sorted(subset["train"], key=lambda r: C.sha_text(r["sample_id"]))[:P["smoke_batches"] * P["smoke_batch_size"]]
            cache = os.path.join(work, "cache_smoke"); from prep_v2 import flac_shards as F
            sc = F.ShardCache(view, cache, P["cache_bytes"])
            for bi in range(P["smoke_batches"]):
                part = rows[bi * P["smoke_batch_size"]:(bi + 1) * P["smoke_batch_size"]]
                if not part: break
                feats, ys = [], []
                for r in sorted(part, key=lambda r: -r["num_samples"]):
                    x, _ = sf.read(os.path.join(sc.acquire(r["shard"]), r["sample_id"] + ".flac"), dtype="float32"); feats.append(torch.from_numpy(ex.extract(x, 16000).copy())); ys.append(sp.encode(r["text"], out_type=int))
                lens = torch.tensor([f.shape[0] for f in feats], dtype=torch.int64); x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True, padding_value=-23.025850929940457)
                y = k2.RaggedTensor(ys); y_lens = torch.tensor([len(v) for v in ys], dtype=torch.int64)
                with torch.no_grad():
                    eo, el = model.forward_encoder(x, lens); simple, pruned = model.forward_transducer(eo, el, y, y_lens, prune_range=5, am_scale=0.0, lm_scale=0.25)
                batches.append({"utterances": len(part), "feature_frames": lens.tolist(), "encoder_lens": el.tolist(), "predicted_encoder_lens": [C.encoder_frames(r["num_samples"]) for r in sorted(part, key=lambda r: -r["num_samples"])], "target_lens": y_lens.tolist(),
                                "ragged_num_axes": y.num_axes, "encoder_finite": bool(torch.isfinite(eo).all()), "simple_loss_finite": bool(torch.isfinite(simple).all()), "pruned_loss_finite": bool(torch.isfinite(pruned).all()), "u_le_t": bool((y_lens <= el).all())})
            sc.clear(); smoke["batches"] = batches; smoke["seconds"] = round(time.time() - t, 1); smoke["k2_version"] = getattr(k2, "__version__", None)
            smoke["status"] = "VERIFIED" if batches and all(b["encoder_finite"] and b["simple_loss_finite"] and b["pruned_loss_finite"] and b["u_le_t"] for b in batches) else "FAILED"
            smoke["encoder_length_formula_matches"] = all(b["encoder_lens"] == b["predicted_encoder_lens"] for b in batches)
        except Exception as e:
            import traceback; smoke["error"] = "%s: %s" % (type(e).__name__, str(e)[:600]); smoke["traceback_tail"] = traceback.format_exc()[-1500:]
        res["k2_cpu_smoke"] = smoke
        R.add("C7.k2_ragged_and_cpu_forward_loss", True if smoke["status"] == "VERIFIED" else None, json.dumps({k: smoke.get(k) for k in ("status", "error", "encoder_length_formula_matches")}), hard=False, kind="REAL")
        res["stage_seconds"] = round(time.time() - T0, 1)
        shutil.rmtree(os.path.join(work, "cache"), ignore_errors=True); shutil.rmtree(os.path.join(work, "cache_smoke"), ignore_errors=True)
        leftovers = [os.path.join(r, f) for r, _, fs in os.walk(work) for f in fs if f.endswith(".flac")]; res["audio_left_in_workdir"] = len(leftovers)
        with open(os.path.join(rep_dir, "g14_verify_summary.json"), "w") as f: json.dump(res, f, indent=1, sort_keys=True)
    except BaseException as e:
        import traceback; R.add("X.stage_exception", False, "EXCEPTION %s: %s | %s" % (type(e).__name__, str(e)[:400], traceback.format_exc()[-900:]), kind="REAL")
    R.finalize()

if __name__ == "__main__": main()
