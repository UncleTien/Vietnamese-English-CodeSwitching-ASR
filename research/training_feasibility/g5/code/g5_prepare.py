#!/usr/bin/env python3
"""G5.2 data preparation under the frozen protocol g5_protocol_v1. Private local storage only; no upload; no model is run here.
usage (isolated env): g5_prepare.py internal      materialise the internal_test members (same Materializer, QA and PCM16 conversion as pool A)
                      g5_prepare.py fleurs        download and verify FLEURS vi_vn TEST
                      g5_prepare.py build         integrity checks, duplicate checks against pool A, frozen exclusions, evaluation manifests"""
import collections, csv, glob, gzip, hashlib, io, json, logging, os, sys, tarfile, time, urllib.request, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); G5 = os.path.dirname(HERE); TF = os.path.dirname(G5); REPO = os.path.dirname(os.path.dirname(TF))
for p in ("audio_pipeline/src", "audio_pipeline/g14_src"): sys.path.insert(0, os.path.join(REPO, p))
PROTO = json.load(open(os.path.join(REPO, "audio_pipeline/config/g5_protocol_v1.json")))
PRIV = os.path.join(REPO, "audio_pipeline/outputs/g5_test_data"); INT = os.path.join(PRIV, "internal_test"); FL = os.path.join(PRIV, "fleurs_test"); POOL = os.path.join(PRIV, "pool_a_reference")
RES = os.path.join(G5, "results")
REPO_ID = "nhatminh/code_switch_OM"; PIN = "21beffb18c4974550a4bec66adb59c516cad1947"
RIGHTS = {"dataset": {"license_status": "LICENSE_RESOLVED_WRITTEN_PERMISSION", "real_audio_execution_approved_by_user": True, "approved_dataset_revision": PIN}}   # g0 USER_ATTESTATION + G5 authorization (g5_authorization_2026-11-29.md)
jl = lambda p: [json.loads(l) for l in (gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8"))]
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def canon16(x):
    """amendment AM1-2: canonical PCM16 from a float32 read (exact for PCM16 files)."""
    import numpy as np
    return np.clip(np.rint(np.asarray(x, dtype=np.float64) * 32768.0), -32768, 32767).astype("<i2")

def jdump(p, o): json.dump(o, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False, sort_keys=True)

def members():
    p = os.path.join(REPO, PROTO["internal_test"]["membership"].split(" (")[0]); assert sha_file(p) == PROTO["internal_test"]["membership_file_sha256"]      # the frozen field is "<path> (<note>)"
    ids = [r["sample_id"] for r in jl(p)]; assert len(ids) == len(set(ids)) == 4617, len(ids)
    M = {r["sample_id"]: r for r in jl(os.path.join(REPO, "audio_pipeline/outputs/prep_v2_run1/stages/manifest/master_manifest.jsonl.gz"))}
    assert all(M[i]["split"] == "internal_test" for i in ids); return ids, M

def internal():
    from prep_v2 import hf_meta as H, shards as SH
    from prep_v2.materialize import Materializer
    from prep_v2.rights_gate import require_cleared
    require_cleared(RIGHTS, "G5 internal_test materialisation"); logging.basicConfig(level=logging.WARNING)
    ids, M = members(); recs = sorted((M[i] for i in ids), key=lambda r: r["sample_id"]); allrows = list(M.values())
    layout = list(csv.DictReader(open(os.path.join(TF, "reports/g13_hfmeta/full_51/row_group_table.csv"))))
    expected = {(t["unit"], int(t["row_group"])): (int(t["rows"]), int(t["audio_bytes"])) for t in layout}
    units = sorted({t["unit"] for t in layout})
    src = H.RangeParquetSource(units, lambda u: H.HttpRangeSource(H.hf_url(REPO_ID, PIN, u), timeout=180), rights=RIGHTS, max_rowgroup_audio_bytes=64 * 2 ** 20)
    t0 = time.time(); snap = sorted(({"id": r["original_sample_id"], "_row_idx": int(r["source_row_locator"].split("#")[1])} for r in allrows), key=lambda r: r["_row_idx"])
    mp = SH.validate_shard_mapping(units, src.read_ids, snap); assert mp["verified"], ("shard mapping not verified", mp.get("n_issues"))
    drift = [(u, g) for u in units for g, (n, b) in enumerate(zip(src.report(u)["rows_per_row_group"], src.report(u)["audio_bytes_per_row_group"])) if expected.get((u, g)) != (n, b)]
    assert not drift, ("row-group layout differs from the recorded evidence: stop", drift[:3])
    print("mapping and layout verified in %.0fs" % (time.time() - t0), flush=True)
    mapping = {oid: u for oid, (u, i) in mp["mapping"].items()}
    acfg = dict(json.load(open(os.path.join(REPO, "audio_pipeline/config/prep_v2.json")))["audio"]); acfg["min_free_gb"] = 8.0
    os.makedirs(INT, exist_ok=True)
    m = Materializer(recs, src, os.path.join(INT, "wav"), acfg, mapping=mapping, rights=RIGHTS)
    summ = m.run(); led = m.ledger.state
    st = collections.Counter(v["status"] for v in led.values())
    jdump(os.path.join(INT, "materialisation_summary.json"), {"records": len(recs), "ledger_status": dict(st), "unit_errors": summ.get("unit_errors"), "audio_bytes_fetched": src.audio_bytes_fetched, "seconds": round(time.time() - t0, 1)})
    with open(os.path.join(INT, "ledger.jsonl"), "w", encoding="utf-8") as f:
        for k in sorted(led): f.write(json.dumps(led[k], sort_keys=True, ensure_ascii=False) + "\n")
    print("INTERNAL_DONE", dict(st), "bytes", src.audio_bytes_fetched, "seconds", round(time.time() - t0), flush=True)

def fleurs():
    rev = PROTO["fleurs_test"]["revision"]; os.makedirs(FL, exist_ok=True)
    for rel in ("data/vi_vn/test.tsv", "data/vi_vn/audio/test.tar.gz"):
        dst = os.path.join(FL, os.path.basename(rel))
        if not os.path.isfile(dst):
            with urllib.request.urlopen("https://huggingface.co/datasets/google/fleurs/resolve/%s/%s" % (rev, rel), timeout=300) as r, open(dst + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b)
            os.replace(dst + ".part", dst)
    d = open(os.path.join(FL, "test.tsv"), "rb").read()
    assert hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest() == PROTO["fleurs_test"]["files"]["data/vi_vn/test.tsv"]["git_blob_sha1"], "test.tsv differs from the pin"
    assert sha_file(os.path.join(FL, "test.tar.gz")) == PROTO["fleurs_test"]["files"]["data/vi_vn/audio/test.tar.gz"]["sha256"], "test.tar.gz differs from the pin"
    print("FLEURS_DONE verified", flush=True)

# ------------------------------------------------------------------ checks, exclusions, manifests
def _fp(args):
    from g14 import fingerprint as F
    import soundfile as sf
    key, kind, ref = args
    if kind == "wav": x, sr = sf.read(ref, dtype="int16")
    else:
        z, member = ref; x, sr = sf.read(io.BytesIO(zipfile.ZipFile(z).read(member)), dtype="int16")
    return key, F.fingerprint(x, sr)

def build():
    from concurrent.futures import ProcessPoolExecutor
    import numpy as np, soundfile as sf, sentencepiece as spm
    from prep_v2 import audio_policy as AP, textnorm
    from g14 import fingerprint as F, core as C
    ids, M = members(); led = {r["sample_id"]: r for r in jl(os.path.join(INT, "ledger.jsonl"))}; assert set(led) == set(ids)
    acfg = dict(json.load(open(os.path.join(REPO, "audio_pipeline/config/prep_v2.json")))["audio"]); ncfg = json.load(open(os.path.join(REPO, "audio_pipeline/config/prep_v2.json")))["stages"]["normalize"]
    sp = spm.SentencePieceProcessor(model_file=os.path.join(REPO, "research/dataset_v2/outputs/tokenizer_artifacts/bpe.model")); unk = sp.piece_to_id("<unk>")
    E = sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g14-materialize-run2/extracted_*")))[-1]
    pool_led = {r["sample_id"]: r for r in jl(os.path.join(E, "audio_provenance/ledger.jsonl"))}
    pool_split = dict(l.strip().split(",") for l in list(open(os.path.join(TF, "g14/representativeness/pool_A_ids.csv")))[1:])
    # ---- reference audio of pool A (own private dataset), hash-checked
    sums = {l.split("  ", 1)[1].strip(): l.split("  ", 1)[0] for l in open(os.path.join(E, "export_SHA256SUMS.txt")) if l.strip()}
    shards = sorted(n for n in sums if n.endswith(".flacshard") and n.startswith(("train_", "validation_"))); bad = [n for n in shards if not os.path.isfile(os.path.join(POOL, n)) or sha_file(os.path.join(POOL, n)) != sums[n]]
    assert shards and not bad, ("pool A reference shards missing or differ", bad[:5])
    pool_rows = [r for s in ("train", "validation") for r in jl(os.path.join(POOL, s + "_manifest.jsonl"))]
    assert sum(r["sample_id"] in pool_split for r in pool_rows) == len(pool_rows)
    # ---- separation
    sep = {}
    for key in ("sample_id", "original_sample_id", "youtube_id", "channel_id", "group_id"):
        test = {M[i].get(key) for i in ids if M[i].get(key)}
        for sp_ in ("train", "validation"):
            other = {M[s].get(key) for s, v in pool_split.items() if v == sp_ and s in M and M[s].get(key)}
            sep["%s_overlap_with_pool_%s" % (key, sp_)] = len(test & other)
    full = {sp_: {M[s]["normalized_text"] for s, v in pool_split.items() if v == sp_ and s in M} for sp_ in ("train", "validation")}
    sep["utterances_whose_normalised_text_equals_a_pool_train_text"] = sum(M[i]["normalized_text"] in full["train"] for i in ids)
    sep["utterances_whose_normalised_text_equals_a_pool_validation_text"] = sum(M[i]["normalized_text"] in full["validation"] for i in ids)
    allsplit = collections.defaultdict(set)
    for r in M.values():
        for key in ("youtube_id", "channel_id", "group_id"):
            if r.get(key): allsplit[(key, r[key])].add(r["split"])
    sep["groups_channels_videos_spanning_internal_test_and_another_split_in_the_full_manifest"] = sum(1 for k, v in allsplit.items() if "internal_test" in v and len(v) > 1)
    # ---- per-clip frozen exclusions
    why = {i: [] for i in ids}; wav = {i: os.path.join(INT, "wav", led[i]["wav_rel"]) for i in ids if led[i].get("wav_rel")}
    effects = {i: AP.classify(led[i], acfg) for i in ids}
    train_pcm = {r["pcm_sha256"]: s for s, r in pool_led.items() if s in pool_split and r.get("pcm_sha256")}
    for i in ids:
        r = M[i]; l = led[i]
        if l["status"] not in ("VALID", "WARNING"): why[i].append("AUDIO_FAILED"); continue
        if effects[i]["effect"] != "OK": why[i] += effects[i]["reasons"] or ["AUDIO_POLICY_" + effects[i]["effect"]]
        t = r["normalized_text"]
        if not (r.get("raw_text") or "").strip() or not t.strip(): why[i].append("TRANSCRIPT_EMPTY")
        elif any(ch.isdigit() or ch.islower() or (not ch.isalpha() and not ch.isspace()) for ch in t): why[i].append("TRANSCRIPT_ALPHABET")
        toks = sp.encode(t)
        if unk in toks: why[i].append("TRANSCRIPT_UNK")
        if len(toks) > C.encoder_frames(round(l["duration_sec"] * 16000)): why[i].append("TARGET_LONGER_THAN_ENCODER_OUTPUT")
        if l.get("pcm_sha256") in train_pcm: why[i].append("EXACT_AUDIO_DUPLICATE_OF_POOL_A")
    # ---- near duplicates: test against pool A (train + validation)
    tasks = [("T|" + i, "wav", wav[i]) for i in sorted(wav) if led[i]["status"] in ("VALID", "WARNING")]
    tasks += [("P|" + r["sample_id"], "zip", (os.path.join(POOL, r["shard"] + ".flacshard"), r["member"])) for r in pool_rows]
    t = time.time()
    with ProcessPoolExecutor(max_workers=3) as ex: fps = dict(ex.map(_fp, tasks, chunksize=32))
    print("fingerprints", len(fps), round(time.time() - t), "s", flush=True)
    matches, mstats = F.find_matches(fps)
    cross = [(a, b) if a.startswith("T|") else (b, a) for a, b in ((m["a"], m["b"]) for m in matches) if a[:2] != b[:2]]
    near = collections.defaultdict(list)
    for tkey, pkey in cross: near[tkey[2:]].append((pkey[2:], pool_split[pkey[2:]]))
    for i, v in near.items(): why[i].append("NEAR_DUPLICATE_OF_POOL_A")
    # detector self-check on this data: controlled perturbations of 200 test clips
    sample = sorted((i for i in wav if not why[i]), key=C.sha_text)[:200]; orig = {i: sf.read(wav[i], dtype="int16")[0] for i in sample}; pert = {}
    for name in ("gain_-6dB", "noise_snr_20dB", "leading_crop_1s", "roundtrip_8kHz"):
        mix = {"O|" + i: fps["T|" + i] for i in sample}
        for n, i in enumerate(sample): mix["P|" + i] = F.fingerprint(F.perturbations(orig[i], seed=n)[name])
        got = {(m["a"], m["b"]) for m in F.find_matches(mix)[0]}; el = [i for i in sample if len(mix["P|" + i][0]) >= F.BLOCK]
        pert[name] = {"eligible": len(el), "detected": sum(("O|" + i, "P|" + i) in got or ("P|" + i, "O|" + i) in got for i in el)}
    primary = sorted(i for i in ids if not why[i]); sensitivity = sorted(i for i in ids if led[i]["status"] in ("VALID", "WARNING") and not any(w in ("TRANSCRIPT_EMPTY", "TRANSCRIPT_UNK", "TRANSCRIPT_ALPHABET") for w in why[i]))
    os.makedirs(os.path.join(PRIV, "eval"), exist_ok=True)
    with open(os.path.join(PRIV, "eval", "internal_test.jsonl"), "w", encoding="utf-8") as f:
        for i in sensitivity:
            r = M[i]; f.write(json.dumps({"sample_id": i, "wav": os.path.relpath(wav[i], PRIV), "num_samples": int(round(led[i]["duration_sec"] * 16000)), "pcm_sha256": led[i]["pcm_sha256"], "primary": i in set(primary),
                                          "normalized_text": r["normalized_text"], "normalized_target_words": r["normalized_target_words"], "channel_id": r["channel_id"], "group_id": r["group_id"], "youtube_id": r["youtube_id"], "label_source": r["label_source"],
                                          "versions": {k: r.get(k) for k in ("text_v5", "text_youtube", "text_gemini")}}, ensure_ascii=False, sort_keys=True) + "\n")
    pri = set(primary)
    report = {"membership": len(ids), "materialised": sum(led[i]["status"] in ("VALID", "WARNING") for i in ids), "primary": len(primary), "sensitivity": len(sensitivity),
              "excluded": len(ids) - len(primary), "excluded_fraction": (len(ids) - len(primary)) / len(ids), "exclusion_reasons": dict(collections.Counter(w for v in why.values() for w in v)),
              "excluded_ids": {i: v for i, v in sorted(why.items()) if v}, "separation": sep,
              "near_duplicate": {"stats": mstats, "test_clips_matching_pool": len(near), "by_pool_split": dict(collections.Counter(s for v in near.values() for _, s in v)), "self_check_on_test_clips": pert,
                                 "limits": "no tolerance to speed/pitch change, re-recording or other takes; shared audio under about 3 s is not detectable; no match is not proof of no duplicate"},
              "hours_primary": round(sum(led[i]["duration_sec"] for i in primary) / 3600, 3), "channels_primary": len({M[i]["channel_id"] for i in primary}), "videos_primary": len({M[i]["youtube_id"] for i in primary}), "groups_primary": len({M[i]["group_id"] for i in primary}),
              "label_source_primary": dict(collections.Counter(M[i]["label_source"] for i in primary)), "human_reference_audit": "NOT_PERFORMED", "references": "machine-generated"}
    # ---- FLEURS test
    dev_refs = jl(os.path.join(sorted(glob.glob(os.path.join(TF, "reports/kaggle_runs/g2-baseline-run1/extracted_*")))[-1], "fleurs_vi_dev_refs.jsonl"))
    wavs = {}
    with tarfile.open(os.path.join(FL, "test.tar.gz")) as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".wav"): wavs[os.path.basename(m.name)] = tf.extractfile(m).read()
    train_texts = {M[s]["normalized_text"] for s, v in pool_split.items() if v == "train" and s in M}; train_hash = {pool_led[s]["pcm_sha256"] for s, v in pool_split.items() if v == "train" and s in pool_led}
    dev_sent = {r["sentence_id"] for r in dev_refs}; dev_hash, dev_float = set(), set(); dev_by_file = {r["file"]: r for r in dev_refs}; dev_train_overlap = dev_zero = 0
    devtar = os.path.join(os.environ["G4_SCRATCH"], "g3/port/fleurs/dev.tar.gz"); assert sha_file(devtar) == "8821a394c99069409b3ce7bb5cd14b10b709f2ee2fea16f42b4701e1cc9ef673"
    with tarfile.open(devtar) as tf:                                          # amendment AM1-4: correct dev hashes from the pinned dev archive
        for m_ in tf:
            n_ = os.path.basename(m_.name)
            if m_.isfile() and n_ in dev_by_file:
                d32, _ = sf.read(io.BytesIO(tf.extractfile(m_).read()), dtype="float32"); dh = hashlib.sha256(canon16(d32).tobytes()).hexdigest(); dev_hash.add(dh); dev_float.add(hashlib.sha256(np.ascontiguousarray(d32, dtype="<f4").tobytes()).hexdigest())
                dev_train_overlap += dh in train_hash; dev_zero += not np.any(d32)
    assert len(dev_by_file) == 361; rows = []; fl_ex = collections.Counter(); seen = set()
    os.makedirs(os.path.join(FL, "wav"), exist_ok=True); n_lines = 0
    for line in open(os.path.join(FL, "test.tsv"), encoding="utf-8"):
        c = line.rstrip("\n").split("\t")
        if len(c) < 4: continue
        n_lines += 1
        if c[1] not in wavs: fl_ex["audio_missing"] += 1; continue
        x32, sr = sf.read(io.BytesIO(wavs[c[1]]), dtype="float32"); assert sr == 16000 and x32.ndim == 1 and np.any(x32), c[1]
        x16 = canon16(x32); h = hashlib.sha256(x16.tobytes()).hexdigest(); fh = hashlib.sha256(np.ascontiguousarray(x32, dtype="<f4").tobytes()).hexdigest(); nt = " ".join(textnorm.normalize(c[3], ncfg)["normalized_text"].split())
        if h in train_hash or nt in train_texts: fl_ex["overlap_with_pool_train"] += 1; continue
        uid = c[1][:-4]; assert uid not in seen; seen.add(uid)
        p = os.path.join(FL, "wav", c[1]); open(p, "wb").write(wavs[c[1]])
        rows.append({"sample_id": uid, "wav": os.path.relpath(p, PRIV), "num_samples": int(len(x16)), "pcm_sha256": h, "sentence_id": c[0], "transcription": c[3], "gender": c[6] if len(c) > 6 else None, "sentence_id_in_dev": c[0] in dev_sent, "audio_in_dev": h in dev_hash, "float_audio_in_dev": fh in dev_float})
    with open(os.path.join(PRIV, "eval", "fleurs_test.jsonl"), "w", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda r: r["sample_id"]): f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    report["fleurs_test"] = {"tsv_rows": n_lines, "evaluated": len(rows), "excluded": dict(fl_ex), "distinct_sentence_ids": len({r["sentence_id"] for r in rows}), "utterances_with_sentence_id_shared_with_dev": sum(r["sentence_id_in_dev"] for r in rows),
                             "audio_hash_shared_with_dev": sum(r["audio_in_dev"] for r in rows), "exact_float_audio_shared_with_dev": sum(r["float_audio_in_dev"] for r in rows), "distinct_test_audio_hashes": len({r["pcm_sha256"] for r in rows}),
                             "dev_recheck": {"dev_clips": 361, "distinct_dev_audio_hashes": len(dev_hash), "dev_clips_equal_to_a_pool_train_clip": dev_train_overlap, "all_zero_dev_clips": dev_zero, "note": "correct computation; the G2/G3 check hashed all-zero arrays and was vacuous"}, "hours": round(sum(r["num_samples"] for r in rows) / 16000 / 3600, 3), "gender": dict(collections.Counter(r["gender"] for r in rows))}
    report["eval_manifest_sha256"] = {n: sha_file(os.path.join(PRIV, "eval", n)) for n in ("internal_test.jsonl", "fleurs_test.jsonl")}
    gate = {"membership_is_4617": len(ids) == 4617, "no_channel_video_group_overlap_with_pool_train": all(sep["%s_overlap_with_pool_train" % k] == 0 for k in ("sample_id", "youtube_id", "channel_id", "group_id")), "excluded_fraction_at_most_10pct": report["excluded_fraction"] <= 0.10}
    report["integrity_gate"] = dict(gate, passed=all(gate.values()))
    jdump(os.path.join(RES, "test_data_integrity.json"), report)
    print(json.dumps({k: v for k, v in report.items() if k != "excluded_ids"}, indent=1, ensure_ascii=False)); print("BUILD_DONE gate", "PASS" if report["integrity_gate"]["passed"] else "STOP")

if __name__ == "__main__":
    {"internal": internal, "fleurs": fleurs, "build": build}[sys.argv[1]]()
