"""Stage `recipe` (venv python, CPU only, synthetic waveforms): pinned-recipe facts + feature-frontend compatibility.
usage: g12_stage_recipe.py OUT.json EXEC_ID CRITERIA.json ICEFALL_DIR PREP_SRC_DIR"""
import hashlib, json, os, sys
out, exec_id, crit_p, ice, prep_src = sys.argv[1:6]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, prep_src)
from g12_common import Report
import numpy as np
C = json.load(open(crit_p)); R = Report("recipe", exec_id, "SYNTHETIC_PREFLIGHT", out)

def versions():
    import torch, lhotse, sentencepiece
    R.add("R1.torch", torch.__version__ == C["environment_pins"]["torch"], torch.__version__)
    R.add("R1.lhotse", lhotse.__version__ == C["environment_pins"]["lhotse"], lhotse.__version__)
    R.add("R1.sentencepiece", sentencepiece.__version__ == C["environment_pins"]["sentencepiece"], sentencepiece.__version__)
    import kaldifeat; R.add("R1.kaldifeat", kaldifeat.__version__ == C["environment_pins"]["kaldifeat"], kaldifeat.__version__)
    import k2; R.add("R1.k2_import", True, "k2 imports")
R.guard("R1.versions", versions)

def sources():
    for rel, want in C["icefall_source_sha256_at_pinned_commit"].items():
        p = os.path.join(ice, rel); ok = os.path.isfile(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == want
        R.add("R3.sha256." + rel, ok, "match" if ok else ("missing" if not os.path.isfile(p) else "sha256 differs from the pinned-commit copy read at design time"), kind="SOURCE")
    zf = open(os.path.join(ice, "egs/librispeech/ASR/zipformer/zipformer.py")).read(); sb = open(os.path.join(ice, "egs/librispeech/ASR/zipformer/subsampling.py")).read()
    R.add("R4.text.zipformer_lengths", "lengths = (x_lens + 1) // 2" in zf, "Zipformer2 output downsampling length rule present in source", kind="SOURCE")
    R.add("R4.text.conv2d_lengths", "x_lens = (x_lens - 7) // 2" in sb, "Conv2dSubsampling length rule present in source", kind="SOURCE")
    dm = open(os.path.join(ice, "egs/librispeech/ASR/tdnn_lstm_ctc/asr_datamodule.py")).read()
    R.add("R2.datamodule_fbank_call", "OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80)))" in dm, "recipe feature call", kind="SOURCE")
    R.add("R2.datamodule_sampler", "DynamicBucketingSampler" in dm and "buffer_size=self.args.num_buckets * 5000" in dm, "recipe sampler call", kind="SOURCE")
R.guard("R3.sources", sources)

def fbank_cfg():
    from lhotse import FbankConfig; from dataclasses import asdict
    cfg = asdict(FbankConfig(num_mel_bins=80)); exp = C["expected_fbank_config"]
    bad = {k: (cfg.get(k), v) for k, v in exp.items() if cfg.get(k) != v}
    R.add("R2.lhotse_FbankConfig_defaults", not bad, "all expected fields equal" if not bad else bad, kind="RUNTIME")
    R.extra["lhotse_fbank_config_runtime"] = cfg
R.guard("R2.fbank_cfg", fbank_cfg)

def subsampling_runtime():
    import torch
    sys.path.insert(0, ice)                                                    # icefall package root: scaling.py -> `icefall.utils` (needs pypinyin, tensorboard, kaldialign, k2, lhotse)
    sys.path.insert(0, os.path.join(ice, "egs/librispeech/ASR/zipformer"))
    import icefall.utils                                                        # fail early with the real missing module
    from subsampling import Conv2dSubsampling
    m = Conv2dSubsampling(in_channels=80, out_channels=192).eval(); bad = []
    for T in (15, 16, 17, 100, 101, 399, 1000, 1001):
        x = torch.randn(1, T, 80); xl = torch.tensor([T])
        with torch.no_grad(): y, yl = m(x, xl)
        if int(yl[0]) != (T - 7) // 2 or y.shape[1] != (T - 7) // 2: bad.append((T, int(yl[0]), tuple(y.shape)))
    R.add("R4.conv2d_runtime_lengths", not bad, "(T-7)//2 for all tested T" if not bad else bad, kind="RUNTIME")
R.guard("R4.subsampling", subsampling_runtime)

def features():
    import torch, kaldifeat
    from lhotse import Fbank, FbankConfig
    from lhotse.utils import compute_num_frames
    from prep_v2 import features as FT
    ex = Fbank(FbankConfig(num_mel_bins=80)); opts = kaldifeat.FbankOptions(); opts.device = torch.device("cpu")
    opts.frame_opts.dither = 0; opts.frame_opts.snip_edges = False; opts.frame_opts.samp_freq = 16000; opts.mel_opts.num_bins = 80; opts.mel_opts.high_freq = -400
    kf = kaldifeat.Fbank(opts); rows = []; rng = np.random.default_rng(0); det_ok = True; cnt_ok = True; kcnt_ok = True; dim_ok = True; allm, allp = [], []
    for n in C["feature_comparison"]["waveform_lengths_samples"]:
        w = (rng.standard_normal(n) * 0.1).astype(np.float32)
        a = ex.extract(w, 16000); a2 = ex.extract(w, 16000); b = kf([torch.from_numpy(w)])[0].numpy()
        a = np.asarray(a); n_form = (n + 80) // 160; n_l = int(compute_num_frames(n / 16000, frame_shift=0.01, sampling_rate=16000))
        cnt_ok &= (a.shape[0] == n_form == n_l); kcnt_ok &= (b.shape[0] == a.shape[0]); dim_ok &= (a.shape[1] == 80 and b.shape[1] == 80); det_ok &= bool(np.array_equal(a, np.asarray(a2)))
        k = min(a.shape[0], b.shape[0]); d = np.abs(a[:k] - b[:k]); allm.append(float(d.mean())); allp.append(float(np.percentile(d, 99)))
        rows.append({"n": n, "lhotse_frames": int(a.shape[0]), "formula": n_form, "compute_num_frames": n_l, "kaldifeat_frames": int(b.shape[0]), "mean_abs": float(d.mean()), "p99_abs": float(np.percentile(d, 99))})
    R.extra["feature_rows"] = rows
    R.add("F1.frame_count_lhotse_formula", cnt_ok, "lhotse == compute_num_frames == (n+80)//160", kind="RUNTIME"); R.add("F2.frame_count_kaldifeat_eq_lhotse", kcnt_ok, "kaldifeat frames equal lhotse frames", kind="RUNTIME")
    R.add("F3.feature_dim_80", dim_ok, "80", kind="RUNTIME"); R.add("F4.deterministic", det_ok, "bit-identical repeat", kind="RUNTIME")
    prop = C["feature_comparison"]["INFORMATIONAL_PROPOSED_NOT_APPROVED"]
    eq = max(allm) <= prop["mean_abs_diff_le"] and max(allp) <= prop["p99_abs_diff_le"]
    R.add("F5.numeric_kaldifeat_vs_lhotse", None, "worst mean_abs=%.4g worst p99_abs=%.4g; within PROPOSED thresholds=%s (informational; not a gate)" % (max(allm), max(allp), eq), hard=False, kind="RUNTIME")
    R.extra["numeric_equivalence_within_proposed_thresholds"] = bool(eq)
    # padding value in OnTheFlyFeatures
    from lhotse import CutSet, Recording, SupervisionSegment, RecordingSet, SupervisionSet
    from lhotse.dataset import OnTheFlyFeatures
    import tempfile, soundfile as sf
    td = tempfile.mkdtemp(); recs, sups = [], []
    for i, n in enumerate((8000, 24000)):
        p = os.path.join(td, f"a{i}.wav"); sf.write(p, (rng.standard_normal(n) * 0.1).astype(np.float32), 16000, subtype="PCM_16")
        recs.append(Recording.from_file(p, recording_id=f"a{i}")); sups.append(SupervisionSegment(f"a{i}", f"a{i}", 0.0, n / 16000, text="X"))
    cuts = CutSet.from_manifests(RecordingSet.from_recordings(recs), SupervisionSet.from_segments(sups))
    feats, lens = OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80)))(cuts)
    k = int(torch.argmin(lens)); pad = feats[k, int(lens[k]):, :]; target = float(np.log(1e-10))      # the SHORTEST cut carries padding
    R.add("F6.pad_value_log1e-10", pad.numel() > 0 and float((pad - target).abs().max()) < 1e-6, "padded region max |x-log(1e-10)|=%s" % (float((pad - target).abs().max()) if pad.numel() else "n/a"), kind="RUNTIME")
R.guard("F.features", features)
R.finalize()
