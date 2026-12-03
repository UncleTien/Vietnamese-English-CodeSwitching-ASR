"""Feature-frontend facts + a NumPy STUB.

PRODUCTION frontend (G1.2, VERIFIED_FROM_SOURCE): the pinned recipe builds features on the fly with Lhotse: `OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80)))`
(icefall f8c8578c: egs/librispeech/ASR/zipformer/asr_datamodule.py -> ../transducer/asr_datamodule.py -> ../tdnn_lstm_ctc/asr_datamodule.py). The defaults of
`FbankConfig` are read from the lhotse 1.33.0 wheel source (PRODUCTION_FBANK below). The official Gipformer inference script (infer_pytorch.py, VERIFIED_FROM_RUNTIME:
printed by an executed notebook) uses kaldifeat.Fbank with dither=0, snip_edges=False, high_freq=-400, 80 bins - a SEPARATE implementation; numerical agreement of the two
is NOT VERIFIED here (checked in the Kaggle synthetic preflight under pre-registered criteria).

The NumPy `log_mel` below is a TEST STUB for loader/interface tests only (its framing is snip_edges=True, which is NOT the production convention). It is NOT
equivalent to the production frontend and must never feed training: no equivalence was shown, so it is not used for anything but shape/accounting tests."""
import numpy as np

PRODUCTION_FBANK = {  # lhotse 1.33.0 lhotse/features/kaldi/extractors.py FbankConfig defaults + asr_datamodule's num_mel_bins=80
    "sampling_rate": 16000, "frame_length": 0.025, "frame_shift": 0.01, "round_to_power_of_two": True, "remove_dc_offset": True, "preemph_coeff": 0.97,
    "window_type": "povey", "dither": 0.0, "snip_edges": False, "energy_floor": "EPSILON (lhotse constant)", "raw_energy": True, "use_energy": False, "use_fft_mag": False,
    "low_freq": 20.0, "high_freq": -400.0, "num_filters": 80, "norm_filters": False, "torchaudio_compatible_mel_scale": True, "use_log_fbank": None,
    "status": "VERIFIED_FROM_SOURCE (lhotse 1.33.0 wheel; energy_floor=EPSILON constant, use_log_fbank/use_power read at runtime on Kaggle)",
    "padding": "OnTheFlyFeatures pads features with ~log(1e-10) (VERIFIED_FROM_SOURCE lhotse docstring); normalisation: none applied in the datamodule (global CMVN absent)"}
STUB = {"sample_rate": 16000, "num_mel_bins": 80, "frame_length_ms": 25.0, "frame_shift_ms": 10.0, "low_freq": 20.0, "high_freq": -400.0, "preemph": 0.97,
        "status": "STUB_ONLY_NOT_PRODUCTION (snip_edges=True framing; not shown equivalent to lhotse/kaldifeat)"}
ASSUMED = STUB             # legacy alias
PRODUCTION_FRAMES_NOTE = "snip_edges=False -> Kaldi convention num_frames = (n_samples + frame_shift_samples//2) // frame_shift_samples; confirmed against lhotse/kaldifeat only on Kaggle (INFERRED until then)"

def num_frames_snip_false(n_samples, shift_samples=160):
    """INFERRED (Kaldi convention for snip_edges=False); the Kaggle preflight compares it with real lhotse Fbank output shapes."""
    return (int(n_samples) + shift_samples // 2) // shift_samples

def num_frames(n_samples, sr=16000, frame_ms=25.0, shift_ms=10.0):
    """snip_edges=True convention (Kaldi): 0 if shorter than one window."""
    fl, fs = int(sr * frame_ms / 1000), int(sr * shift_ms / 1000)
    return 0 if n_samples < fl else 1 + (n_samples - fl) // fs

def encoder_frames(T):
    """VERIFIED_FROM_SOURCE (icefall f8c8578c): Conv2dSubsampling.forward x_lens=(x_lens-7)//2 (zipformer/subsampling.py:325), then Zipformer2 output_downsampling_factor=2
    lengths=(x_lens+1)//2 (zipformer/zipformer.py:362) -> ((T-7)//2 + 1)//2. Consistent with the CP3-measured ~25 output frames/s."""
    return 0 if T < 7 else ((T - 7) // 2 + 1) // 2

def _mel(sr, n_fft, nmel, lo, hi):
    hi = hi if hi > 0 else sr / 2 + hi
    m = lambda f: 1127.0 * np.log(1 + f / 700.0); inv = lambda v: 700.0 * (np.exp(v / 1127.0) - 1)
    pts = inv(np.linspace(m(lo), m(hi), nmel + 2)); bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((nmel, len(bins)), dtype=np.float32)
    for i in range(nmel):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - l) / (c - l), (r - bins) / (r - c)))
    return fb

_FB = {}
def log_mel(x_int16_or_float, cfg=None):
    c = dict(STUB); c.update(cfg or {})
    x = np.asarray(x_int16_or_float); x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0) * 32768.0   # Kaldi scale (int16 range)
    sr = c["sample_rate"]; fl, fs = int(sr * c["frame_length_ms"] / 1000), int(sr * c["frame_shift_ms"] / 1000)
    T = num_frames(len(x), sr, c["frame_length_ms"], c["frame_shift_ms"])
    if T == 0: return np.zeros((0, c["num_mel_bins"]), dtype=np.float32)
    idx = np.arange(fl)[None, :] + fs * np.arange(T)[:, None]; fr = x[idx]
    fr = fr - fr.mean(axis=1, keepdims=True); fr = np.concatenate([fr[:, :1] * (1 - c["preemph"]), fr[:, 1:] - c["preemph"] * fr[:, :-1]], axis=1)
    fr = fr * np.hamming(fl).astype(np.float32); n_fft = 1 << (fl - 1).bit_length()
    p = np.abs(np.fft.rfft(fr, n=n_fft, axis=1)) ** 2
    key = (sr, n_fft, c["num_mel_bins"], c["low_freq"], c["high_freq"])
    if key not in _FB: _FB[key] = _mel(sr, n_fft, c["num_mel_bins"], c["low_freq"], c["high_freq"])
    return np.log(np.maximum(p @ _FB[key].T, 1.19e-7)).astype(np.float32)
