"""(G1.3 v4) Stage `closure` (venv python, CPU): dependency-closure probe. Imports EVERY module the recipe/lhotse stages need, one by one, and reports ALL failures at once; compares key distribution versions with the expected pins;
includes the `uv pip check` result written by the notebook. DIFFERENCE from scripts/g13/g13_stage_closure.py (historical; hard-coded mode SYNTHETIC_PREFLIGHT, which made checker I5 fail in a REAL_AUDIO_PILOT run): the execution mode is a REQUIRED argument
supplied by the notebook (its validated constant MODE, the same value recorded in run_metadata.json) and is written verbatim into the stage report; a missing or unknown mode is a hard failure, never defaulted.
usage: g13v4_stage_closure.py OUT.json EXEC_ID CRITERIA.json PIP_CHECK_JSON MODE"""
import importlib, importlib.metadata as md, json, os, sys
VALID_MODES = ("SYNTHETIC_PREFLIGHT", "REAL_AUDIO_PILOT")
out, exec_id, crit_p, pipcheck_p = sys.argv[1:5]; mode_arg = sys.argv[5] if len(sys.argv) > 5 else None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g12_common import Report
if mode_arg not in VALID_MODES:
    R = Report("closure", exec_id, mode_arg if mode_arg is not None else "MISSING", out)
    R.add("C0.execution_mode_supplied_and_valid", False, "execution mode %r is not one of %s: refusing to guess or default" % (mode_arg, VALID_MODES), kind="RUNTIME"); R.finalize(); sys.exit(2)
R = Report("closure", exec_id, mode_arg, out); R.add("C0.execution_mode_supplied_and_valid", True, "mode %s (from the notebook execution context)" % mode_arg, kind="RUNTIME")
MODULES = ["torch", "torchaudio", "k2", "kaldifeat", "sentencepiece", "soundfile", "numpy", "kaldialign", "pypinyin", "tensorboard", "torch.utils.tensorboard",
           "urllib3", "requests", "packaging", "yaml", "tqdm", "click", "cytoolz", "intervaltree", "audioread", "tabulate",
           "lhotse", "lhotse.dataset", "lhotse.dataset.sampling", "lhotse.dataset.input_strategies", "lhotse.features.kaldi.extractors",
           "pyarrow", "pyarrow.parquet", "fsspec", "huggingface_hub"]
PINS = {"torch": "2.8.0+cu128", "torchaudio": "2.8.0+cu128", "lhotse": "1.33.0", "sentencepiece": "0.2.1", "numpy": "1.26.4", "urllib3": "2.8.0", "requests": "2.34.2",
        "pypinyin": "0.50.0", "tensorboard": "2.21.0", "pyarrow": "25.0.1", "kaldifeat": "1.25.5.dev20250807+cuda12.8.torch2.8.0"}
bad = []
for m in MODULES:
    try: importlib.import_module(m); R.add("C1.import." + m, True, "ok", kind="RUNTIME")
    except Exception as e: bad.append(m); R.add("C1.import." + m, False, repr(e)[:300], kind="RUNTIME")
R.extra["failed_imports"] = bad
for d, want in PINS.items():
    try: got = md.version(d)
    except Exception as e: got = None
    R.add("C2.version." + d, got == want, "installed=%s expected=%s" % (got, want), kind="RUNTIME")
try: pc = json.load(open(pipcheck_p))
except Exception as e: pc = {"rc": None, "out": "unreadable: %r" % e}
try:
    import pyarrow as pa, pyarrow.parquet as pq, io, numpy
    t = pa.table({"id": ["a", "b"], "audio": [{"bytes": b"x", "path": None}] * 2}); b = io.BytesIO(); pq.write_table(t, b); b.seek(0)
    R.add("C4.pyarrow_parquet_roundtrip_with_numpy", pq.ParquetFile(b).read(columns=["id"]).column("id").to_pylist() == ["a", "b"], "pyarrow %s numpy %s (26.0.1 needs NumPy>=2; the pin 25.0.1 works with 1.26.4)" % (pa.__version__, numpy.__version__), kind="RUNTIME")
except Exception as e: R.add("C4.pyarrow_parquet_roundtrip_with_numpy", False, repr(e)[:300], kind="RUNTIME")
R.add("C3.uv_pip_check", pc.get("rc") == 0, "rc=%s %s" % (pc.get("rc"), str(pc.get("out"))[:300]), kind="RUNTIME")
R.extra["pip_check"] = pc
R.finalize()
