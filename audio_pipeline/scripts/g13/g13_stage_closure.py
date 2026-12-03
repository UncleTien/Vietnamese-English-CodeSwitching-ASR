"""(G1.3 copy: + pyarrow/parquet/fsspec/huggingface_hub) Stage `closure` (venv python, CPU): dependency-closure probe. Imports EVERY module the recipe/lhotse stages need, one by one, and reports ALL failures at once (so a missing
dependency costs one run, not one per package); compares key distribution versions with the expected pins; includes the `uv pip check` result written by the notebook.
usage: g12_stage_closure.py OUT.json EXEC_ID CRITERIA.json PIP_CHECK_JSON"""
import importlib, importlib.metadata as md, json, os, sys
out, exec_id, crit_p, pipcheck_p = sys.argv[1:5]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g12_common import Report
R = Report("closure", exec_id, "SYNTHETIC_PREFLIGHT", out)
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
