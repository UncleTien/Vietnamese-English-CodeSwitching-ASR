# Reproducibility
## Re-runnable from this repository (CPU, minutes)
```bash
cd src
python -m pip install -r requirements.txt
python -m pytest tests -q          # 10 synthetic tests
python p5_synthetic_study.py       # synthetic multiplicity study (≈ 3–4 minutes); writes p5_synthetic_study.json next to the script
```
Tested with Python 3.13.11, NumPy 2.2.6, pytest 8.3.3 (macOS). Experiments were run with Python 3.12 / NumPy 1.26.
## Not re-runnable from this repository
The real-data results need: the pretrained model (Hugging Face `g-group-ai-lab/gipformer1.5-68M-rnnt`, revision `dd9227dcd8705c13f33bdbe59728d546ab94480f`, `model.pt` SHA-256 `7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2`; not included), icefall commit `f8c8578c` for decoding (Apache-2.0; not included), the datasets (FLEURS vi; ViMedCSS validation at revision `b6959a18a08739464733930a872e7125c03e6558`, five shards verified against the hub's SHA-256), and the keyword lists (not included). The runner scripts depend on internal project modules and are not part of this candidate; the methodology and protocol are documented in `METHODOLOGY.md`. Aggregate outputs are in `results/`; they were independently recomputed (85 checks) from the stored predictions before publication.
## Determinism
Bootstrap seed 20261204 (analysis); synthetic seeds fixed in the scripts.
