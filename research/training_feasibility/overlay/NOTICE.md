# Overlay provenance (CP3.3)
- Base: icefall commit `f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1` (Apache-2.0). The pinned [upstream license](LICENSE.Apache-2.0) accompanies the derived adapter. No upstream file is edited; the overlay is a separate module placed on `sys.path` at run time.
- `weighted_transducer.py`: derivative of `AsrModel.forward_transducer` (Apache-2.0); only change: `reduction="none"`.
- `cp33_core.py` (CSSVD/LoRA/wrappers/weights/spectra): project-owned, written from published formulas (arXiv 2606.09342 Eqs. 1-3; LoRA, Hu et al.). **No code was read from or copied out of the unlicensed `pecl-for-asr` repository during this implementation.**
- Runtime dependencies: torch 2.8.0+cu128, k2 1.24.4.dev20250807, lhotse 1.33.0 (via icefall imports), icefall `optim.py` (ScaledAdam/Eden) imported unmodified.
- The notebook writes `reports/overlay_diff.patch` = unified diff between the upstream `forward_transducer` source (inspect, from the pinned checkout) and the overlay function (real patch diff against the pinned commit).
