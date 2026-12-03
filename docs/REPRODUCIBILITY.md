# Reproducibility

## CPU checks from a clean checkout

Use Python 3.11 or a compatible newer Python with CPU wheels for NumPy, SciPy, SoundFile and PyTorch. The test requirements are for the portable suite. The historical training environment used a separate pinned Linux/CUDA stack.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
sh scripts/test_cpu.sh
python docs/figures/render_figures.py
```

The test runner exercises synthetic audio materialization, text and keyword handling, the fine-tuning implementation, and evaluation using synthetic inputs. It omits a G2 check that needs the protected validation reference two DDP checks that require a local listener, and one OpenMP subprocess check. The figure renderer uses only Python's standard library and `docs/figures/aggregate_metrics.json`.

## Source layout

```text
.
├── audio_pipeline/                  Data preparation, training entrypoints and tests
│   ├── config/                     Preparation and per-stage acceptance criteria
│   ├── src/prep_v2/                Split, normalization and audio eligibility logic
│   ├── g14_src/                    PCM conversion, provenance and audio QA
│   └── g3_src/                     Fine-tuning, sampling and training primitives
├── notebooks/                      Source generators for authorized environments
├── research/
│   ├── dataset_v2/                 Metadata analysis scripts
│   ├── runtime_verification/       Pinned Gipformer build helpers
│   └── training_feasibility/       Experiment, interpolation and scoring source
├── benchmark/                      Project benchmark design schema
├── scripts/                        Portable CPU test runner
└── docs/                           Aggregate metrics, figures and evidence notes
```

## Authorized-input reproduction

Use a private research workspace for source datasets, references, model assets, and generated files. The CodeSwitch_OM dataset card has no redistribution license. If authorized to work with the original dataset, use the pinned metadata revision `21beffb18c4974550a4bec66adb59c516cad1947` and the verified pretrained Gipformer checkpoint. The [preparation config](../audio_pipeline/config/prep_v2.json) records the expected manifest, hashes, and tokenizer paths. Its output distinguishes metadata eligibility from final audio-verified eligibility.

```bash
PYTHONPATH=audio_pipeline/src python -m prep_v2.pipeline --help
```

For the historical G3–G6 implementation, match the published Gipformer revision in the stage configs, [Icefall commit `f8c8578`](https://github.com/k2-fsa/icefall/tree/f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1), and the original recipe settings. The recorded Linux stack used Python 3.12, PyTorch 2.8 with CUDA 12.8, a matching k2 build and Lhotse 1.33.0. Obtain the pinned model and tokenizer directly from their upstream source and verify digests before loading. Stage configs and notebook generators record more precise pins and gates.

| Stage | Code and reproducible inputs |
| --- | --- |
| Preparation and QA | [`prep_v2`](../audio_pipeline/src/prep_v2) and [`g14`](../audio_pipeline/g14_src/g14) require the revision-verified metadata, separately obtained audio, and upstream tokenizer assets. Keep channel-connected groups intact across splits. |
| G2 baseline and G3 adaptation | [`audio_pipeline/scripts/g2`](../audio_pipeline/scripts/g2) and [`audio_pipeline/scripts/g3`](../audio_pipeline/scripts/g3) use the eligible Pool A, the pretrained checkpoint, and the frozen validation and FLEURS dev cohorts. Preserve model initialization and seed policy. |
| G4 differential LR and E3 | [`g4_stage_train.py`](../audio_pipeline/scripts/g4/g4_stage_train.py) records the training path. [`interp_run.py`](../research/training_feasibility/g4/code/interp_run.py) uses an authorized scratch workspace with the base checkpoint, frozen G4 candidates, Icefall and the separate features and references. Apply α = 0.50 to the frozen E2b epoch-three weights in the pretrained parameter space. |
| G5 confirmation | [`research/training_feasibility/g5`](../research/training_feasibility/g5) contains the scoring and diagnosis source. Use the exact held-out manifests and the frozen model identities if authorized. Freeze hypotheses before running the registered analysis. |
| G6/E6 comparison | The [paired trainer](../audio_pipeline/scripts/g6/g6_stage_train.py), [notebook generator](../notebooks/build_g6_notebook.py), and [evaluator](../research/training_feasibility/g6/eval/g6_evaluate.py) use authorized local batch plans, locked manifests, and checkpoints. The published source retains fail-closed gate defaults. The original run-specific V6 notebook, generated bundles, private manifest files, and reference hypotheses are required for exact pipeline replay and must be provided from the authorized research workspace. |

The evaluator's historical `selftest` also checks private development artifacts from G3, G4 and G5. The portable CPU suite exercises its synthetic cases from a clean checkout.

Keep the held-out sets sealed during candidate selection. [Evaluation](EVALUATION.md) documents the metrics, comparison groups and uncertainty. The [Icefall derivative notice](../research/training_feasibility/overlay/NOTICE.md) applies to its named file.
