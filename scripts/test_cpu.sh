#!/usr/bin/env sh
set -eu

cd "$(dirname "$0")/.."
training=research/training_feasibility

# One G2 integration test needs a protected validation manifest. The two DDP
# cases need a local listen socket. The evidence-reuse subprocess needs
# OpenMP fork support. This suite uses synthetic fixtures and CPU.
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider -q \
    audio_pipeline/tests \
    "$training/tests" \
    research/runtime_verification/tests/test_cp3_lib.py \
    "$training/g6/extractor/test_train_only.py" \
    "$training/g6/extractor/test_fleurs_source_pin.py" \
    -k 'not validation_scoring_positive_and_negative_controls and not ddp_gradient_vs_single_process_reference_uneven_batches and not evidence_reuse_checker_detects_reachable_change_only' "$@"
