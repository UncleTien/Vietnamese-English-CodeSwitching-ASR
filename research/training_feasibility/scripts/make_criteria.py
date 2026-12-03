#!/usr/bin/env python3
"""Generates acceptance_criteria.json (criteria are fixed BEFORE any execution; version-pinned; never relaxed after
seeing results - a change requires a new version string). Run: python3 scripts/make_criteria.py acceptance_criteria.json"""
import json
import sys

PIN_CKPT = "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"
PIN_ICE = "f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1"


def c(cid, desc, file, path, op, value=None, level="required", missing="FAIL"):
    return dict(id=cid, desc=desc, file=file, path=path, op=op, value=value, level=level, if_missing=missing)


def st(cid, desc, file, path, level="required", missing="FAIL"):
    return c(cid, desc, file, list(path) + ["status"], "eq", "PASS", level, missing)


comp = {}
comp["CP3.3-CORE"] = dict(
    description="Stock training runtime on synthetic tensors: env reuse/identity, backward, ScaledAdam+Eden, fp32 + fp16/GradScaler, scopes A1/A3a/A3b, checkpoint round-trip, storage audit.",
    requires_files=["env_venv.json", "checkpoint_inventory.json", "icefall_info.json", "stage_stock.json", "storage_audit_before_install.json",
                    "storage_audit_after_install.json", "storage_cleanup_report.json"],
    checks=[
        c("CORE-01", "torch 2.8.0+cu128 in the pinned venv", "env_venv.json", ["torch_detail", "version"], "eq", "2.8.0+cu128"),
        c("CORE-02", "2 CUDA devices", "env_venv.json", ["torch_detail", "device_count"], "eq", 2),
        c("CORE-03", "NCCL available", "env_venv.json", ["torch_detail", "nccl_available"], "truthy"),
        c("CORE-04", "k2 imports", "env_venv.json", ["packages", "k2", "ok"], "truthy"),
        c("CORE-05", "kaldifeat wheel build identifier == CP3.1", "env_venv.json", ["packages", "kaldifeat", "version"], "eq", "1.25.5.dev20250807+cuda12.8.torch2.8.0"),
        c("CORE-06", "lhotse 1.33.0", "env_venv.json", ["packages", "lhotse", "version"], "eq", "1.33.0"),
        c("CORE-07", "sentencepiece 0.2.1", "env_venv.json", ["packages", "sentencepiece", "version"], "eq", "0.2.1"),
        c("CORE-08", "model.pt SHA-256 == accepted CP3.2 value", "checkpoint_inventory.json", ["artifacts", "model.pt", "sha256_computed"], "eq", PIN_CKPT),
        c("CORE-09", "pinned revision, no drift", "checkpoint_inventory.json", ["live_hub_metadata", "revision_drift"], "falsy"),
        c("CORE-10", "icefall HEAD == pinned base commit", "icefall_info.json", ["head"], "eq", PIN_ICE),
        c("CORE-11", "icefall tracked tree clean at end of run", "icefall_info.json", ["tracked_files_modified_at_end_of_run"], "eq", ""),
        st("CORE-12", "A1 fp32 arm", "stage_stock.json", ["A1_fp32"]),
        st("CORE-13", "A1 fp16 autocast + GradScaler arm", "stage_stock.json", ["A1_fp16_gradscaler"]),
        st("CORE-14", "A3a fp32 arm", "stage_stock.json", ["A3a_fp32"]),
        st("CORE-15", "A3b fp32 arm", "stage_stock.json", ["A3b_fp32"]),
        c("CORE-16", "A1 trainable params == 68,625,511", "stage_stock.json", ["A1_fp32", "trainable_params"], "eq", 68625511),
        c("CORE-17", "A3a trainable params == 4,631,408", "stage_stock.json", ["A3a_fp32", "trainable_params"], "eq", 4631408),
        c("CORE-18", "A3b trainable params == 62,129,488", "stage_stock.json", ["A3b_fp32", "trainable_params"], "eq", 62129488),
        c("CORE-19", "A1: no trainable tensor without gradient", "stage_stock.json", ["A1_fp32", "grads_first_step", "tensors_missing_grad"], "eq", 0),
        c("CORE-20", "A1: no non-finite gradient", "stage_stock.json", ["A1_fp32", "grads_first_step", "tensors_nonfinite_grad"], "eq", 0),
        c("CORE-21", "A1: every trainable tensor updated", "stage_stock.json", ["A1_fp32", "update_report", "trainable_tensors_not_updated"], "eq", 0),
        c("CORE-22", "A3a: frozen tensors bit-identical", "stage_stock.json", ["A3a_fp32", "update_report", "frozen_tensors_changed"], "eq", 0),
        c("CORE-23", "A3b: frozen tensors bit-identical", "stage_stock.json", ["A3b_fp32", "update_report", "frozen_tensors_changed"], "eq", 0),
        c("CORE-24", "A1 checkpoint/optimizer/scheduler round-trip bit-identical", "stage_stock.json", ["A1_fp32", "checkpoint_roundtrip", "status"], "eq", "PASS"),
        c("CORE-25", "GradScaler actually changed parameters (not just step() returning)", "stage_stock.json", ["A1_fp16_gradscaler", "gradscaler_real_update"], "truthy"),
        st("CORE-26", "A3a fp16 + GradScaler arm", "stage_stock.json", ["A3a_fp16_gradscaler"], level="optional"),
        c("CORE-27", "storage cleanup report lists actions", "storage_cleanup_report.json", ["actions"], "len_ge", 1),
        c("CORE-28", "free disk after install >= 3 GB (headroom gate)", "storage_audit_after_install.json", ["filesystems", "/kaggle/working", "free_gb"], "ge", 3.0),
    ])
comp["CP3.3-WEIGHTED"] = dict(
    description="N1a per-utterance weighted RNN-T overlay (reduction='none'): shape, sum equivalence, w==1 loss+gradient equivalence, non-uniform weights, invalid weights, DDP gradient equivalence.",
    requires_files=["stage_weighted.json"],
    checks=[
        st("W-01", "shape (B,) and sum-reduction equivalence", "stage_weighted.json", ["shape_and_sum_reduction_equivalence"]),
        st("W-02", "w==1 loss and gradient equivalence to stock", "stage_weighted.json", ["w_equal_1_loss_and_gradient_equivalence"]),
        st("W-03", "non-uniform weights (incl. zero) match per-utterance reference gradient", "stage_weighted.json", ["nonuniform_weights_gradient_vs_per_utterance_reference"]),
        st("W-04", "invalid weights rejected", "stage_weighted.json", ["invalid_weight_handling"]),
        c("W-05", "w==1 gradient rel err below the pre-registered tolerance", "stage_weighted.json", ["w_equal_1_loss_and_gradient_equivalence", "grad_rel_err"], "lt", 1e-5),
        st("W-06", "dynamic batch size (informational tolerance)", "stage_weighted.json", ["dynamic_batch_size"], level="optional"),
        st("W-07", "fp16 autocast backward finite", "stage_weighted.json", ["fp16_autocast_backward"], level="optional"),
        c("W-08", "DDP gradient == single-process reference/R, uneven local batches, global normalisation", "stage_ddp.json", ["ranks", 0, "grad_sync", "status"], "eq", "PASS", level="optional", missing="PARTIAL"),
    ])
comp["CP3.3-LORA"] = dict(
    description="LoRA control: exact budgets, identity init (zero-B and non-zero), frozen integrity, grads, adapter-only serialization, merge, post-merge strict load on nn.Linear and ActivationDropoutAndLinear.",
    requires_files=["stage_lora.json"],
    checks=[
        st("L-01", "budgets + 288-target inventory (80 ActDrop) match derived numbers", "stage_lora.json", ["exact_budgets_and_target_inventory"]),
        c("L-02", "LoRA r=8 over all targets == 2,067,456", "stage_lora.json", ["exact_budgets_and_target_inventory", "sets", "T-all", "lora_r8"], "eq", 2067456),
        st("L-03", "module-level real nn.Linear + real ActivationDropoutAndLinear, both inits", "stage_lora.json", ["module_level_real_modules"]),
        st("L-04", "model-level T-all (identity, frozen, grads, adapter-only I/O, merge, strict load)", "stage_lora.json", ["model_level_T_all_r8"]),
    ])
comp["CP3.3-SPECTRAL"] = dict(
    description="Singular-value spectra of the 288 encoder linear weights (diagnostic only).",
    requires_files=["stage_spectral.json", "spectral_per_matrix.csv", "spectral_singular_values.json", "spectral_group_summary.csv"],
    checks=[
        c("S-01", "stage status PASS", "stage_spectral.json", ["status"], "eq", "PASS"),
        c("S-02", "288 matrices", "stage_spectral.json", ["n_matrices"], "eq", 288),
        c("S-03", "group summary has >= 9 groups", "stage_spectral.json", ["group_summary"], "len_ge", 9),
        c("S-04", "spectral inventory == LoRA/CSSVD module inventory (same names)", "stage_spectral.json", ["names_sha256"], "equals_other",
          {"file": "stage_lora.json", "path": ["exact_budgets_and_target_inventory", "names_sha256"]}, level="optional", missing="PARTIAL"),
    ],
    computed=["spectral_recompute"])
comp["CP3.3-CSSVD"] = dict(
    description="CSSVD single-task tail rotation: module-level (synthetic, real nn.Linear, real ActivationDropoutAndLinear) and full-model (288 targets) compatibility; efficiency comparison.",
    requires_files=["stage_cssvd.json"],
    checks=[
        st("C-01", "synthetic linear: reconstruction, identity at K=0, skew, orthogonality bound, params", "stage_cssvd.json", ["1_synthetic_linear_math"]),
        st("C-02", "real nn.Linear (tail, head, head+rescale; factorised==full)", "stage_cssvd.json", ["2_real_nn_Linear"]),
        st("C-03", "real ActivationDropoutAndLinear incl. fused autograd Function", "stage_cssvd.json", ["3_real_ActivationDropoutAndLinear"]),
        st("C-04", "small group (stack 3 feed-forward) model-level", "stage_cssvd.json", ["4_small_group_stack3_ff"], level="optional"),
        st("C-05", "full target set (288 modules) model-level", "stage_cssvd.json", ["5_full_target_set"], level="optional"),
        c("C-06", "full-set trainable params == 2,231,986", "stage_cssvd.json", ["5_full_target_set", "trainable_params"], "eq", 2231986, level="optional", missing="PARTIAL"),
        st("C-07", "A (full reconstruction) vs B (factorised) equivalence + resource numbers", "stage_cssvd.json", ["6_efficiency_full_vs_factorised_stack3"], level="optional"),
    ])
comp["CP3.3-OPTIMIZER"] = dict(
    description="Near-zero-initialised adapters vs ScaledAdam (default / adapter LR x10) vs AdamW; two-optimizer ownership, GradScaler, resume. Findings (effective/ineffective) are reported, not gated.",
    requires_files=["stage_optimizer.json"],
    checks=[
        st("O-01", "two-optimizer scenario (ownership, fp16 GradScaler, resume)", "stage_optimizer.json", ["mixed_two_optimizers_fp16_gradscaler"]),
        c("O-02", "mixed: parameter ownership disjoint", "stage_optimizer.json", ["mixed_two_optimizers_fp16_gradscaler", "ownership_disjoint"], "truthy"),
        c("O-03", "mixed: optimizer state resume bit-identical", "stage_optimizer.json", ["mixed_two_optimizers_fp16_gradscaler", "resume_state_bit_identical"], "truthy"),
    ],
    computed=["optimizer_all_combos_measured"])
comp["CP3.3-DDP"] = dict(
    description="2-GPU DDP training: backward, gradient sync, parameter consistency, optimizer/GradScaler, uneven local batches, rank-0 checkpoint + resume, process hygiene.",
    requires_files=["stage_ddp.json"],
    checks=[
        c("D-01", "stage status PASS", "stage_ddp.json", ["status"], "eq", "PASS"),
        c("D-02", "both worker return codes 0", "stage_ddp.json", ["return_codes"], "eq", [0, 0]),
        c("D-03", "launcher did not have to kill a rank", "stage_ddp.json", ["killed_by_launcher"], "falsy"),
        st("D-04", "gradient sync + equivalence", "stage_ddp.json", ["ranks", 0, "grad_sync"]),
        st("D-05", "training steps (param/scale consistency across ranks)", "stage_ddp.json", ["ranks", 0, "train_steps"]),
        st("D-06", "designated-rank checkpoint + resume", "stage_ddp.json", ["ranks", 0, "checkpoint_resume"]),
        c("D-07", "rank 1 PASS", "stage_ddp.json", ["ranks", 1, "status"], "eq", "PASS"),
        c("D-08", "uneven local batches were used (3 vs 2)", "stage_ddp.json", ["ranks", 0, "grad_sync", "local_batch_sizes"], "eq", [3, 2]),
        c("D-09", "process group destroyed on rank 0", "stage_ddp.json", ["ranks", 0, "process_group_destroyed"], "truthy"),
    ])
arms = ["A1", "A3a", "lora_r8", "cssvd_p0.4_full", "cssvd_p0.4_mixed"]
rc = []
for i, a in enumerate(arms):
    rc.append(c("R-%02d" % (2 * i + 1), "%s: 50 s step measured" % a, "stage_resource.json", ["arms", a, "workloads", 0, "status"], "eq", "PASS"))
    rc.append(c("R-%02d" % (2 * i + 2), "%s: 100 s step measured" % a, "stage_resource.json", ["arms", a, "workloads", 1, "status"], "eq", "PASS", level="optional"))
rc.append(c("R-11", "peak allocated VRAM recorded for A1 @50 s", "stage_resource.json", ["arms", "A1", "workloads", 0, "peak_allocated_MiB"], "gt", 0))
rc.append(c("R-12", "peak reserved VRAM recorded for A1 @50 s", "stage_resource.json", ["arms", "A1", "workloads", 0, "peak_reserved_MiB"], "gt", 0))
comp["CP3.3-RESOURCE"] = dict(description="Bounded synthetic resource profile (VRAM allocated/reserved, fwd/bwd/optimizer/step time, host RAM, checkpoint size). Not a training-throughput commitment.",
                              requires_files=["stage_resource.json"], checks=rc)
out = dict(version="cp33-criteria-v1", tolerances_version="cp33-tol-v1",
           status_semantics=dict(PASS="every required AND optional check passes", PARTIAL="every required check passes but an optional check fails or its stage was not executed/blocked",
                                 FAIL="a required check fails (or the evidence is invalid)", BLOCKED="stage record says BLOCKED (e.g. CUDA/2 GPUs unavailable) or the ledger shows a failed prerequisite",
                                 NOT_EXECUTED="no stage report in the archive"),
           rules=["criteria fixed before execution; never relaxed after seeing results", "synthetic loss decrease is never evidence of ASR quality",
                  "a failing experimental component (CSSVD/LoRA/...) does not invalidate independent components (CORE)", "self-reported notebook statuses are not evidence; the checker re-evaluates raw fields",
                  "LOCAL_TEST_ONLY fixtures are never accepted as runtime evidence"],
           components=comp)
json.dump(out, open(sys.argv[1], "w"), indent=2)
print("components:", {k: len(v["checks"]) for k, v in comp.items()})
