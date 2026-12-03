#!/usr/bin/env python3
"""Writes acceptance_criteria_v2_PROPOSED.json = frozen v1 + a proposed amendment derived from run_1 root-cause analysis.
**NOT APPROVED, NOT OFFICIAL.** The official criteria stay acceptance_criteria.json (v1, frozen before execution; the user forbade changing
criteria after seeing results). The proposal is evaluated only as an informational second opinion until the user approves it.
Usage: python3 make_criteria_v2_proposed.py acceptance_criteria.json OUT.json"""
import copy
import json
import os
import sys

v1 = json.load(open(sys.argv[1]))
v2 = copy.deepcopy(v1)
v2["version"] = "cp33-criteria-v2-PROPOSED"
v2["status"] = "PROPOSED_NOT_APPROVED"
v2["amends"] = "cp33-criteria-v1"
v2["revision"] = "r2 (exact name lists instead of a regex; no blanket exemption for bypass_scale or linear_pos)"
v2["amendment_rationale"] = [
    "CORE-19/CORE-21 (v1) demand that EVERY trainable tensor receives a gradient and is updated. Upstream Zipformer2EncoderLayer defines a parameter "
    "`bypass_scale` (zipformer.py l.658) that forward never uses (the layer uses `self.bypass`), so 16 tensors can never receive gradients: "
    "the v1 criterion is unsatisfiable for ANY correct stock model. Amendment: allow exactly that dead set (16 in A1, 12 in A3b), nothing else, "
    "and measure at batch_count=1e6 where pos_emb/attention skipping (ScheduledFloat 0.5 -> 0 at 4000) is off.",
    "DDP: a full-model single-process gradient reference is not reproducible bit-wise (Swoosh backward uses torch.rand_like stochastic derivative quantisation; "
    "train-mode skipping/dropout). Amendment adds explicit loss-equality and DDP-vs-manual-average checks (stricter, additive)."]


def find(comp, cid):
    return next(c for c in v2["components"][comp]["checks"] if c["id"] == cid)


dead = json.load(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "dead_parameters_expected.json")))   # exact name lists (16 / 12), derived from the architecture


def chk(cid, desc, file, path, op, value, level="required", missing="FAIL"):
    return dict(id=cid, desc=desc, file=file, path=path, op=op, value=value, level=level, if_missing=missing)


# --- CORE-19 / CORE-21 (A1 fp32): "no missing gradient / every tensor updated" -> "exactly the structurally unused set, nothing else"
c19 = find("CP3.3-CORE", "CORE-19")
c19.update(desc="A1: the tensors WITHOUT gradient are exactly the 16 structurally unused layer-level bypass_scale tensors (exact name list), at batch_count=1e6",
           path=["A1_fp32", "grads_first_step", "missing_grad_first20"], op="eq", value=dead["A1"])
c21 = find("CP3.3-CORE", "CORE-21")
c21.update(desc="A1: the tensors NOT updated are exactly the same 16 tensors; every other trainable tensor was updated",
           path=["A1_fp32", "update_report", "not_updated_names_first20"], op="eq", value=dead["A1"])
v2["components"]["CP3.3-CORE"]["checks"] += [
    chk("CORE-29", "A1: count of missing-gradient tensors == 16 (list in CORE-19 is not truncated: 16 < 20)", "stage_stock.json", ["A1_fp32", "grads_first_step", "tensors_missing_grad"], "eq", 16),
    chk("CORE-30", "A3b: tensors without gradient are exactly the 12 structurally unused tensors of stacks 2-5", "stage_stock.json", ["A3b_fp32", "grads_first_step", "missing_grad_first20"], "eq", dead["A3b"]),
    chk("CORE-31", "A3a: no tensor without gradient (v1 semantics kept)", "stage_stock.json", ["A3a_fp32", "grads_first_step", "tensors_missing_grad"], "eq", 0),
    chk("CORE-32", "A1 fp16 + GradScaler: missing-gradient set is exactly the same 16 tensors", "stage_stock.json", ["A1_fp16_gradscaler", "grads_first_step", "missing_grad_first20"], "eq", dead["A1"]),
    chk("CORE-34", "A3b: not-updated set is exactly the 12 tensors", "stage_stock.json", ["A3b_fp32", "update_report", "not_updated_names_first20"], "eq", dead["A3b"]),
    chk("CORE-35", "A1 fp16: not-updated set is exactly the same 16 tensors", "stage_stock.json", ["A1_fp16_gradscaler", "update_report", "not_updated_names_first20"], "eq", dead["A1"])]
v2["components"]["CP3.3-DDP"]["checks"] += [
    chk("D-10", "DDP gradient == average of identically-seeded local gradients (additive; v1 D-04..D-09 kept)", "stage_ddp.json", ["ranks", 0, "grad_sync", "ddp_vs_manual_average_rel_err"], "lt", 1e-5),
    chk("D-11", "sum of rank-local global-normalised losses == single-process global loss (additive)", "stage_ddp.json", ["ranks", 0, "grad_sync", "loss_rel_err"], "lt", 1e-3)]
json.dump(v2, open(sys.argv[2], "w"), indent=2)
print("wrote", sys.argv[2], {k: len(v["checks"]) for k, v in v2["components"].items()})
