#!/usr/bin/env python3
"""Verifies the 9 activation conditions of the user's conditional approval of criteria v2 r2 (scope: CORE-19/21, CORE-29/30/31/32/34/35, D-10/D-11).
Raw-field checks only (no stage statuses). Writes a JSON report; exit code 0 only if every condition holds.
Usage: verify_amendment_conditions.py V1 V2_PROPOSED DEAD.json RUN1_EXTRACTED RUN2_EXTRACTED OUT.json"""
import csv
import json
import re
import sys

v1p, v2p, deadp, r1, r2, out = sys.argv[1:7]
v1, v2, dead = json.load(open(v1p)), json.load(open(v2p)), json.load(open(deadp))
R = []


def rec(n, title, ok, detail):
    R.append(dict(condition=n, title=title, result="PASS" if ok else "FAIL", detail=detail))


APPROVED_REPLACED = {"CORE-19", "CORE-21"}
APPROVED_ADDED = {"CORE-29", "CORE-30", "CORE-31", "CORE-32", "CORE-34", "CORE-35", "D-10", "D-11"}


def idx(v):
    return {c["id"]: c for s in v["components"].values() for c in s["checks"]}


a, b = idx(v1), idx(v2)
replaced = {i for i in a if i in b and a[i] != b[i]}
added = set(b) - set(a)
removed = set(a) - set(b)
unchanged = [i for i in a if i in b and a[i] == b[i]]
comp_meta_same = all({k: v for k, v in v1["components"][c].items() if k != "checks"} == {k: v for k, v in v2["components"][c].items() if k != "checks"} for c in v1["components"])
top_same = all(v1[k] == v2[k] for k in ("tolerances_version", "status_semantics", "rules"))
order_same = all([c["id"] for c in v1["components"][k]["checks"]] == [c["id"] for c in v2["components"][k]["checks"] if c["id"] in a] for k in v1["components"])
rec(1, "exactly the approved scope changed; 73 other criteria bit-identical (all fields), component metadata/requires_files/computed/top-level rules unchanged",
    replaced == APPROVED_REPLACED and added == APPROVED_ADDED and not removed and len(unchanged) == 73 and comp_meta_same and top_same and order_same,
    dict(replaced=sorted(replaced), added=sorted(added), removed=sorted(removed), n_unchanged=len(unchanged), component_metadata_same=comp_meta_same, top_level_same=top_same, order_of_v1_checks_same=order_same))

# 2. exact names/counts
L, down = [2, 2, 3, 4, 3, 2], [1, 2, 4, 8, 4, 2]
def formula(stacks):
    return ["encoder.encoders.%d.%slayers.%d.bypass_scale" % (s, "" if down[s] == 1 else "encoder.", l) for s in stacks for l in range(L[s])]
f_a1, f_a3b = formula(range(6)), formula([2, 3, 4, 5])
keys = [row["name"] if "name" in row else list(row.values())[0] for row in csv.DictReader(open(r1 + "/state_dict_inventory.csv"))]
pat = re.compile(r"^encoder\.encoders\.\d+\.(?:encoder\.)?layers\.\d+\.bypass_scale$")
inv_dead = [k for k in keys if pat.match(k)]
inv_bypass = [k for k in keys if k.endswith(".bypass.bypass_scale")]
inv_mid = [k for k in keys if k.endswith(".bypass_mid.bypass_scale")]
st = json.load(open(r2 + "/stage_stock.json"))
raw = {arm: (st[arm]["grads_first_step"], st[arm]["update_report"]) for arm in ("A1_fp32", "A1_fp16_gradscaler", "A3a_fp32", "A3b_fp32")}
rec(2, "exact names and counts of the structurally unused bypass_scale",
    dead["A1"] == f_a1 and dead["A3b"] == f_a3b and len(f_a1) == 16 and len(f_a3b) == 12 and sorted(inv_dead) == sorted(f_a1)
    and len(inv_bypass) == 16 and len(inv_mid) == 16 and raw["A1_fp32"][0]["missing_grad_first20"] == f_a1 and raw["A1_fp16_gradscaler"][0]["missing_grad_first20"] == f_a1 and raw["A3b_fp32"][0]["missing_grad_first20"] == f_a3b,
    dict(formula_equals_listfile=dead["A1"] == f_a1, checkpoint_state_dict_keys_matching=len(inv_dead), other_bypass_keys_that_must_have_gradients=dict(bypass=len(inv_bypass), bypass_mid=len(inv_mid)),
         evidence_missing_equals_list=dict(A1_fp32=raw["A1_fp32"][0]["missing_grad_first20"] == f_a1, A1_fp16=raw["A1_fp16_gradscaler"][0]["missing_grad_first20"] == f_a1, A3b=raw["A3b_fp32"][0]["missing_grad_first20"] == f_a3b)))

# 3. no exemption for linear_pos / unexpected
new_checks = [b[i] for i in sorted(added | replaced)]
no_lin = not any("linear_pos" in n for n in dead["A1"] + dead["A3b"])
ops_ok = all(c["op"] in ("eq", "lt") for c in new_checks) and not any(isinstance(c["value"], str) for c in new_checks)
unexp0 = all(raw[k][0]["missing_grad_unexpected_n"] == 0 and raw[k][1]["not_updated_unexpected_n"] == 0 for k in raw)
lin_in_missing = [n for k in raw for n in raw[k][0]["missing_grad_first20"] if "linear_pos" in n]
rec(3, "no exemption for linear_pos or unexpected missing gradients (exact names only; no regex/wildcard in criteria; evidence has no unexpected tensor)", no_lin and ops_ok and unexp0 and not lin_in_missing,
    dict(linear_pos_in_exemption_lists=not no_lin, linear_pos_in_evidence_missing_sets=lin_in_missing, new_check_ops=sorted({c["op"] for c in new_checks}), unexpected_counts_zero=unexp0))

# 4. every remaining trainable tensor gets gradient and is updated
rows = {}
okc = True
for arm, (g, u) in raw.items():
    nd = len(dead["A1"]) if arm.startswith("A1") else (len(dead["A3b"]) if arm.startswith("A3b") else 0)
    c = (g["trainable_tensors"] - g["tensors_with_grad"] == nd and u["trainable_tensors_updated"] == g["trainable_tensors"] - nd and u["trainable_tensors_not_updated"] == nd)
    rows[arm] = dict(trainable=g["trainable_tensors"], with_grad=g["tensors_with_grad"], updated=u["trainable_tensors_updated"], not_updated=u["trainable_tensors_not_updated"], expected_dead=nd, ok=c)
    okc &= c
rec(4, "every remaining trainable tensor receives a gradient and is updated (A1 fp32/fp16, A3a, A3b)", okc, rows)

# 5. CORE-12/13/15 re-derived from raw fields (v2 semantics)
exp = {"A1_fp32": 68625511, "A1_fp16_gradscaler": 68625511, "A3b_fp32": 62129488, "A3a_fp32": 4631408}
d5 = {}
ok5 = True
for arm, n in exp.items():
    s = st[arm]
    g, u = s["grads_first_step"], s["update_report"]
    c = dict(params=s["trainable_params"] == n, nonfinite_grad0=g["tensors_nonfinite_grad"] == 0, frozen_with_grad0=g["frozen_tensors_with_grad"] == 0, frozen_unchanged=u["frozen_tensors_changed"] == 0,
             steps_finite=all(x["finite"] for x in s["steps"]), zero_grad_none=all(x["zero_grad_set_to_none_ok"] for x in s["steps"]), params_changed=any(x["params_changed_this_step"] for x in s["steps"]),
             batch_count_late=s["batch_count_base"] == 1000000)
    if arm == "A1_fp32":
        c["ckpt_roundtrip_bit_identical"] = s["checkpoint_roundtrip"]["model_state_bit_identical"] and s["checkpoint_roundtrip"]["optimizer_state_bit_identical"] and s["checkpoint_roundtrip"]["scheduler_state_equal"]
    if arm == "A1_fp16_gradscaler":
        c["gradscaler_real_update"] = s["gradscaler_real_update"] is True and s["gradscaler_skipped_steps"] == []
    d5[arm] = dict(c, all=all(c.values()))
    ok5 &= all(c.values())
# note what v1 literal semantics (zero missing gradients) would give on the same raw fields
d5["_v1_literal_missing_grad_eq_0_on_raw_A1"] = raw["A1_fp32"][0]["tensors_missing_grad"] == 0
rec(5, "CORE-12/13/15 re-derived from RAW fields (statuses not used); v1-literal 'zero missing gradient' is False on the same raw data (that is CORE-19/21)", ok5, d5)

# 6. completeness (not truncated)
d6 = {arm: dict(n_missing=g["tensors_missing_grad"], len_list=len(g["missing_grad_first20"]), n_not_updated=u["trainable_tensors_not_updated"], len_not_updated_list=len(u["not_updated_names_first20"])) for arm, (g, u) in raw.items()}
ok6 = all(v["n_missing"] == v["len_list"] < 20 and v["n_not_updated"] == v["len_not_updated_list"] < 20 for v in d6.values())
rec(6, "missing-gradient and not-updated counts equal the list lengths (< 20, so first20 is not truncated)", ok6, d6)

# 7. D-10/D-11 from raw DDP evidence
dd = json.load(open(r2 + "/stage_ddp.json"))
gs = [r["grad_sync"] for r in dd["ranks"]]
l_sum, l_ref = gs[0]["loss_sum_over_ranks"], gs[0]["loss_single_process_reference"]
d11 = abs(l_sum - l_ref) / abs(l_ref)
same_ranks = gs[0]["loss_sum_over_ranks"] == gs[1]["loss_sum_over_ranks"] and gs[0]["ddp_vs_manual_average_rel_err"] == gs[1]["ddp_vs_manual_average_rel_err"]
rec(7, "D-10/D-11 from raw DDP evidence",
    d11 < 1e-3 and abs(d11 - gs[0]["loss_rel_err"]) < 1e-12 and gs[0]["ddp_vs_manual_average_rel_err"] < 1e-5 and gs[0]["max_abs_grad_diff_between_ranks_on_sample"] == 0.0 and gs[0]["same_seed_local_loss_repeat_abs_diff"] == 0.0
    and gs[0]["grad_finite"] and gs[0]["grad_sample_norm"] > 0 and same_ranks and gs[0]["local_batch_sizes"] == [3, 2],
    dict(D11_recomputed_from_raw_losses=d11, reported=gs[0]["loss_rel_err"], D10_reported_scalar=gs[0]["ddp_vs_manual_average_rel_err"], rank_to_rank_identical_report=same_ranks,
         rank_grad_max_abs_diff=gs[0]["max_abs_grad_diff_between_ranks_on_sample"], same_seed_repeat_loss_diff=gs[0]["same_seed_local_loss_repeat_abs_diff"], grad_sample_norm=gs[0]["grad_sample_norm"],
         LIMITATION="D-11 is recomputed from the raw loss values. D-10 is the in-process measured scalar (the sampled gradient vectors themselves were not stored), so it cannot be recomputed offline; cross-checks (identical RNG repeat loss diff 0.0, rank gradients identical, finite, non-zero norm, both ranks report the same value) are consistent."))

# 8. finite / frozen / updates not loosened
ids = ["CORE-20", "CORE-22", "CORE-23", "CORE-24", "CORE-25", "CORE-12", "CORE-13", "CORE-14", "CORE-15", "CORE-16", "CORE-17", "CORE-18", "D-01", "D-02", "D-03", "D-04", "D-05", "D-06", "D-07", "D-08", "D-09"]
rec(8, "finite-gradient, frozen-integrity, update/GradScaler/checkpoint and DDP v1 criteria identical in v2 (and their raw values hold)", all(a[i] == b[i] for i in ids) and raw["A1_fp32"][0]["tensors_nonfinite_grad"] == 0 and raw["A3a_fp32"][1]["frozen_tensors_changed"] == 0 and raw["A3b_fp32"][1]["frozen_tensors_changed"] == 0,
    dict(ids_identical=all(a[i] == b[i] for i in ids), n=len(ids)))
rec(9, "disclosure: the amendment was proposed AFTER observing run_1 and run_2 (post-hoc, architecture-derived exemptions; approved conditionally by the user on 2026-11-25 for the stated scope only)", True,
    dict(proposed_after_observing=["run_1", "run_2"], approved_scope=sorted(APPROVED_REPLACED | APPROVED_ADDED)))
res = dict(label="verification of the activation conditions for criteria v2 r2", all_pass=all(r["result"] == "PASS" for r in R), conditions=R)
json.dump(res, open(out, "w"), indent=2)
for r in R:
    print(r["condition"], r["result"], r["title"][:90])
sys.exit(0 if res["all_pass"] else 1)
