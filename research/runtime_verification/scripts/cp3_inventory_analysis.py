#!/usr/bin/env python3
"""Module-type / per-stack parameter analysis from the REAL checkpoint inventory (state_dict_inventory.csv).
Read-only; no model, no torch. Usage: python3 cp3_inventory_analysis.py INVENTORY.csv OUT_DIR
"""
import csv
import json
import os
import re
import sys
from collections import OrderedDict, defaultdict

inv = list(csv.DictReader(open(sys.argv[1])))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)

STACK = re.compile(r"^encoder\.encoders\.(\d+)\.")


def category(name):
    m = STACK.match(name)
    if not m:
        top = name.split(".")[0]
        return ("other:" + top) if not name.startswith("encoder.downsample_output") else "encoder.downsample_output"
    rest = name[m.end():]
    rest = re.sub(r"^encoder\.", "", rest)
    if rest.startswith("downsample") or rest.startswith("out_combiner"):
        return "stack_downsample_combiner"
    rest = re.sub(r"^layers\.\d+\.", "", rest)
    if rest.startswith("self_attn_weights"):
        return "attn_weights(in_proj+linear_pos)"
    if rest.startswith(("self_attn1", "self_attn2")):
        return "attn_value(self_attn1/2 in/out_proj)"
    if rest.startswith("nonlin_attention"):
        return "nonlin_attention"
    if rest.startswith("feed_forward"):
        return "feed_forward"
    if rest.startswith("conv_module") and "depthwise_conv" in rest:
        return "conv_module.depthwise_conv"
    if rest.startswith("conv_module"):
        return "conv_module.linear(in/out_proj)"
    if rest.startswith(("norm.", "bypass")) or rest.endswith("bypass_scale"):
        return "norm_and_bypass_scales"
    return "unclassified:" + rest.split(".")[0]


def stack(name):
    m = STACK.match(name)
    return "stack%s" % m.group(1) if m else "-"


tab = defaultdict(lambda: defaultdict(int))
unclassified = set()
for r in inv:
    c, s, n = category(r["name"]), stack(r["name"]), int(r["numel"])
    tab[s][c] += n
    if c.startswith("unclassified"):
        unclassified.add(r["name"])
cats = sorted({c for s in tab.values() for c in s})
rows = []
for s in sorted(tab):
    tot = sum(tab[s].values())
    for c in cats:
        if tab[s].get(c):
            rows.append(OrderedDict(stack=s, category=c, params=tab[s][c], pct_of_stack=round(100.0 * tab[s][c] / tot, 3)))
with open(os.path.join(out, "module_inventory_by_stack.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

enc = defaultdict(int)
for s in tab:
    if s.startswith("stack"):
        for c, v in tab[s].items():
            enc[c] += v
enc_total = sum(enc.values())

# linear weights (2-D tensors under encoder./decoder./joiner./proj) for LoRA/SVD sizing
lin = []
for r in inv:
    shp = [int(x) for x in r["shape"].split("x")] if r["shape"] else []
    if r["name"].endswith(".weight") and len(shp) == 2 and not r["name"].startswith("encoder_embed"):
        lin.append((r["name"], shp[0], shp[1], stack(r["name"]), category(r["name"])))
per_stack = defaultdict(lambda: dict(n_linear=0, params=0, sum_out_plus_in=0))
for name, o, i, s, c in lin:
    d = per_stack[s]
    d["n_linear"] += 1
    d["params"] += o * i
    d["sum_out_plus_in"] += o + i
lin_rows = [OrderedDict(name=n, out=o, inp=i, stack=s, category=c, params=o * i, lora_params_per_unit_rank=o + i, full_rank=min(o, i))
            for n, o, i, s, c in lin]
with open(os.path.join(out, "linear_weight_inventory.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(lin_rows[0]))
    w.writeheader()
    w.writerows(lin_rows)
summary = OrderedDict(
    encoder_total_excluding_embed=enc_total,
    encoder_by_category=OrderedDict((c, OrderedDict(params=v, pct=round(100.0 * v / enc_total, 3))) for c, v in sorted(enc.items(), key=lambda kv: -kv[1])),
    linear_weights_per_group=OrderedDict((s, dict(v)) for s, v in sorted(per_stack.items())),
    n_linear_weight_tensors=len(lin), unclassified_tensors=sorted(unclassified),
    note="categories derived from tensor NAMES in the real checkpoint inventory; 2-D '.weight' tensors counted as linear (conv weights are >2-D)")
with open(os.path.join(out, "module_inventory_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary["encoder_by_category"], indent=1))
print("unclassified:", summary["unclassified_tensors"])
