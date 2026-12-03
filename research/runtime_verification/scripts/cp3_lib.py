"""CP3 runtime-verification helpers (pure Python / torch only; no icefall, no k2).

Used (a) by the Kaggle notebook scripts and (b) by local unit tests.
Nothing here downloads data, trains, or updates weights.
"""
import csv
import hashlib
import json
import os
import re
from collections import Counter, OrderedDict, defaultdict

STACK_RE = re.compile(r"^encoder\.encoders\.(\d+)\.")
LAYER_RE = re.compile(r"\.layers\.(\d+)\.")

# Expected values to compare against. Sources: architecture_compatibility.md (CP2.1),
# HF config.json (num_parameters), notebook saved outputs (testftgipformer.ipynb C56/C69).
EXPECTED = OrderedDict(
    num_encoder_stacks=6,
    layers_per_stack=[2, 2, 3, 4, 3, 2],
    encoder_dim_per_stack=[192, 256, 384, 512, 384, 256],
    downsampling_per_stack=[1, 2, 4, 8, 4, 2],
    feedforward_dim_per_stack=[512, 768, 1024, 1536, 1024, 768],
    cnn_kernel_per_stack=[31, 31, 15, 15, 15, 31],
    output_downsampling=2,
    context_size=2,
    vocab_size=2000,
    blank_id=0,
    unk_id=2,
    decoder_dim=512,
    joiner_dim=512,
    ctc_head_present=True,
    total_params_with_ctc=69651511,
    total_params_rnnt_only=68625511,
    state_keys_with_ctc=745,
    state_keys_rnnt_only=743,
    component_params={
        "encoder_embed": 611953,
        "encoder": 63382150,
        "decoder": 1028096,
        "joiner": 1551312,
        "simple_am_proj": 1026000,
        "simple_lm_proj": 1026000,
        "ctc_output": 1026000,
    },
)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=False)
        f.write("\n")


def component_of(name):
    """Top-level component for a parameter/state key; encoder split by stack."""
    m = STACK_RE.match(name)
    if m:
        return "encoder.stack%s" % m.group(1)
    if name.startswith("encoder.downsample_output"):
        return "encoder.downsample_output"
    return name.split(".")[0]


def top_component(name):
    return name.split(".")[0]


def summarize_shapes(shapes, dtypes=None):
    """shapes: dict name -> tuple. Returns totals by component / stack / dtype."""
    from math import prod

    by_top = Counter()
    by_comp = Counter()
    for n, s in shapes.items():
        k = prod(s) if len(s) else 1
        by_top[top_component(n)] += k
        by_comp[component_of(n)] += k
    out = {
        "n_tensors": len(shapes),
        "total_params": sum(by_top.values()),
        "by_top_component": dict(by_top),
        "by_component": dict(sorted(by_comp.items())),
    }
    if dtypes:
        out["dtype_histogram"] = dict(Counter(dtypes.values()))
    return out


def infer_architecture(shapes):
    """Infer architecture facts from state_dict shapes only (no model build).

    Every value is DERIVED FROM KEYS/SHAPES of whatever dict is passed in; the caller
    labels the dict's origin (real checkpoint vs fixture).
    """
    inf = OrderedDict()
    stack_layers = defaultdict(set)
    for n in shapes:
        m = STACK_RE.match(n)
        if m:
            lm = LAYER_RE.search(n)
            if lm:
                stack_layers[int(m.group(1))].add(int(lm.group(1)))
    idx = sorted(stack_layers)
    inf["num_encoder_stacks"] = len(idx)
    inf["layers_per_stack"] = [len(stack_layers[i]) for i in idx]

    def first(i, suffix_regex):
        rx = re.compile(r"^encoder\.encoders\.%d\..*%s$" % (i, suffix_regex))
        for n in shapes:
            if rx.match(n):
                return shapes[n]
        return None

    dims, ff, kern, ds, heads_raw = [], [], [], [], []
    for i in idx:
        b = first(i, r"layers\.0\.bypass_scale")
        dims.append(b[0] if b else None)
        f = first(i, r"layers\.0\.feed_forward2\.in_proj\.weight")
        ff.append(f[0] if f else None)
        c = first(i, r"layers\.0\.conv_module1\.depthwise_conv\.weight")
        kern.append(c[-1] if c else None)
        d = shapes.get("encoder.encoders.%d.downsample.bias" % i)
        ds.append(d[0] if d else 1)
        h = first(i, r"layers\.0\.self_attn_weights\.in_proj\.weight")
        heads_raw.append(h[0] if h else None)
    inf["encoder_dim_per_stack"] = dims
    inf["feedforward_dim_per_stack"] = ff
    inf["cnn_kernel_per_stack"] = kern
    inf["downsampling_per_stack"] = ds
    inf["self_attn_in_proj_rows_per_stack"] = heads_raw  # = heads*(2*query_head_dim+pos_head_dim)
    do = shapes.get("encoder.downsample_output.bias")
    inf["output_downsampling"] = do[0] if do else None
    emb = [n for n in shapes if n.startswith("encoder_embed.")]
    inf["encoder_embed_tensors"] = len(emb)
    inf["encoder_embed_out_weight_shape"] = list(shapes.get("encoder_embed.out.weight", [])) or None

    dw = shapes.get("decoder.conv.weight")
    inf["context_size"] = dw[-1] if dw else None
    de = shapes.get("decoder.embedding.weight")
    inf["decoder_vocab_size"] = de[0] if de else None
    inf["decoder_dim"] = de[1] if de else None
    jo = shapes.get("joiner.output_linear.weight")
    inf["joiner_output_shape"] = list(jo) if jo else None
    ep = shapes.get("joiner.encoder_proj.weight")
    inf["joiner_encoder_proj_shape"] = list(ep) if ep else None
    dp = shapes.get("joiner.decoder_proj.weight")
    inf["joiner_decoder_proj_shape"] = list(dp) if dp else None
    inf["joiner_dim"] = jo[1] if jo else None
    for k in ("simple_am_proj", "simple_lm_proj"):
        s = shapes.get(k + ".weight")
        inf[k + "_shape"] = list(s) if s else None
    cw = shapes.get("ctc_output.1.weight")
    inf["ctc_head_present"] = cw is not None
    inf["ctc_output_shape"] = list(cw) if cw else None
    inf["ctc_keys"] = sorted(n for n in shapes if n.startswith("ctc_output."))
    return inf


def compare_expected(inferred, observed_extra=None):
    """Return list of dict(item, expected, observed, status) with status in
    VERIFIED / MISMATCH / NOT_VERIFIED. NOT_VERIFIED when observed is None."""
    rows = []

    def add(item, expected, observed):
        if observed is None or (isinstance(observed, list) and any(v is None for v in observed)):
            st = "NOT_VERIFIED"
        else:
            st = "VERIFIED" if expected == observed else "MISMATCH"
        rows.append(OrderedDict(item=item, expected=expected, observed=observed, status=st))

    E = EXPECTED
    add("num_encoder_stacks", E["num_encoder_stacks"], inferred.get("num_encoder_stacks"))
    add("layers_per_stack", E["layers_per_stack"], inferred.get("layers_per_stack"))
    add("encoder_dim_per_stack", E["encoder_dim_per_stack"], inferred.get("encoder_dim_per_stack"))
    add("downsampling_per_stack", E["downsampling_per_stack"], inferred.get("downsampling_per_stack"))
    add("feedforward_dim_per_stack(ff2)", E["feedforward_dim_per_stack"], inferred.get("feedforward_dim_per_stack"))
    add("cnn_kernel_per_stack", E["cnn_kernel_per_stack"], inferred.get("cnn_kernel_per_stack"))
    add("output_downsampling", E["output_downsampling"], inferred.get("output_downsampling"))
    add("context_size", E["context_size"], inferred.get("context_size"))
    add("decoder_vocab_size", E["vocab_size"], inferred.get("decoder_vocab_size"))
    add("decoder_dim", E["decoder_dim"], inferred.get("decoder_dim"))
    add("joiner_dim", E["joiner_dim"], inferred.get("joiner_dim"))
    add("joiner_output_shape", [E["vocab_size"], E["joiner_dim"]], inferred.get("joiner_output_shape"))
    add("simple_am_proj_shape", [E["vocab_size"], 512], inferred.get("simple_am_proj_shape"))
    add("simple_lm_proj_shape", [E["vocab_size"], 512], inferred.get("simple_lm_proj_shape"))
    add("ctc_head_present", E["ctc_head_present"], inferred.get("ctc_head_present"))
    add("ctc_output_shape", [E["vocab_size"], 512], inferred.get("ctc_output_shape"))
    for k, v in (observed_extra or {}).items():
        exp = {
            "total_params_with_ctc": E["total_params_with_ctc"],
            "state_keys_with_ctc": E["state_keys_with_ctc"],
            "blank_id": E["blank_id"],
            "unk_id": E["unk_id"],
            "vocab_size_tokens_txt": E["vocab_size"],
        }.get(k)
        if exp is not None:
            add(k, exp, v)
    return rows


# ----------------------------------------------------------------- scopes
LINEAR_LIKE_NAMES = ("ActivationDropoutAndLinear", "LinearWithAuxLoss")


def encoder_linear_param_names(model):
    """Parameter names of 'linear layers' inside model.encoder (excl. encoder_embed).

    Definition: modules that are torch.nn.Linear (includes icefall ScaledLinear) or whose class
    name is in LINEAR_LIKE_NAMES (ActivationDropoutAndLinear holds weight/bias directly).
    Returns (names:set, class_histogram:Counter).
    """
    import torch.nn as nn

    names, hist = set(), Counter()
    for mn, m in model.named_modules():
        if not mn.startswith("encoder."):
            continue
        if isinstance(m, nn.Linear) or type(m).__name__ in LINEAR_LIKE_NAMES:
            hist[type(m).__name__] += 1
            for pn, _ in m.named_parameters(recurse=False):
                names.add("%s.%s" % (mn, pn))
    return names, hist


def _proj_names():
    return ("simple_am_proj.", "simple_lm_proj.")


def scope_trainable_names(model, scope, include_proj=True, frozen_low_stacks=2, ctc_trainable=False):
    """Set of parameter names that would have requires_grad=True in `scope`.

    scope: 'A1' full FT | 'A3a' PN+joiner | 'A3b' freeze embed + low stacks |
           'A3c_enc' encoder linear layers only | 'A3c_heads' A3c + PN + joiner (+proj).
    ctc_trainable: whether ctc_output.* (if present in the model) is trainable (only meaningful
    when an auxiliary CTC loss would be used; NOT used in this task).
    """
    all_names = [n for n, _ in model.named_parameters()]
    proj = set(n for n in all_names if n.startswith(_proj_names()))
    head = set(n for n in all_names if n.startswith(("decoder.", "joiner.")))
    ctc = set(n for n in all_names if n.startswith("ctc_output."))
    if scope == "A1":
        t = set(all_names) - ctc
        if not include_proj:
            t -= proj
    elif scope == "A3a":
        t = set(head) | (proj if include_proj else set())
    elif scope == "A3b":
        t = set()
        for n in all_names:
            m = STACK_RE.match(n)
            if m and int(m.group(1)) >= frozen_low_stacks:
                t.add(n)
            elif n.startswith("encoder.downsample_output"):
                t.add(n)
        t |= head | (proj if include_proj else set())
    elif scope == "A3c_enc":
        t, _ = encoder_linear_param_names(model)
    elif scope == "A3c_heads":
        t, _ = encoder_linear_param_names(model)
        t = set(t) | head | (proj if include_proj else set())
    else:
        raise ValueError(scope)
    if ctc_trainable:
        t |= ctc
    return t


def apply_scope(model, trainable_names):
    """Set requires_grad flags (no weight update). Returns (trainable, frozen)."""
    tr = fr = 0
    for n, p in model.named_parameters():
        flag = n in trainable_names
        p.requires_grad_(flag)
        if flag:
            tr += p.numel()
        else:
            fr += p.numel()
    return tr, fr


def scope_configs():
    cfgs = []
    for proj in (True, False):
        cfgs.append(dict(scope="A1", include_proj=proj, frozen_low_stacks=None))
        cfgs.append(dict(scope="A3a", include_proj=proj, frozen_low_stacks=None))
        for n in (2, 3):
            cfgs.append(dict(scope="A3b", include_proj=proj, frozen_low_stacks=n))
        cfgs.append(dict(scope="A3c_heads", include_proj=proj, frozen_low_stacks=None))
    cfgs.append(dict(scope="A3c_enc", include_proj=True, frozen_low_stacks=None))
    return cfgs


def scope_report(model, ctc_variants=("absent_or_frozen", "trainable")):
    """Long-form rows for parameter_scope_report.csv. Applies requires_grad flags to read
    back counts, then restores all-True. No optimizer, no weight change."""
    has_ctc = any(n.startswith("ctc_output.") for n, _ in model.named_parameters())
    total = sum(p.numel() for p in model.parameters())
    rows = []
    comp_total = Counter()
    for n, p in model.named_parameters():
        comp_total[component_of(n)] += p.numel()
    for cfg in scope_configs():
        for cv in ctc_variants:
            if cv == "trainable" and not has_ctc:
                continue
            tn = scope_trainable_names(
                model, cfg["scope"], cfg["include_proj"], cfg["frozen_low_stacks"] or 2,
                ctc_trainable=(cv == "trainable"),
            )
            tr, fr = apply_scope(model, tn)
            assert tr + fr == total
            by_comp = Counter()
            for n, p in model.named_parameters():
                if p.requires_grad:
                    by_comp[component_of(n)] += p.numel()
            base = OrderedDict(
                scope=cfg["scope"],
                frozen_low_stacks=cfg["frozen_low_stacks"] if cfg["frozen_low_stacks"] else "",
                proj_policy="proj_trainable" if cfg["include_proj"] else "proj_frozen",
                ctc_policy=("model_has_ctc_head_" + cv) if has_ctc else "model_without_ctc_head",
            )
            rows.append(OrderedDict(base, component="__TOTAL__", total_params=total, trainable_params=tr,
                                    frozen_params=fr, trainable_pct=round(100.0 * tr / total, 4)))
            for comp in sorted(comp_total):
                t = by_comp.get(comp, 0)
                rows.append(OrderedDict(base, component=comp, total_params=comp_total[comp], trainable_params=t,
                                        frozen_params=comp_total[comp] - t,
                                        trainable_pct=round(100.0 * t / comp_total[comp], 4)))
    for p in model.parameters():
        p.requires_grad_(True)
    return rows


def write_csv(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
