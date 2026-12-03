"""CP3.2 parameter-scope simulation on the REAL checkpoint (no optimizer, no weight update).
Usage: python cp3_scope.py --icefall DIR --ckpt model.pt --out OUTDIR
"""
import argparse
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp3_lib as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icefall", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from cp3_build import build_model

    sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)["model"]
    model, _, _ = build_model(a.icefall, use_ctc=True)  # keep the CTC head so it can be counted
    model.load_state_dict(sd, strict=True)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rows = L.scope_report(model)
    L.write_csv(os.path.join(a.out, "parameter_scope_report.csv"), rows)
    after = model.state_dict()
    unchanged = all(torch.equal(before[k], after[k]) for k in before)
    names, hist = L.encoder_linear_param_names(model)
    comp = OrderedDict()
    for n, p in model.named_parameters():
        comp[L.component_of(n)] = comp.get(L.component_of(n), 0) + p.numel()
    enc_total = sum(v for k, v in comp.items() if k.startswith("encoder."))
    a3c = sum(dict(model.named_parameters())[n].numel() for n in names)
    L.write_json(os.path.join(a.out, "parameter_scope_extra.json"), OrderedDict(
        weights_unchanged_after_flag_simulation=unchanged,
        total_params_with_ctc=sum(p.numel() for p in model.parameters()),
        component_params=comp,
        encoder_params_excluding_embed=enc_total,
        a3c_linear_param_tensors=len(names), a3c_linear_class_histogram=dict(hist),
        a3c_linear_params=a3c, a3c_share_of_encoder_pct=round(100.0 * a3c / enc_total, 3),
        a3c_definition=("params of modules under 'encoder.' that are torch.nn.Linear (icefall ScaledLinear returns "
                        "nn.Linear) or class in %s; excludes depthwise conv, BiasNorm scales, bypass scales, "
                        "downsample bias, and encoder_embed" % (L.LINEAR_LIKE_NAMES,)),
        scope_policy=OrderedDict(
            A1="all RNN-T params trainable (incl. simple_am_proj/simple_lm_proj); ctc_output only if ctc_trainable",
            A3a="decoder (prediction network) + joiner (+ simple_am_proj/simple_lm_proj when proj trainable)",
            A3b="freeze encoder_embed + encoder.encoders[0:N); train stacks >= N + encoder.downsample_output + "
                "decoder + joiner (+proj)",
            A3c_enc="encoder linear layers only (see a3c_definition); heads, proj, embed, ctc frozen",
            A3c_heads="A3c_enc + decoder + joiner (+proj)",
            simple_am_proj_simple_lm_proj=("used only inside the pruned-loss 'simple loss' to get pruning ranges; "
                                           "not used at inference. Reported with and without."),
            ctc_head=("ctc_output frozen/absent in every scope unless auxiliary CTC loss is enabled (not in this "
                      "task); the 'trainable' variant is reported for reference only")),
    ))
    print("rows:", len(rows), "| weights unchanged:", unchanged, "| A3c share of encoder %:",
          round(100.0 * a3c / enc_total, 3))


if __name__ == "__main__":
    main()
