"""CP3.2 checkpoint structure + architecture verification (CPU only, read-only on the checkpoint).

Usage: python cp3_verify_checkpoint.py --icefall DIR --ckpt model.pt --tokens tokens.txt --bpe bpe.model --out OUTDIR
Never silently ignores missing/unexpected keys: every load attempt records the exact key lists.
"""
import argparse
import os
import sys
import traceback
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp3_lib as L  # noqa: E402


def try_load(model, sd, strict, label):
    rec = OrderedDict(label=label, strict=strict, n_state_keys_offered=len(sd))
    try:
        res = model.load_state_dict(sd, strict=strict)
        rec["ok"] = True
        rec["missing_keys"] = list(res.missing_keys)
        rec["unexpected_keys"] = list(res.unexpected_keys)
    except Exception as e:  # noqa
        rec["ok"] = False
        rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:1500])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icefall", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--bpe", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from cp3_build import build_model

    res = OrderedDict(status="RUNNING")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    top = OrderedDict()
    for k, v in ck.items():
        if isinstance(v, dict):
            top[k] = "dict(len=%d)" % len(v)
        elif isinstance(v, (list, tuple)):
            top[k] = "%s(len=%d)" % (type(v).__name__, len(v))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            top[k] = repr(v)[:200]
        else:
            top[k] = type(v).__name__
    res["checkpoint_top_level"] = top
    sd = ck["model"]
    shapes = OrderedDict((k, tuple(v.shape)) for k, v in sd.items())
    dtypes = OrderedDict((k, str(v.dtype)) for k, v in sd.items())
    res["state_dict_summary"] = L.summarize_shapes(shapes, dtypes)
    res["non_float32_tensors"] = [k for k, d in dtypes.items() if d != "torch.float32"]
    L.write_csv(os.path.join(a.out, "state_dict_inventory.csv"), [
        OrderedDict(name=k, shape="x".join(map(str, shapes[k])), dtype=dtypes[k],
                    numel=int(sd[k].numel()), component=L.component_of(k)) for k in sd])

    # tokenizer / ids
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=a.bpe)
    toks = [l.rstrip("\n").rsplit(" ", 1) for l in open(a.tokens, encoding="utf-8")]
    tok_map = {int(i): t for t, i in toks}
    res["tokenizer"] = OrderedDict(
        sp_vocab_size=sp.get_piece_size(), sp_unk_id=sp.unk_id(), sp_piece_0=sp.id_to_piece(0),
        sp_piece_1=sp.id_to_piece(1), sp_piece_2=sp.id_to_piece(2),
        tokens_txt_lines=len(toks), tokens_txt_id0=tok_map.get(0), tokens_txt_id2=tok_map.get(2),
        blank_id_from_tokens_txt=[i for i, t in tok_map.items() if t == "<blk>"],
        unk_id_from_tokens_txt=[i for i, t in tok_map.items() if t == "<unk>"])
    blank = res["tokenizer"]["blank_id_from_tokens_txt"]
    unk = res["tokenizer"]["unk_id_from_tokens_txt"]

    inferred = L.infer_architecture(shapes)
    res["inferred_from_checkpoint_shapes"] = inferred
    extra = {"total_params_with_ctc": res["state_dict_summary"]["total_params"],
             "state_keys_with_ctc": len(sd),
             "blank_id": blank[0] if len(blank) == 1 else None,
             "unk_id": unk[0] if len(unk) == 1 else None,
             "vocab_size_tokens_txt": len(toks)}
    res["comparison_vs_expected"] = L.compare_expected(inferred, extra)
    comp = res["state_dict_summary"]["by_top_component"]
    res["component_param_comparison"] = [
        OrderedDict(component=k, expected=v, observed=comp.get(k),
                    status="VERIFIED" if comp.get(k) == v else "MISMATCH")
        for k, v in L.EXPECTED["component_params"].items()]

    # model construction + loading (CTC head policies)
    loads = []
    try:
        m_r, params_r, diffs = build_model(a.icefall, use_ctc=False)
        res["model_rnnt_only"] = OrderedDict(
            params=sum(p.numel() for p in m_r.parameters()), state_keys=len(m_r.state_dict()),
            config_diffs_vs_icefall_defaults=diffs)
        ctc_keys = [k for k in sd if k.startswith("ctc_output.")]
        filt = OrderedDict((k, v) for k, v in sd.items() if not k.startswith("ctc_output."))
        res["ctc_keys_filtered_for_rnnt_only"] = ctc_keys
        res["ctc_filter_reason"] = ("model built with use_ctc=False has no ctc_output module; strict load of the full "
                                    "checkpoint would raise on these keys. They are filtered for the RNN-T-only "
                                    "configuration and are NOT lost: the use_ctc=True load below keeps them.")
        loads.append(try_load(m_r, sd, False, "rnnt_only_model__full_ckpt__strict=False (records exact missing/unexpected)"))
        m_r2, _, _ = build_model(a.icefall, use_ctc=False)
        loads.append(try_load(m_r2, filt, True, "rnnt_only_model__ctc_keys_filtered__strict=True"))
        m_c, params_c, _ = build_model(a.icefall, use_ctc=True)
        res["model_with_ctc"] = OrderedDict(params=sum(p.numel() for p in m_c.parameters()),
                                            state_keys=len(m_c.state_dict()))
        loads.append(try_load(m_c, sd, True, "ctc_kept_model__full_ckpt__strict=True"))
        # value-level check: loaded tensors equal checkpoint tensors
        bad = [k for k, v in m_c.state_dict().items() if k in sd and not torch.equal(v, sd[k])]
        res["value_equality_after_ctc_kept_load"] = {"mismatching_tensors": bad[:20], "n_mismatch": len(bad)}
        ms = {k: tuple(v.shape) for k, v in m_c.state_dict().items()}
        res["shape_diff_model_vs_ckpt"] = [
            [k, list(ms[k]), list(shapes[k])] for k in ms if k in shapes and ms[k] != shapes[k]]
        res["key_diff_model_vs_ckpt"] = {"missing_in_ckpt": sorted(set(ms) - set(shapes)),
                                         "unexpected_in_ckpt": sorted(set(shapes) - set(ms))}
    except Exception as e:  # noqa
        res["build_or_load_error"] = "%s: %s" % (type(e).__name__, str(e)[:1500])
        res["build_or_load_traceback"] = traceback.format_exc()[-3000:]
    res["load_attempts"] = loads
    ok_r = any(l["label"].startswith("rnnt_only_model__ctc_keys_filtered") and l.get("ok") for l in loads)
    ok_c = any(l["label"].startswith("ctc_kept_model") and l.get("ok") for l in loads)
    res["strict_load_rnnt_only_filtered_ok"] = ok_r
    res["strict_load_ctc_kept_ok"] = ok_c
    res["any_comparison_mismatch"] = any(r["status"] == "MISMATCH" for r in res["comparison_vs_expected"]) or any(
        r["status"] == "MISMATCH" for r in res["component_param_comparison"])
    res["status"] = "DONE"
    L.write_json(os.path.join(a.out, "checkpoint_verification_raw.json"), res)
    print("strict_load_rnnt_only_filtered_ok:", ok_r, "| strict_load_ctc_kept_ok:", ok_c,
          "| mismatch:", res["any_comparison_mismatch"])


if __name__ == "__main__":
    main()
