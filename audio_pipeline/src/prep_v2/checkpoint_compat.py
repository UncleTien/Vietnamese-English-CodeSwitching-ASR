"""Checkpoint <-> tokenizer compatibility check, to be run ON KAGGLE (model.pt is never downloaded locally). Three DISTINCT levels (FIX-06):
  artifact : tokenizer SHA-256 / vocabulary / special ids / config.json consistency (mandatory)
  shape    : checkpoint structure and vocabulary-sized tensors (decoder embedding, joiner output) (mandatory)
  runtime  : model construction + strict state-dict load + one forward (REQUIRES_RUNTIME_VERIFICATION; never inferred from the other two)
Check status: PASS | FAIL | NOT_VERIFIED | BLOCKED. A level/overall result is PASS only when EVERY mandatory check is PASS; missing artifacts or
missing expected checksums give BLOCKED / NOT_VERIFIED, never a default PASS. `compatible` is True only for artifact+shape PASS (runtime is reported
separately as `runtime_status`). Inspects shapes only; never saves/modifies a checkpoint; no inference, no training."""
import os, json
from .util import sha256_file

EXPECT = {"vocab_size": 2000, "blank_id": 0, "sos_eos_id": 1, "unk_id": 2, "sample_rate": 16000}
REQUIRED_CONFIG_KEYS = ("model_type", "vocab_size", "sample_rate", "tokens", "bpe_model")

def shape_of(v):
    s = getattr(v, "shape", None)
    return tuple(int(x) for x in s) if s is not None else None

def _chk(status, detail=""): return {"status": status, "detail": str(detail)}

def _level(checks):
    st = [c["status"] for c in checks.values()]
    for k in ("FAIL", "BLOCKED", "NOT_VERIFIED"):
        if k in st: return k
    return "PASS"

def unwrap_state_dict(ck):
    if isinstance(ck, dict) and isinstance(ck.get("model"), dict): return ck["model"], "wrapped:{'model': state_dict}"
    if isinstance(ck, dict): return ck, "flat state_dict"
    return None, f"unsupported checkpoint object {type(ck).__name__}"

def inspect_state_dict(ck, expect=EXPECT):
    """Shape level on a loaded checkpoint object. Returns dict of checks (mandatory unless noted)."""
    V = expect["vocab_size"]; c = {}
    sd, how = unwrap_state_dict(ck)
    if sd is None:
        c["structure"] = _chk("FAIL", how); return c
    shapes = {k: shape_of(v) for k, v in sd.items() if shape_of(v) is not None}
    c["structure"] = _chk("PASS" if shapes else "FAIL", f"{how}; {len(shapes)} tensors")
    emb = next((s for k, s in shapes.items() if k.endswith("decoder.embedding.weight")), None)
    c["decoder_embedding_vocab"] = _chk("BLOCKED", "decoder.embedding.weight not found") if emb is None else _chk("PASS" if len(emb) == 2 and emb[0] == V else "FAIL", f"shape {emb}, expected [{V}, D]")
    jw = next((s for k, s in shapes.items() if "joiner.output_linear.weight" in k), None)
    c["joiner_output_vocab"] = _chk("BLOCKED", "joiner.output_linear.weight not found") if jw is None else _chk("PASS" if len(jw) == 2 and jw[0] == V else "FAIL", f"shape {jw}, expected [{V}, J]")
    jb = next((s for k, s in shapes.items() if "joiner.output_linear.bias" in k), None)
    if jb is not None:
        c["joiner_bias_matches_weight"] = _chk("PASS" if (jw is not None and jb == (jw[0],)) else "FAIL", f"bias {jb} vs weight {jw}")
    for k, s in shapes.items():
        if k.endswith(("simple_lm_proj.weight", "simple_am_proj.weight")) and "simple_lm_proj" in k:
            c["simple_lm_proj_vocab"] = _chk("PASS" if s[0] == V else "FAIL", f"{k} {s}")
    ctc = [k for k in shapes if "ctc_output" in k]
    c["ctc_head(info)"] = {"status": "PASS", "detail": ("present: " + ",".join(ctc[:2])) if ctc else "absent", "mandatory": False}
    return c

def run_check(model_path, tok_dir, config_path=None, expect_tok_sha=None, load=None, runtime_check=None, expect_model_sha=None, expect=EXPECT):
    """On Kaggle: load=lambda p: torch.load(p, map_location='cpu', weights_only=False). runtime_check(model_path) -> {'status': 'PASS'|'FAIL', 'detail': ...}
    (icefall/k2 construction + strict load; NOT provided in CP1)."""
    import sentencepiece as spm
    rep = {"model_path": model_path, "levels": {}, "mandatory_failures": [], "not_verified": []}
    art, shp = {}, {}
    # ------------- artifact level
    if not (model_path and os.path.isfile(model_path)) or os.path.getsize(model_path) == 0:
        art["model_file"] = _chk("BLOCKED", "model file missing/empty"); rep["model_sha256"] = None
    else:
        rep["model_sha256"] = sha256_file(model_path); rep["model_bytes"] = os.path.getsize(model_path)
        art["model_file"] = _chk("PASS", f"{rep['model_bytes']} bytes")
        art["model_sha256_expected"] = _chk("NOT_VERIFIED", "no expected checkpoint checksum supplied") if not expect_model_sha else _chk("PASS" if rep["model_sha256"] == expect_model_sha else "FAIL", rep["model_sha256"][:16])
        art["model_sha256_expected"]["mandatory"] = False
    bpe, tok = os.path.join(tok_dir, "bpe.model"), os.path.join(tok_dir, "tokens.txt")
    if not (os.path.isfile(bpe) and os.path.isfile(tok)):
        art["tokenizer_files"] = _chk("BLOCKED", "bpe.model/tokens.txt missing")
    else:
        art["tokenizer_files"] = _chk("PASS")
        sp = spm.SentencePieceProcessor(model_file=bpe)
        rep["tokenizer"] = {"bpe_model_sha256": sha256_file(bpe), "tokens_txt_sha256": sha256_file(tok), "vocab_size": sp.get_piece_size(), "unk_id": sp.unk_id(),
                            "blank_piece": sp.id_to_piece(0), "sos_eos_piece": sp.id_to_piece(1), "unk_piece": sp.id_to_piece(sp.unk_id())}
        t = rep["tokenizer"]
        if not expect_tok_sha:
            art["tokenizer_sha256"] = _chk("NOT_VERIFIED", "no expected tokenizer checksum supplied")
        else:
            ok = t["bpe_model_sha256"] == expect_tok_sha.get("bpe") and t["tokens_txt_sha256"] == expect_tok_sha.get("tokens")
            art["tokenizer_sha256"] = _chk("PASS" if ok else "FAIL", "bpe+tokens match expected" if ok else "tokenizer checksum differs from the audited artifact")
        lines = [l.rstrip("\n").rsplit(" ", 1) for l in open(tok, encoding="utf-8")]
        ok = len(lines) == t["vocab_size"] and all(sp.id_to_piece(i) == p and int(n) == i for i, (p, n) in enumerate(lines))
        art["tokens_txt_matches_model"] = _chk("PASS" if ok else "FAIL", f"{len(lines)} lines vs vocab {t['vocab_size']}")
        art["vocab_size"] = _chk("PASS" if t["vocab_size"] == expect["vocab_size"] else "FAIL", t["vocab_size"])
        art["blank_id_0_is_<blk>"] = _chk("PASS" if t["blank_piece"] == "<blk>" else "FAIL", t["blank_piece"])
        art["sos_eos_id_1"] = _chk("PASS" if t["sos_eos_piece"] == "<sos/eos>" else "FAIL", t["sos_eos_piece"])
        art["unk_id_2"] = _chk("PASS" if t["unk_id"] == expect["unk_id"] and t["unk_piece"] == "<unk>" else "FAIL", f"{t['unk_id']} {t['unk_piece']}")
    if not (config_path and os.path.isfile(config_path)):
        art["config_json"] = _chk("BLOCKED", "config.json missing")
    else:
        try:
            c = json.load(open(config_path, encoding="utf-8")); rep["config_json"] = {k: c.get(k) for k in REQUIRED_CONFIG_KEYS + ("num_parameters", "architectures")}
            miss = [k for k in REQUIRED_CONFIG_KEYS if k not in c]
            art["config_required_keys"] = _chk("FAIL" if miss else "PASS", f"missing {miss}" if miss else "ok")
            vs = rep.get("tokenizer", {}).get("vocab_size")
            art["config_vocab_matches_tokenizer"] = _chk("NOT_VERIFIED", "tokenizer unavailable") if vs is None else _chk("PASS" if c.get("vocab_size") == vs else "FAIL", f"config {c.get('vocab_size')} vs tokenizer {vs}")
            art["config_sample_rate"] = _chk("PASS" if c.get("sample_rate") == expect["sample_rate"] else "FAIL", c.get("sample_rate"))
        except Exception as e:
            art["config_json"] = _chk("FAIL", "unreadable: " + type(e).__name__)
    # ------------- shape level
    if load is None or art.get("model_file", {}).get("status") != "PASS":
        shp["checkpoint_load"] = _chk("BLOCKED", "checkpoint not loaded (no loader or model file missing)")
    else:
        try:
            ck = load(model_path); shp = inspect_state_dict(ck, expect)
        except Exception as e:
            shp["checkpoint_load"] = _chk("FAIL", "load error: " + type(e).__name__ + ": " + str(e)[:100])
    # ------------- runtime level
    if runtime_check is None:
        rt = {"status": "NOT_VERIFIED", "detail": "REQUIRES_RUNTIME_VERIFICATION: icefall/k2 model construction, strict load and a forward pass were not executed"}
    else:
        try: rt = runtime_check(model_path)
        except Exception as e: rt = {"status": "FAIL", "detail": type(e).__name__ + ": " + str(e)[:100]}
    mand = lambda d: {k: v for k, v in d.items() if v.get("mandatory", True)}
    rep["levels"] = {"artifact": {"status": _level(mand(art)), "checks": art}, "shape": {"status": _level(mand(shp)), "checks": shp}, "runtime": rt}
    for lv in ("artifact", "shape"):
        for k, v in mand(rep["levels"][lv]["checks"]).items():
            if v["status"] == "FAIL": rep["mandatory_failures"].append(f"{lv}.{k}")
            elif v["status"] in ("BLOCKED", "NOT_VERIFIED"): rep["not_verified"].append(f"{lv}.{k}:{v['status']}")
    a, s = rep["levels"]["artifact"]["status"], rep["levels"]["shape"]["status"]
    if "FAIL" in (a, s): overall = "FAIL"
    elif "BLOCKED" in (a, s): overall = "BLOCKED"
    elif "NOT_VERIFIED" in (a, s): overall = "NOT_VERIFIED"
    elif rt["status"] == "PASS": overall = "PASS"
    elif rt["status"] == "FAIL": overall = "FAIL"
    else: overall = "ARTIFACT_AND_SHAPE_PASS__RUNTIME_NOT_VERIFIED"
    rep["overall_status"] = overall
    rep["compatible"] = overall in ("PASS", "ARTIFACT_AND_SHAPE_PASS__RUNTIME_NOT_VERIFIED")        # runtime must be reported separately via runtime_status
    rep["runtime_status"] = rt["status"]
    rep["training_data_loader_contract"] = {"source": "testftgipformer.ipynb C84/C85 (read, not executed)",
        "format": "CSV with columns id,audio_path,text,duration,token_count; WAV 16 kHz (asserted), mono (mean if 2-D); text already normalised UPPER; "
                  "no <unk> allowed (asserted); 80-bin Kaldi fbank dither=0; batch size 1 in the mini run; notebook-selected durations 2-12 s are a TRAINING-TIME filter, not an eligibility rule",
        "adapter": "prep_v2.export.export_training_csv (writes exactly these columns)", "lhotse": "NOT used by the audited notebook; not assumed"}
    return rep
