"""Local unit tests for cp3_lib (fixtures only; NOT Kaggle, NOT the real checkpoint)."""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import cp3_lib as L  # noqa: E402

torch = pytest.importorskip("torch")
nn = torch.nn


@pytest.fixture(scope="module")
def shapes():
    d = json.load(open(os.path.join(HERE, "fixtures", "dry_run_state_keys.json")))
    return {k["name"]: tuple(k["shape"]) for k in d["keys"]}


def test_fixture_matches_known_counts(shapes):
    s = L.summarize_shapes(shapes)
    assert s["n_tensors"] == 745
    assert s["total_params"] == 69651511
    for k, v in L.EXPECTED["component_params"].items():
        assert s["by_top_component"][k] == v


def test_infer_architecture_all_verified(shapes):
    inf = L.infer_architecture(shapes)
    rows = L.compare_expected(inf, {"total_params_with_ctc": 69651511, "state_keys_with_ctc": 745,
                                    "blank_id": 0, "unk_id": 2, "vocab_size_tokens_txt": 2000})
    assert [r["item"] for r in rows if r["status"] != "VERIFIED"] == []
    assert inf["ctc_keys"] == ["ctc_output.1.bias", "ctc_output.1.weight"]


def test_mismatch_and_not_verified_are_reported(shapes):
    bad = dict(shapes)
    bad["decoder.conv.weight"] = (512, 4, 3)  # context size 3
    del bad["ctc_output.1.weight"], bad["ctc_output.1.bias"]
    rows = {r["item"]: r["status"] for r in L.compare_expected(L.infer_architecture(bad))}
    assert rows["context_size"] == "MISMATCH"
    assert rows["ctc_head_present"] == "MISMATCH"
    assert rows["ctc_output_shape"] == "NOT_VERIFIED"
    empty = {r["item"]: r["status"] for r in L.compare_expected(L.infer_architecture({}))}
    assert empty["num_encoder_stacks"] == "MISMATCH"  # zero stacks is a real (wrong) observation
    assert empty["encoder_dim_per_stack"] in ("VERIFIED", "MISMATCH")


class Toy(nn.Module):
    """Toy model with the same top-level naming as AsrModel."""

    def __init__(self, ctc=True):
        super().__init__()
        self.encoder_embed = nn.Sequential(nn.Linear(4, 4))
        self.encoder = nn.Module()
        self.encoder.encoders = nn.ModuleList()
        for _ in range(4):
            st = nn.Module()
            st.lin = nn.Linear(4, 4)
            st.conv = nn.Conv1d(4, 4, 3)
            st.bypass_scale = nn.Parameter(torch.ones(4))
            self.encoder.encoders.append(st)
        self.encoder.downsample_output = nn.Module()
        self.encoder.downsample_output.bias = nn.Parameter(torch.zeros(2))
        self.decoder = nn.Linear(4, 4)
        self.joiner = nn.Linear(4, 4)
        self.simple_am_proj = nn.Linear(4, 4)
        self.simple_lm_proj = nn.Linear(4, 4)
        if ctc:
            self.ctc_output = nn.Sequential(nn.Dropout(), nn.Linear(4, 4))


def n(m, prefixes):
    return sum(p.numel() for k, p in m.named_parameters() if k.startswith(prefixes))


def test_scope_counts_toy():
    m = Toy()
    total = sum(p.numel() for p in m.parameters())
    t = L.scope_trainable_names(m, "A1")
    assert not any(k.startswith("ctc_output") for k in t)
    assert L.apply_scope(m, t)[0] == total - n(m, ("ctc_output",))
    t = L.scope_trainable_names(m, "A3a")
    assert {k.split(".")[0] for k in t} == {"decoder", "joiner", "simple_am_proj", "simple_lm_proj"}
    t = L.scope_trainable_names(m, "A3a", include_proj=False)
    assert {k.split(".")[0] for k in t} == {"decoder", "joiner"}
    t = L.scope_trainable_names(m, "A3b", frozen_low_stacks=2)
    assert not any(k.startswith("encoder_embed") or k.startswith("encoder.encoders.0") or
                   k.startswith("encoder.encoders.1") for k in t)
    assert any(k.startswith("encoder.encoders.2") for k in t)
    assert any(k.startswith("encoder.downsample_output") for k in t)
    t = L.scope_trainable_names(m, "A3c_enc")
    assert all(k.endswith(("lin.weight", "lin.bias")) for k in t) and len(t) == 8
    assert not any("conv" in k or "bypass" in k for k in t)
    t = L.scope_trainable_names(m, "A3c_heads")
    assert any(k.startswith("decoder") for k in t) and any(k.endswith("lin.weight") for k in t)
    with pytest.raises(ValueError):
        L.scope_trainable_names(m, "nope")


def test_ctc_variant_and_restore():
    m = Toy()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    rows = L.scope_report(m)
    assert all(p.requires_grad for p in m.parameters())  # restored
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())  # no weight change
    tot = [r for r in rows if r["component"] == "__TOTAL__"]
    assert all(r["trainable_params"] + r["frozen_params"] == r["total_params"] for r in tot)
    a3a_f = next(r for r in tot if r["scope"] == "A3a" and r["ctc_policy"].endswith("absent_or_frozen")
                 and r["proj_policy"] == "proj_trainable")
    a3a_t = next(r for r in tot if r["scope"] == "A3a" and r["ctc_policy"].endswith("_trainable")
                 and r["proj_policy"] == "proj_trainable")
    assert a3a_t["trainable_params"] - a3a_f["trainable_params"] == n(m, ("ctc_output",))
    m2 = Toy(ctc=False)
    rows2 = L.scope_report(m2)
    assert {r["ctc_policy"] for r in rows2} == {"model_without_ctc_head"}


def test_write_csv_json(tmp_path):
    L.write_csv(str(tmp_path / "a.csv"), [{"x": 1, "y": 2}])
    L.write_json(str(tmp_path / "sub" / "a.json"), {"k": [1]})
    assert (tmp_path / "a.csv").read_text().splitlines()[0] == "x,y"
    assert json.load(open(tmp_path / "sub" / "a.json")) == {"k": [1]}
    open(tmp_path / "f.bin", "wb").write(b"abc")
    assert L.sha256_file(str(tmp_path / "f.bin")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
