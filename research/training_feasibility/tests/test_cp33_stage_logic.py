"""LOCAL_TEST_ONLY: exercises stage helper logic (module-level PEFT test harness, update/grad reports) on a CPU toy model.
k2/icefall-dependent code paths (real model, fused CUDA kernels, DDP) are NOT covered here - only Kaggle can cover them."""
import copy
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "research", "runtime_verification", "scripts"))
sys.path.insert(0, HERE)
import cp33_core as C  # noqa: E402
import cp33_icefall as I  # noqa: E402
import cp33_peft_stages as P  # noqa: E402
from test_cp33_core import Toy  # noqa: E402

NAME_LIN = "encoder.encoders.0.encoder.layers.0.feed_forward1.in_proj"
NAME_ACT = "encoder.encoders.0.encoder.layers.0.feed_forward1.out_proj"


def test_real_module_test_harness_on_toy_cpu():
    torch.manual_seed(0)
    m = Toy()
    for builder in (P.lora_builder("zeroB", 4), P.lora_builder("nonzero_identity", 4), P.cssvd_builder("tail_rot", 0.5, 1e-3),
                    P.cssvd_builder("head_rot", 0.5, 1e-3), P.cssvd_builder("head_rot_rescale", 0.5, 1e-3)):
        for name in (NAME_LIN, NAME_ACT):
            before = {k: v.clone() for k, v in m.state_dict().items()}
            r = P.real_module_test(m, name, builder, torch.device("cpu"), amp=False)
            assert r["status"] == "PASS", r
            assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())   # model fully restored afterwards
            assert isinstance(P.get_mod(m, name), (torch.nn.Linear, type(P.get_mod(m, NAME_ACT))))


def test_update_and_grad_reports():
    m = Toy()
    for n, p in m.named_parameters():
        p.requires_grad_(n.startswith("joiner"))
    snap = I.snapshot(m)
    x = torch.randn(2, 3, 16)
    m(x).sum().backward()
    g = I.grad_report(m)
    assert g["tensors_with_grad"] == 2 and g["tensors_missing_grad"] == 0 and g["frozen_tensors_with_grad"] == 0
    with torch.no_grad():
        m.joiner.weight.add_(1.0)
    u = I.update_report(m, snap)
    assert u["trainable_tensors_updated"] == 1 and u["trainable_tensors_not_updated"] == 1 and u["frozen_tensors_changed"] == 0
    with torch.no_grad():
        m.encoder.encoders[0].encoder.layers[0].feed_forward1.in_proj.weight.add_(1.0)   # frozen tensor changes
    assert I.update_report(m, snap)["frozen_tensors_changed"] == 1


def test_scope_counts_on_name_patterns():
    m = Toy()
    n_all = I.apply_scope(m, "A1")
    n_a3a = I.apply_scope(m, "A3a")
    n_a3b = I.apply_scope(m, "A3b")   # stacks 0,1 frozen; encoder_embed absent in the toy
    assert n_all == sum(p.numel() for p in m.parameters()) and n_a3a == sum(p.numel() for p in m.joiner.parameters()) and n_a3b < n_all
    assert not any(p.requires_grad for n, p in m.named_parameters() if C.stack_of(n) in (0, 1))


def test_dead_param_pattern_and_report_classification():
    assert I.DEAD_RE.search("encoder.encoders.0.layers.0.bypass_scale")
    assert I.DEAD_RE.search("encoder.encoders.3.encoder.layers.2.bypass_scale")
    assert not I.DEAD_RE.search("encoder.encoders.3.encoder.layers.2.bypass.bypass_scale")
    assert not I.DEAD_RE.search("encoder.encoders.0.layers.0.self_attn_weights.linear_pos.weight")
    m = Toy()
    m.encoder.encoders[0].encoder.layers[0].register_parameter("bypass_scale", torch.nn.Parameter(torch.zeros(3)))   # unused param, like upstream
    for n, q in m.named_parameters():       # only the joiner and the dead parameter are trainable in this toy check
        q.requires_grad_(n.startswith("joiner") or n.endswith("layers.0.bypass_scale"))
    m(torch.randn(2, 3, 16)).sum().backward()
    g = I.grad_report(m)
    assert g["missing_grad_expected_dead_n"] == 1 and g["missing_grad_unexpected_n"] == 0
    snap = I.snapshot(m)
    u = I.update_report(m, snap)
    assert u["not_updated_expected_dead_n"] >= 1 and u["not_updated_unexpected_n"] >= 0


def test_evidence_reuse_checker_detects_reachable_change_only(tmp_path):
    import shutil
    import subprocess
    here = os.path.join(HERE, "..")
    a = tmp_path / "a"; b = tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        for f in ("cp33_core.py", "cp33_icefall.py", "cp33_peft_stages.py", "cp33_opt_resource.py", "cp33_ddp_worker.py", "cp33_stage.py"):
            shutil.copy(os.path.join(here, "scripts", f), d / f)
        shutil.copy(os.path.join(here, "overlay", "weighted_transducer.py"), d / "weighted_transducer.py")
        for f in ("cp3_lib.py", "cp3_build.py"):
            shutil.copy(os.path.join(ROOT, "research", "runtime_verification", "scripts", f), d / f)
    p = b / "cp33_peft_stages.py"
    s = p.read_text()
    assert "return zlib.crc32(name.encode()) & 0x7FFFFFFF" in s
    p.write_text(s.replace("return zlib.crc32(name.encode()) & 0x7FFFFFFF", "return zlib.crc32(name.encode()) & 0x7FFFFFF0"))
    out = tmp_path / "o.json"
    subprocess.run([sys.executable, os.path.join(here, "scripts", "evidence_reuse_check.py"), str(a), str(b), str(out)], check=True, capture_output=True)
    import json
    st = json.load(open(out))["stages"]
    assert st["lora"]["verdict"] == "INVALIDATED" and st["spectral"]["verdict"] == "VALID" and st["stock"]["verdict"] == "VALID"
