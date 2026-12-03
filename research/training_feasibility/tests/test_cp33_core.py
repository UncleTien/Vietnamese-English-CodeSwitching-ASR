"""LOCAL_TEST_ONLY (CPU, fixtures). These tests do NOT count as Kaggle/GPU evidence."""
import copy
import math
import os
import sys

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)
import cp33_core as C  # noqa: E402
import fake_scaling as FS  # noqa: E402

TOL = C.TOL


def rel(a, b):
    return float(torch.linalg.norm(a - b) / torch.linalg.norm(b))


@pytest.mark.parametrize("shape", [(64, 24), (24, 64), (48, 48)])
@pytest.mark.parametrize("mode", ["tail_rot", "head_rot", "head_rot_rescale"])
def test_cssvd_identity_and_structure(shape, mode):
    torch.manual_seed(0)
    W = torch.randn(*shape)
    prov = C.CSSVDWeight(W, 0.5, mode=mode)
    d, k = min(shape), int(0.5 * min(shape))
    assert prov.k == k
    assert prov.svd_recon_rel_fro_fp64 < TOL["svd_recon_rel_fro_fp64"]
    # no double counting: pre-weight reconstruction == W
    assert rel(prov.pre_weight(), W) < TOL["identity_rel_fro_fp32"]
    # K=0 -> identity
    with torch.no_grad():
        prov.A.zero_()
    assert rel(prov.weight(), W) < TOL["identity_rel_fro_fp32"]
    # parameter count
    expect = k * (k - 1) // 2 + (k if mode == "head_rot_rescale" else 0)
    assert sum(p.numel() for p in prov.parameters()) == expect
    # skew-symmetry exact, orthogonality bound G^T G - I = -4K^2
    prov2 = C.CSSVDWeight(W, 0.5, mode=mode, init_std=0.05)
    K, G = prov2.K(), prov2.G()
    assert float((K + K.T).abs().max()) == TOL["skew_abs"]
    dev = float(torch.linalg.norm(G.T @ G - torch.eye(k)))
    assert dev <= TOL["orthog_dev_scale"] * float(torch.linalg.norm(K)) ** 2 + 1e-6
    assert dev > 0  # approximate, not exact, rotation
    # buffers are not trainable and not persisted
    assert [n for n, _ in prov2.named_parameters()] == ["A"] + (["dS"] if mode == "head_rot_rescale" else [])
    assert list(prov2.state_dict().keys()) == ["A"] + (["dS"] if mode == "head_rot_rescale" else [])


def test_tail_vs_head_preserved_subspace():
    torch.manual_seed(1)
    W = torch.randn(40, 30)
    tail = C.CSSVDWeight(W, 0.4, "tail_rot", init_std=0.1)
    head = C.CSSVDWeight(W, 0.4, "head_rot", init_std=0.1)
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    k = tail.k
    # tail mode: top-(d-k) singular part is untouched -> projected onto head directions W' acts like W
    Wp = tail.weight().detach()
    Vhead = Vh[: 30 - k].T
    assert rel(Wp @ Vhead, W @ Vhead) < 1e-4
    # head mode leaves the tail directions untouched but changes the head ones
    Wh = head.weight().detach()
    Vtail = Vh[30 - k:].T
    assert rel(Wh @ Vtail, W @ Vtail) < 1e-4
    assert rel(Wh @ Vh[:k].T, W @ Vh[:k].T) > 1e-3


def test_factorised_equivalence_forward_grad():
    torch.manual_seed(2)
    lin = nn.Linear(32, 48)
    x = torch.randn(5, 7, 32)
    outs, grads = {}, {}
    for mode in ("full", "factorised"):
        base = copy.deepcopy(lin)
        prov = C.CSSVDWeight(base.weight, 0.5, "tail_rot", init_std=0.05, seed=3)
        w = C.AdaptedLinear(base, prov, mode=mode)
        y = w(x)
        y.pow(2).sum().backward()
        outs[mode], grads[mode] = y.detach(), prov.A.grad.clone()
    assert float((outs["full"] - outs["factorised"]).abs().max() / outs["full"].abs().max()) < TOL["forward_equiv_rel_fp32"]
    assert float(torch.linalg.norm(grads["full"] - grads["factorised"]) / torch.linalg.norm(grads["full"])) < TOL["grad_equiv_rel_fp32"]


def test_actdrop_wrapper_train_eval_grad_merge():
    torch.manual_seed(3)
    base = FS.ActivationDropoutAndLinear(24, 16, bias=True, dropout_p=0.0)
    ref = copy.deepcopy(base)
    x = torch.randn(4, 6, 24)
    for make in (lambda W: C.CSSVDWeight(W, 0.5, "tail_rot", init_std=1e-3), lambda W: C.LoRAWeight(W, 4, init="nonzero_identity")):
        b = copy.deepcopy(base)
        prov = make(b.weight)
        w = C.AdaptedLinear(b, prov)
        keep = {k: v.clone() for k, v in prov.state_dict().items()}
        if isinstance(prov, C.CSSVDWeight):
            with torch.no_grad():
                prov.A.zero_()          # K=0 -> exact identity (random init deviates by O(init_std), by design)
        for train in (True, False):
            w.train(train)
            assert rel(w(x), ref.train(train)(x)) < 1e-5
        prov.load_state_dict(keep)
        w.train(True)
        y = w(x)
        y.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in prov.parameters())
        assert b.weight.grad is None  # frozen
        # bf16 autocast (CPU) finite
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert torch.isfinite(w(x).float()).all()


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        enc = nn.Module()
        enc.encoders = nn.ModuleList()
        for s in range(6):
            st = nn.Module()
            st.encoder = nn.Module()
            st.encoder.layers = nn.ModuleList()
            for _ in range(1):
                l = nn.Module()
                l.feed_forward1 = nn.Module()
                l.feed_forward1.in_proj = nn.Linear(16, 24)
                l.feed_forward1.out_proj = FS.ActivationDropoutAndLinear(24, 16)
                l.self_attn_weights = nn.Module()
                l.self_attn_weights.in_proj = nn.Linear(16, 12)
                l.conv_module1 = nn.Module()
                l.conv_module1.in_proj = nn.Linear(16, 32)
                l.conv_module1.depthwise_conv = nn.Conv1d(16, 16, 3)
                st.encoder.layers.append(l)
            enc.encoders.append(st)
        self.encoder = enc
        self.joiner = nn.Linear(16, 8)

    def forward(self, x):
        for st in self.encoder.encoders:
            l = st.encoder.layers[0]
            x = x + l.feed_forward1.out_proj(l.feed_forward1.in_proj(x))
        return self.joiner(x)


def test_target_selection_and_family():
    m = Toy()
    t = C.encoder_linear_modules(m)
    assert len(t) == 6 * 4  # 4 target modules per stack; conv1d and joiner excluded
    assert all("joiner" not in n and "depthwise" not in n for n in t)
    assert len(C.select_targets(m, "T-s3")) == 4
    assert len(C.select_targets(m, "T-ff")) == 12
    assert C.family_of("encoder.encoders.0.encoder.layers.0.conv_module1.in_proj") == "conv_linear"


def test_lora_identity_budget_merge_strict_load():
    torch.manual_seed(4)
    m = Toy()
    sd0 = {k: v.clone() for k, v in m.state_dict().items()}
    x = torch.randn(3, 5, 16)
    y0 = m.eval()(x)
    for init in ("zeroB", "nonzero_identity"):
        mm = copy.deepcopy(m)
        tg = C.select_targets(mm, "T-all")
        shapes = [tuple(t.weight.shape) for t in tg.values()]
        C.inject(mm, tg, lambda n, mod: C.LoRAWeight(mod.weight, 4, init=init, seed=1))
        C.freeze_all_but_adapters(mm)
        assert C.count_trainable(mm) == C.lora_budget([(o, i) for o, i in shapes], 4)
        assert rel(mm.eval()(x), y0) < 1e-5            # identity at init
        prov_params = [p for n, p in mm.named_parameters() if ".provider." in n]
        rms = float(torch.sqrt(torch.stack([p.pow(2).mean() for p in prov_params]).mean()))
        if init == "zeroB":
            assert any(float(p.abs().max()) == 0.0 for p in prov_params)
        else:
            assert all(float(p.abs().max()) > 0.0 for p in prov_params) and rms > 0
        # train a step -> change; frozen untouched
        frozen_before = {n: p.detach().clone() for n, p in mm.named_parameters() if not p.requires_grad}
        opt = torch.optim.SGD([p for p in mm.parameters() if p.requires_grad], lr=0.1)
        mm.train()
        mm(x).pow(2).sum().backward()
        opt.step()
        assert all(torch.equal(frozen_before[n], p) for n, p in mm.named_parameters() if not p.requires_grad)
        a_sd = C.adapter_state_dict(mm)
        assert all(".provider." in k for k in a_sd)
        y_ad = mm.eval()(x)
        C.merge_and_unwrap(mm)
        assert set(mm.state_dict()) == set(sd0)        # strict-loadable into a stock model
        fresh = Toy()
        fresh.load_state_dict(mm.state_dict(), strict=True)
        assert float((mm.eval()(x) - y_ad).abs().max()) < 1e-5


def test_cssvd_full_model_merge_and_adapter_reload():
    torch.manual_seed(5)
    m = Toy()
    sd0 = {k: v.clone() for k, v in m.state_dict().items()}
    x = torch.randn(2, 4, 16)
    tg = C.select_targets(m, "T-all")
    C.inject(m, tg, lambda n, mod: C.CSSVDWeight(mod.weight, 0.5, "tail_rot", init_std=1e-2, seed=7))
    C.freeze_all_but_adapters(m)
    y = m.eval()(x)
    a_sd = C.adapter_state_dict(m)
    # adapter-only reload into an identically wrapped fresh model
    m2 = Toy(); m2.load_state_dict(sd0)
    C.inject(m2, C.select_targets(m2, "T-all"), lambda n, mod: C.CSSVDWeight(mod.weight, 0.5, "tail_rot", init_std=1e-2, seed=99))
    C.load_adapter_state_dict(m2, a_sd)
    assert float((m2.eval()(x) - y).abs().max()) < 1e-6
    C.merge_and_unwrap(m)
    assert set(m.state_dict()) == set(sd0)
    assert float((m.eval()(x) - y).abs().max()) < 1e-5


def test_weight_math():
    with pytest.raises(ValueError):
        C.validate_weights([1, float("nan")], 2)
    with pytest.raises(ValueError):
        C.validate_weights([1, -1], 2)
    with pytest.raises(ValueError):
        C.validate_weights([0, 0], 2)
    with pytest.raises(ValueError):
        C.validate_weights([1, 1, 1], 2)
    C.validate_weights([0, 2], 2)  # a zero weight among positives is allowed
    w = torch.tensor([1.0, 3.0, 0.0, 2.0], dtype=torch.float64)
    assert abs(float(C.normalised_weights(w, "rank").sum()) - 4) < 1e-12
    assert abs(float(C.normalised_weights(torch.ones(5), "rank").sum()) - 5) < 1e-12
    assert float((C.normalised_weights(torch.ones(5), "global", 20.0, 20) - 1).abs().max()) < 1e-12


def test_spectral_stats_known():
    W = torch.diag(torch.tensor([4.0, 3.0, 2.0, 1.0] * 5))
    row, s = C.spectral_stats(W)
    assert row["d"] == 20 and abs(row["stable_rank"] - sum(v * v for v in s) / 16.0) < 1e-9
    assert abs(row["tail_energy_frac@p=0.5"] - (sum(v * v for v in s[10:]) / sum(v * v for v in s))) < 1e-12


def _ddp_worker(rank, world, port, shards, w_all, ref_grad_q, mode):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:%d" % port, rank=rank, world_size=world)
    torch.manual_seed(0)
    model = nn.Linear(6, 1)
    ddp = DDP(model)
    x, y = shards[rank]
    w = w_all[rank]
    loss_i = (ddp(x).squeeze(-1) - y) ** 2
    if mode == "global":
        s = torch.tensor([float(w.sum()), float(len(w))], dtype=torch.float64)
        dist.all_reduce(s)
        what = C.normalised_weights(w, "global", s[0].item(), int(s[1].item()))
    else:
        what = C.normalised_weights(w, "rank")
    C.weighted_sum(loss_i, what.float()).backward()
    if rank == 0:
        ref_grad_q.put(torch.cat([p.grad.flatten() for p in model.parameters()]))
    dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["global", "rank"])
def test_ddp_gradient_vs_single_process_reference_uneven_batches(mode):
    import socket
    import torch.multiprocessing as mp
    torch.manual_seed(11)
    sizes = [3, 5]  # uneven local batch sizes
    xs = [torch.randn(n, 6) for n in sizes]
    ys = [torch.randn(n) for n in sizes]
    ws = [torch.tensor([1.0, 2.0, 0.5]), torch.tensor([3.0, 1.0, 1.0, 0.0, 2.0])]
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    ps = [ctx.Process(target=_ddp_worker, args=(r, 2, port, list(zip(xs, ys)), ws, q, mode)) for r in range(2)]
    [p.start() for p in ps]
    g_ddp = q.get(timeout=120)
    [p.join(timeout=30) for p in ps]
    # single-process reference on the global batch
    torch.manual_seed(0)
    model = nn.Linear(6, 1)
    X, Y, Wt = torch.cat(xs), torch.cat(ys), torch.cat(ws)
    li = (model(X).squeeze(-1) - Y) ** 2
    if mode == "global":
        what = C.normalised_weights(Wt, "global", float(Wt.sum()), len(Wt))
        L = C.weighted_sum(li, what.float()) / 2.0   # DDP averages over R=2 ranks
    else:
        # per-rank normalisation: reference = mean over ranks of rank-normalised local sums
        L = 0
        off = 0
        for n, w in zip(sizes, ws):
            wh = C.normalised_weights(w, "rank")
            L = L + C.weighted_sum(li[off:off + n], wh.float()) / 2.0
            off += n
    L.backward()
    g_ref = torch.cat([p.grad.flatten() for p in model.parameters()])
    assert float(torch.linalg.norm(g_ddp - g_ref) / torch.linalg.norm(g_ref)) < TOL["ddp_grad_rel_fp32"]
