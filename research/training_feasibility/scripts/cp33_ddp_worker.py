"""CP3.3 stage H worker: ONE rank of a 2-GPU DDP training verification (standalone process; launched by cp33_stage.py).
Synthetic data only. Never imported by the notebook kernel (no notebook multiprocessing state involved).
Usage: python cp33_ddp_worker.py --rank R --world W --port P --icefall DIR --ckpt model.pt --out-dir DIR [--tmpdir DIR]
"""
import argparse
import datetime
import json
import os
import sys
import time
import traceback
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GLOBAL_W = [3.0, 1.0, 0.5, 2.0, 1.0]          # fixed synthetic utterance weights (global batch of 5)
SPLIT = {0: [0, 1, 2], 1: [3, 4]}              # UNEVEN local batch sizes (3 vs 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--icefall", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmpdir", default=None)
    a = ap.parse_args()
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import cp33_core as C
    import cp33_icefall as I
    rec = OrderedDict(rank=a.rank, world=a.world, status="FAIL", label="DDP TRAINING VERIFICATION, SYNTHETIC tensors, full FT (A1)")
    out_path = os.path.join(a.out_dir, "ddp_rank%d.json" % a.rank)
    pg = False
    try:
        dev = torch.device("cuda:%d" % a.rank)
        torch.cuda.set_device(dev)
        I.setup_paths(a.icefall)
        import weighted_transducer as WT

        class WLM(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, x, xl, y, w_hat):
                loss, _ = WT.weighted_loss(self.model, x, xl, y, w_hat)
                return loss

        # global batch (identical on both ranks by construction)
        xg, xlg, yg, ylg = I.synth(torch.device("cpu"), 5, 500, 20, seed=2024, lens=[500, 480, 420, 380, 300])
        wg = torch.tensor(GLOBAL_W, dtype=torch.float64)
        what_g = C.normalised_weights(wg, "global", float(wg.sum()), 5)       # GLOBAL normalisation
        import k2
        ylist = yg.tolist()

        def trim(x, xl):
            # encoder_embed asserts x.size(1) == x_lens.max(): a shard must be trimmed to its own longest utterance
            # (run_1: rank 1 crashed on the global padding length 500 vs its max length 380)
            return x[:, : int(xl.max())].contiguous(), xl

        def shard(idx, device):
            x, xl = trim(xg[idx], xlg[idx])
            return (x.to(device), xl.to(device), k2.RaggedTensor([ylist[i] for i in idx]).to(device),
                    what_g[idx].float().to(device))

        # ---- reference: single-process GLOBAL-batch loss (eval mode, no_grad => deterministic). Rank 0 only, before the process group.
        # A full-model single-process GRADIENT reference cannot be compared tightly: Swoosh backward uses stochastic
        # derivative quantisation (torch.rand_like) and train-mode skipping/dropout, so separate forwards are not reproducible.
        # The gradient claim is therefore decomposed into (a) loss equality [this], (b) DDP == average of identically-seeded local gradients.
        ref_loss = None
        if a.rank == 0:
            m = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
            m.eval()
            with torch.no_grad():
                x, xl, y, wh = shard(list(range(5)), dev)
                ref_loss = float(WT.weighted_loss(m, x, xl, y, wh)[0])
            del m
            torch.cuda.empty_cache()
        t0 = time.time()
        dist.init_process_group("nccl", init_method="tcp://127.0.0.1:%d" % a.port, rank=a.rank, world_size=a.world,
                                timeout=datetime.timedelta(seconds=240))
        pg = True
        rec["pg_init_seconds"] = round(time.time() - t0, 1)
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
        I.apply_scope(model, "A1")
        wl = WLM(model)
        ddp = DDP(wl, device_ids=[a.rank], find_unused_parameters=True)
        dist.barrier()

        # ---- (1a) global-normalised objective: sum over ranks of local losses == single-process global loss (eval, deterministic)
        ddp.eval()
        x, xl, y, wh = shard(SPLIT[a.rank], dev)
        with torch.no_grad():
            loc = ddp(x, xl, y, wh).detach().double().reshape(1)
        tot = loc.clone()
        dist.all_reduce(tot)
        rt = torch.tensor([ref_loss if ref_loss is not None else 0.0], dtype=torch.float64, device=dev)
        dist.broadcast(rt, 0)
        loss_rel = abs(float(tot) - float(rt)) / abs(float(rt))

        # ---- (1b) DDP gradient == average over ranks of the local gradients, under an IDENTICAL RNG stream
        ddp.train()
        I.set_bc(ddp, I.BC_LATE)
        params = [p for p in model.parameters() if p.requires_grad]
        n_total = sum(p.numel() for p in params)
        sel = torch.randperm(n_total, generator=torch.Generator().manual_seed(0))[:200000]

        def sample():
            return I.flat_grad(model)[sel]
        ddp.zero_grad(set_to_none=True)
        with ddp.no_sync():                       # local gradient only, no communication
            I.seed_all(1000 + a.rank)
            l1 = ddp(x, xl, y, wh)
            l1.backward()
        g_loc = sample().to(dev)
        ddp.zero_grad(set_to_none=True)
        expected = g_loc.clone()
        dist.all_reduce(expected)
        expected /= a.world                        # DDP averages gradients over ranks
        I.seed_all(1000 + a.rank)                  # same seed => same dropout/skip/derivative-quantisation draws
        l2 = ddp(x, xl, y, wh)
        l2.backward()                              # synchronised pass
        g_ddp = sample().to(dev)
        gathered = [torch.zeros_like(g_ddp) for _ in range(a.world)]
        dist.all_gather(gathered, g_ddp)
        rank_diff = float((gathered[0] - gathered[1]).abs().max())
        avg_rel = float(torch.linalg.norm(g_ddp - expected) / torch.linalg.norm(expected))
        finite = bool(torch.isfinite(g_ddp).all())
        rec["grad_sync"] = OrderedDict(
            local_batch_sizes=[len(SPLIT[r]) for r in range(a.world)], weights_global=GLOBAL_W, normalisation="global",
            loss_sum_over_ranks=float(tot), loss_single_process_reference=float(rt), loss_rel_err=loss_rel, loss_tol=C.TOL["ddp_loss_equiv_rel"],
            same_seed_local_loss_repeat_abs_diff=abs(float(l1) - float(l2)),
            max_abs_grad_diff_between_ranks_on_sample=rank_diff, ddp_vs_manual_average_rel_err=avg_rel, ddp_avg_tol=C.TOL["ddp_avg_grad_rel_fp32"],
            grad_finite=finite, sample_size=int(g_ddp.numel()), grad_sample_norm=float(torch.linalg.norm(g_ddp)),
            method="loss equality (eval) + DDP-vs-manual-average under identical RNG; full-model single-process GRADIENT equality not testable bit-wise (stochastic derivative quantisation)",
            status=I.ok(loss_rel < C.TOL["ddp_loss_equiv_rel"] and avg_rel < C.TOL["ddp_avg_grad_rel_fp32"] and rank_diff <= 1e-6 * max(1.0, float(g_ddp.abs().max())) and finite))
        ddp.zero_grad(set_to_none=True)

        # ---- (2) training steps: ScaledAdam + Eden + GradScaler(fp16), uneven local batches, param consistency
        ddp.train()
        opt, sch = I.make_opt(ddp)
        scaler = torch.amp.GradScaler("cuda", init_scale=1.0)
        steps = []
        for step in range(1, 4):
            I.set_bc(ddp, step)
            xs, xls, ys, whs = I.synth(torch.device("cpu"), 5, 500, 20, seed=300 + step, lens=[500, 480, 420, 380, 300])
            ylst = ys.tolist()
            idx = SPLIT[a.rank]
            xb, xlb = (t.to(dev) for t in trim(xs[idx], xls[idx]))
            yb = k2.RaggedTensor([ylst[i] for i in idx]).to(dev)
            cs0 = I.param_checksum(model)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = ddp(xb, xlb, yb, what_g[idx].float().to(dev))
            scaler.scale(loss).backward()
            sch.step_batch(step)
            sc0 = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            cs1 = I.param_checksum(model)
            t = torch.tensor([cs1, scaler.get_scale()], dtype=torch.float64, device=dev)
            gl = [torch.zeros_like(t) for _ in range(a.world)]
            dist.all_gather(gl, t)
            steps.append(OrderedDict(step=step, local_loss=float(loss), finite=bool(torch.isfinite(loss)),
                                     params_changed=cs0 != cs1, scale_before=sc0, scale_after=scaler.get_scale(),
                                     checksum_equal_across_ranks=bool(abs(float(gl[0][0]) - float(gl[1][0])) == 0.0),
                                     scale_equal_across_ranks=bool(float(gl[0][1]) == float(gl[1][1]))))
        rec["train_steps"] = OrderedDict(steps=steps, local_batch_sizes=[len(SPLIT[r]) for r in range(a.world)],
                                         status=I.ok(all(s["finite"] and s["checksum_equal_across_ranks"] and s["scale_equal_across_ranks"] for s in steps)
                                                     and any(s["params_changed"] for s in steps)))

        # ---- (3) designated-rank checkpoint + resume on every rank
        tmp = a.tmpdir or a.out_dir
        ck_path = os.path.join(tmp, "ddp_synthetic_ckpt.pt")
        if a.rank == 0:
            fg = I.free_gb(tmp)
            if fg is not None and fg < 2.5:
                raise RuntimeError("free disk %.2f GiB < 2.5 GiB headroom for checkpoint" % fg)
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sch.state_dict(),
                        "grad_scaler": scaler.state_dict(), "step": 3}, ck_path)
        dist.barrier()
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        m2 = I.load_model(a.icefall, a.ckpt, dev, use_ctc=False)
        m2.load_state_dict(ck["model"], strict=True)
        eq = all(torch.equal(p.detach().cpu(), q.detach().cpu()) for (_, p), (_, q) in zip(model.named_parameters(), m2.named_parameters()))
        dist.barrier()
        size = os.path.getsize(ck_path)
        if a.rank == 0:
            os.remove(ck_path)
        rec["checkpoint_resume"] = OrderedDict(saved_by_rank=0, loaded_by_all_ranks=True, resumed_params_bit_identical=eq,
                                               file_size_bytes=size, temp_file_deleted=(a.rank != 0) or not os.path.exists(ck_path),
                                               status=I.ok(eq))
        del m2

        # ---- (4) timing for global workload = 2 x 50 s (compare with single-GPU A1 ladder at 100 s)
        xs, xls, ys, _ = I.synth(torch.device("cpu"), 5, 1000, 40, seed=5, lens=[1000] * 5)
        xb, xlb = xs.to(dev), xls.to(dev)
        yb = ys.to(dev)
        wb = torch.ones(5, device=dev)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for it in range(6):
            dist.barrier()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = ddp(xb, xlb, yb, wb)
            scaler.scale(loss).backward()
            sch.step_batch(10 + it)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(dev)
            if it >= 2:
                ts.append(time.perf_counter() - t0)
        rec["timing"] = OrderedDict(global_audio_seconds=100, local_audio_seconds=50, step_s_median=sorted(ts)[len(ts) // 2],
                                    peak_allocated_MiB=round(torch.cuda.max_memory_allocated(dev) / 2 ** 20, 1),
                                    peak_reserved_MiB=round(torch.cuda.max_memory_reserved(dev) / 2 ** 20, 1),
                                    note="compare with single-GPU A1 at 100 s in resource_profile.json; no speed-up is assumed",
                                    p2p_available=False)
        sts = [rec[k]["status"] for k in ("grad_sync", "train_steps", "checkpoint_resume")]
        rec["status"] = "PASS" if all(s == "PASS" for s in sts) else "FAIL"
    except Exception as e:  # noqa
        rec["status"] = "FAIL"
        rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:1500])
        rec["traceback_tail"] = traceback.format_exc()[-2500:]
    finally:
        if rec["status"] == "PASS" and pg:
            try:
                dist.destroy_process_group()
                rec["process_group_destroyed"] = True
            except Exception:
                rec["process_group_destroyed"] = False
        else:
            rec["process_group_destroyed"] = False
            rec["exit_policy"] = "failure: report written, then os._exit(1) WITHOUT destroy_process_group (a graceful teardown can block while the peer waits in a collective)"
        with open(out_path, "w") as f:
            json.dump(rec, f, indent=2)
        sys.stdout.flush()
        sys.stderr.flush()
        if rec["status"] != "PASS":
            os._exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
