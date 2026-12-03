"""CP3.2 runtime smoke with SYNTHETIC tensors only (no audio, no optimizer, no training).
Usage:
  python cp3_smoke.py single --icefall DIR --ckpt model.pt --out OUT.json [--device cuda:0] [--skip-rnnt]
  python cp3_smoke.py ddp    --icefall DIR --ckpt model.pt --out OUT.json
Timing/throughput is deliberately NOT recorded: a synthetic forward is not a training benchmark.
Peak VRAM recorded here is the peak of THIS synthetic forward smoke only.
"""
import argparse
import os
import sys
import traceback
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp3_lib as L  # noqa: E402


def synth_batch(device, n=2, t=400, seed=0):
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, t, 80, generator=g).to(device)
    x_lens = torch.tensor([t, int(t * 0.8)], dtype=torch.int64)[:n].to(device)
    return x, x_lens


def stage(rec, name, fn):
    st = OrderedDict(status="NOT_RUN")
    try:
        st.update(fn())
        st["status"] = st.get("status_override", "PASS")
        st.pop("status_override", None)
    except Exception as e:  # noqa
        st["status"] = "FAIL"
        st["error"] = "%s: %s" % (type(e).__name__, str(e)[:1200])
        st["traceback_tail"] = traceback.format_exc()[-2500:]
    rec[name] = st
    return st


def single(a):
    import torch
    from cp3_build import build_model

    rec = OrderedDict(label="SYNTHETIC_FORWARD_SMOKE (no audio, no optimizer, no training; not a throughput benchmark)",
                      device=a.device)
    dev = torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        rec["status"] = "NOT_RUN"
        rec["reason"] = "CUDA not available"
        return rec
    holder = {}

    def init_and_load():
        model, _, _ = build_model(a.icefall, use_ctc=True)
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(sd, strict=True)
        model.eval().to(dev)
        holder["model"] = model
        for p in model.parameters():
            p.requires_grad_(False)
        out = OrderedDict(params=sum(p.numel() for p in model.parameters()))
        if dev.type == "cuda":
            out["vram_after_load_mb"] = round(torch.cuda.memory_allocated(dev) / 2**20, 1)
        return out

    stage(rec, "init_and_strict_load_ctc_kept", init_and_load)
    if rec["init_and_strict_load_ctc_kept"]["status"] != "PASS":
        rec["status"] = "FAIL"
        return rec
    model = holder["model"]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    x, x_lens = synth_batch(dev)

    def enc_fp32():
        with torch.no_grad():
            eo, el = model.forward_encoder(x, x_lens)
        holder["eo"], holder["el"] = eo, el
        return OrderedDict(
            encoder_out_shape=list(eo.shape), encoder_out_lens=el.tolist(), dtype=str(eo.dtype),
            all_finite=bool(torch.isfinite(eo).all().item()), expected_last_dim=512,
            last_dim_ok=eo.shape[-1] == 512,
            status_override="PASS" if (torch.isfinite(eo).all().item() and eo.shape[-1] == 512) else "FAIL")

    stage(rec, "forward_encoder_fp32", enc_fp32)

    def enc_fp16():
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            eo, _ = model.forward_encoder(x, x_lens)
        d = (eo.float() - holder["eo"].float()).abs().max().item()
        return OrderedDict(all_finite=bool(torch.isfinite(eo).all().item()), max_abs_diff_vs_fp32=d,
                           note="informational; autocast fp16 only on CUDA",
                           status_override="PASS" if torch.isfinite(eo).all().item() else "FAIL")

    stage(rec, "forward_encoder_fp16_autocast", enc_fp16)
    eo, el = holder.get("eo"), holder.get("el")

    def ctc():
        with torch.no_grad():
            logp = model.ctc_output(eo)
            s = logp.exp().sum(-1)
            tgt_len = torch.tensor([8, 6])
            targets = torch.randint(1, 2000, (int(tgt_len.sum()),), generator=torch.Generator().manual_seed(1))
            loss = model.forward_ctc(eo, el, targets.to(dev), tgt_len.to(dev))
        ok = bool(torch.isfinite(logp).all().item() and torch.isfinite(loss).item())
        return OrderedDict(ctc_logprob_shape=list(logp.shape), rows_sum_to_one_max_abs_err=float((s - 1).abs().max()),
                           ctc_loss_sum=float(loss), finite=ok, status_override="PASS" if ok else "FAIL",
                           note="random synthetic targets: loss value is meaningless, only finiteness is checked")

    stage(rec, "ctc_forward", ctc)

    if a.skip_rnnt:
        rec["rnnt_loss"] = OrderedDict(status="NOT_RUN", reason="--skip-rnnt")
    else:
        def rnnt():
            import k2

            ys = [[int(v) for v in torch.randint(1, 2000, (8,), generator=torch.Generator().manual_seed(2))],
                  [int(v) for v in torch.randint(1, 2000, (6,), generator=torch.Generator().manual_seed(3))]]
            y = k2.RaggedTensor(ys).to(dev)
            y_lens = torch.tensor([8, 6], dtype=torch.int64, device=dev)
            with torch.no_grad():
                simple, pruned = model.forward_transducer(eo, el, y, y_lens, prune_range=5, am_scale=0.0, lm_scale=0.25)
            ok = bool(torch.isfinite(simple).item() and torch.isfinite(pruned).item())
            return OrderedDict(k2_version=getattr(k2, "__version__", None), simple_loss=float(simple),
                               pruned_loss=float(pruned), finite=ok, status_override="PASS" if ok else "FAIL",
                               note="forward only under no_grad; random synthetic targets; value meaningless")

        stage(rec, "rnnt_loss", rnnt)
    if dev.type == "cuda":
        rec["peak_vram_mb_of_this_smoke"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1)
        rec["peak_vram_note"] = "peak allocated during load+synthetic forward (batch 2 x 400 frames); NOT a training memory figure"
    core = [rec[k]["status"] for k in ("init_and_strict_load_ctc_kept", "forward_encoder_fp32")]
    rec["status"] = "PASS" if all(s == "PASS" for s in core) else "FAIL"
    return rec


def ddp_worker(rank, world, a, port, q):
    import torch
    import torch.distributed as dist
    from cp3_build import build_model
    from torch.nn.parallel import DistributedDataParallel as DDP

    res = OrderedDict(rank=rank)
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", init_method="tcp://127.0.0.1:%d" % port, rank=rank, world_size=world)
        t = torch.tensor([float(rank + 1)], device="cuda")
        dist.all_reduce(t)
        res["all_reduce_sum"] = float(t.item())
        res["all_reduce_expected"] = float(sum(range(1, world + 1)))
        torch.cuda.reset_peak_memory_stats()
        model, _, _ = build_model(a.icefall, use_ctc=False)
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("ctc_output.")}, strict=True)
        model.eval().to("cuda")
        ddp = DDP(model, device_ids=[rank])  # construction broadcasts params/buffers from rank 0
        x, x_lens = synth_batch(torch.device("cuda"), seed=0)
        with torch.no_grad():
            eo, _ = ddp.module.forward_encoder(x, x_lens)
        cs = eo.double().sum().reshape(1)
        gathered = [torch.zeros_like(cs) for _ in range(world)]
        dist.all_gather(gathered, cs)
        res["encoder_out_checksum_per_rank"] = [float(g.item()) for g in gathered]
        res["ranks_agree"] = bool(all(abs(float(g.item()) - float(gathered[0].item())) < 1e-3 for g in gathered))
        res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        dist.barrier()
        res["status"] = "PASS" if (res["all_reduce_sum"] == res["all_reduce_expected"] and res["ranks_agree"]) else "FAIL"
    except Exception as e:  # noqa
        res["status"] = "FAIL"
        res["error"] = "%s: %s" % (type(e).__name__, str(e)[:1200])
        res["traceback_tail"] = traceback.format_exc()[-2500:]
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass
    q.put(res)


def ddp(a):
    import socket

    import torch
    import torch.multiprocessing as mp

    rec = OrderedDict(label=("DDP/NCCL SMOKE: process-group init, all_reduce, DDP construction (param broadcast), "
                             "synthetic encoder forward on every rank. Gradient all-reduce/backward is NOT tested "
                             "(no gradients, no optimizer)."))
    n = torch.cuda.device_count()
    rec["device_count"] = n
    if n < 2:
        rec["status"] = "NOT_RUN"
        rec["reason"] = "fewer than 2 CUDA devices"
        return rec
    if not (torch.distributed.is_available() and torch.distributed.is_nccl_available()):
        rec["status"] = "NOT_RUN"
        rec["reason"] = "NCCL not available in this torch build"
        return rec
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=ddp_worker, args=(r, 2, a, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    results = []
    for _ in procs:
        try:
            results.append(q.get(timeout=600))
        except Exception as e:  # noqa
            results.append({"status": "FAIL", "error": "no result from worker: %r" % e})
    for p in procs:
        p.join(timeout=60)
    rec["ranks"] = sorted(results, key=lambda r: r.get("rank", 9))
    rec["status"] = "PASS" if all(r.get("status") == "PASS" for r in results) and len(results) == 2 else "FAIL"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["single", "ddp"])
    ap.add_argument("--icefall", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-rnnt", action="store_true")
    a = ap.parse_args()
    try:
        rec = single(a) if a.mode == "single" else ddp(a)
    except Exception as e:  # noqa
        rec = OrderedDict(status="FAIL", error="%s: %s" % (type(e).__name__, str(e)[:1200]),
                          traceback_tail=traceback.format_exc()[-2500:])
    L.write_json(a.out, rec)
    print(a.mode, "->", rec.get("status"))


if __name__ == "__main__":
    main()
