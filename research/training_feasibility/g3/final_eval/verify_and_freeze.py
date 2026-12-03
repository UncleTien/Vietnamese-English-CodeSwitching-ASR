"""Verify each frozen checkpoint (hash, embedded configuration, tokenizer, base model, icefall commit, agreement with the training evidence) and write the FROZEN selection BEFORE any benchmark result exists."""
import datetime, hashlib, json, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
os.chdir(REPO); pre = sys.argv[1]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
BASE = "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2"; BPE = sha("research/dataset_v2/outputs/tokenizer_artifacts/bpe.model"); ICE = "f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1"
assert sha(pre) == BASE, "local pretrained model differs from the pin"
man = {m["path"].split("/")[-1][:-3]: m for m in json.load(open("checkpoints/manifest.json"))}; M = json.load(open("research/training_feasibility/g3/metrics_all.json"))
ORDER = [("A0", "pretrained Gipformer, decoded exactly like the fine-tuned models", 0), ("g3b-A1-u-s0", "Full FT (rule-selected LR)", 0), ("g3b-A1sup-lrp00045-u-s0", "Full FT low LR (SUPPLEMENTARY POST-HOC control)", 0),
         ("g3b-L-u-s0", "LoRA", 0), ("g3b-C-u-s0", "CSSVD (PRIMARY research method)", 0), ("g3b-C-kbs-s0", "CSSVD + KBS", 0), ("g3b-A3a-u-s0", "Partial FT", 1), ("g3b-A1-kbs-s0", "Full FT + KBS", 1)]
KIND = {"A1": "full", "A3a": "partial", "L": "adapter", "C": "adapter"}
models = []
for mid, role, prio in ORDER:
    if mid == "A0": models.append({"id": mid, "role": role, "priority": prio, "checkpoint": None, "model_sha256": BASE, "model_repo": "g-group-ai-lab/gipformer1.5-68M-rnnt", "model_revision": "dd9227dcd8705c13f33bdbe59728d546ab94480f"}); continue
    m = man[mid]; run = M["runs"][mid]; assert sha(m["path"]) == m["sha256"] == run["checkpoint"]["sha256"], mid
    P = torch.load(m["path"], map_location="cpu", weights_only=True); c = P["config"]
    checks = {"format": P["format"] == "g3.checkpoint/1", "kind": P["kind"] == KIND[run["method"]], "method": P["method"] == run["method"] == c["method"], "run_id": c["run_id"] == mid, "lr": c["lr"] == run["lr"], "sampler": c["sampler"] == run["sampler"], "epochs_4": c["epochs"] == 4 == run["epochs_completed"],
              "seed_index_0": c["seed_index"] == 0 == run["seed_index"], "base_model": P["base_checkpoint_sha256"] == BASE, "tokenizer": P["bpe_sha256"] == BPE, "icefall": P["icefall_commit"] == ICE, "run_complete_and_frozen_params_unchanged": run["status"] == "COMPLETE" and run["frozen_unchanged"] is True, "stage_B": mid.startswith("g3b-")}
    assert all(checks.values()), (mid, [k for k, v in checks.items() if not v])
    models.append({"id": mid, "role": role, "priority": prio, "checkpoint": m["path"], "checkpoint_sha256": m["sha256"], "kind": P["kind"], "method": run["method"], "lr": run["lr"], "sampler": run["sampler"], "epochs": 4, "seed_index": 0, "training_evidence": run["evidence_dir"], "verification": checks})
out = {"schema": "g3.final_eval_freeze/2", "status": "FROZEN", "frozen_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "frozen_before_any_benchmark_result": True,
       "authorization": "research/training_feasibility/authorization/gipbench_final_eval_authorization_2026-11-28.md", "pretrained_model_sha256": BASE, "bpe_sha256": BPE, "icefall_commit": ICE, "primary_method": "CSSVD", "models": models,
       "execution_order": ["P0: C1 x [A0, A1, A1sup, L, C, C-kbs]", "P0: C0 x [A0, A1, A1sup, L, C, C-kbs]", "P1: C1 x [A3a, A1-kbs]", "P1: C0 x [A3a, A1-kbs]"], "priority_1_rule": "may only be postponed for time or resources, never because of benchmark scores",
       "tracks": ["cs_ggroup_v1 (C1)", "code_switch_v1 (C0)"], "decoding": "greedy search, batch size 1, CPU fp32, open_vocab, no LM, no hotword, no context biasing",
       "pre_registered_comparisons": ["each fine-tuned model vs A0", "CSSVD vs LoRA", "CSSVD vs Full FT", "CSSVD vs Full FT low LR", "CSSVD+KBS vs CSSVD", "Full FT+KBS vs Full FT", "2x2 ablation {Full FT, CSSVD} x {uniform, KBS}; interaction is exploratory"],
       "no_tuning": "benchmark results change no model, checkpoint, hyperparameter, training procedure or primary method"}
p = os.path.join(HERE, "model_selection_freeze_v1_FROZEN.json")
with open(p, "x", encoding="utf-8") as f: json.dump(out, f, ensure_ascii=False, indent=1)
os.chmod(p, 0o444); print("FROZEN", len(models), "models ->", os.path.relpath(p), sha(p))
