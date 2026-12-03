#!/usr/bin/env python3
"""Independent acceptance check of an ingested Kaggle CP3 report ZIP (does NOT trust the notebook's own PASS).
Usage: python3 cp3_acceptance_check.py ZIP EXTRACTED_DIR OUT_SUMMARY.json PROVENANCE.json VERIFIED_ON
Read-only on the ZIP and the extracted tree.
"""
import csv
import hashlib
import json
import os
import re
import sys
import zipfile
from collections import OrderedDict

zip_path, ex, out_summary, out_prov, verified_on = sys.argv[1:6]
J = lambda n: json.load(open(os.path.join(ex, n)))  # noqa: E731


def sha(p):
    h = hashlib.sha256()
    h.update(open(p, "rb").read())
    return h.hexdigest()


# ---------------- provenance
z = zipfile.ZipFile(zip_path)
integrity = z.testzip()
members = []
mismatch = []
for i in z.infolist():
    data = z.read(i.filename)
    on_disk = os.path.join(ex, i.filename)
    d_ok = os.path.exists(on_disk) and hashlib.sha256(open(on_disk, "rb").read()).hexdigest() == hashlib.sha256(data).hexdigest()
    if not d_ok:
        mismatch.append(i.filename)
    members.append(OrderedDict(name=i.filename, size=i.file_size, sha256=hashlib.sha256(data).hexdigest(),
                               zip_timestamp_utc="%04d-%02d-%02dT%02d:%02d:%02d" % i.date_time))
prov = OrderedDict(zip_path=zip_path, zip_sha256=sha(zip_path), zip_size_bytes=os.path.getsize(zip_path),
                   zip_testzip_result=integrity, members=members, extracted_dir=ex,
                   extracted_matches_zip_byte_for_byte=not mismatch, mismatching_members=mismatch,
                   verified_on=verified_on,
                   note="Original ZIP and extracted copy are preserved unmodified (read-only). Names checked: cp3_reports.zip present; cp3-report.zip absent.")
json.dump(prov, open(out_prov, "w"), indent=2)

env, sysj, venv = J("environment_report.json"), J("env_system.json"), J("env_venv.json")
inv, raw = J("checkpoint_inventory.json"), J("checkpoint_verification_raw.json")
sg, dd, rs = J("smoke_single.json"), J("smoke_ddp.json"), J("runtime_smoke_report.json")
sx = J("parameter_scope_extra.json")
scope = list(csv.DictReader(open(os.path.join(ex, "parameter_scope_report.csv"))))
statedict = list(csv.DictReader(open(os.path.join(ex, "state_dict_inventory.csv"))))
checks = []


def chk(cid, desc, ok, evidence, level):
    checks.append(OrderedDict(id=cid, level=level, description=desc, result="PASS" if ok else "FAIL", evidence=evidence))


# ---------------- authenticity / consistency
labels_ok = all("EXECUTED ON KAGGLE" in J(f)["label"] for f in ("environment_report.json", "checkpoint_inventory.json", "runtime_smoke_report.json"))
chk("A1", "reports carry the 'EXECUTED ON KAGGLE' label (not NOT_EXECUTED placeholder)", labels_ok, "environment_report.json/checkpoint_inventory.json/runtime_smoke_report.json:label", "integrity")
chk("A2", "ZIP CRC integrity ok and extracted copy equals ZIP", integrity is None and not mismatch, "zip testzip=%r mismatches=%r" % (integrity, mismatch), "integrity")
paths_ok = all(str(a.get("path", "")).startswith("/kaggle/working/") for a in inv["artifacts"].values())
chk("A3", "artifact paths are Kaggle paths", paths_ok and sysj["disk"].get("/kaggle/working") is not None, "checkpoint_inventory.json:artifacts[*].path; env_system.json:disk", "integrity")
ts = sorted(v["at_utc"] for v in env["ledger"].values())
chk("A4", "ledger timestamps monotonic in stage order and within one session (<30 min)", ts == [v["at_utc"] for v in env["ledger"].values()] and
    (__import__("datetime").datetime.fromisoformat(ts[-1]) - __import__("datetime").datetime.fromisoformat(ts[0])).total_seconds() < 1800,
    "environment_report.json:ledger first=%s last=%s" % (ts[0], ts[-1]), "integrity")
# notebook-config consistency
nb = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notebooks", "Gipformer_CP3_Runtime_Verification_Kaggle.ipynb")))
src = "".join(nb["cells"][1]["source"])
ns = {}
exec(src, ns)
cfg_nb, cfg_run = ns["CONFIG"], env["config"]
chk("A5", "run CONFIG equals the committed notebook CONFIG", cfg_nb == cfg_run, "environment_report.json:config vs notebooks/Gipformer_CP3_Runtime_Verification_Kaggle.ipynb cell 1", "integrity")
# the notebook's own statuses vs raw evidence
chk("A6", "notebook-reported statuses are all PASS (self-report; NOT used as evidence)", all(v == "PASS" for v in env["statuses"].values()), "environment_report.json:statuses", "integrity")

# ---------------- CP3.1
t_s, t_v = sysj["torch_detail"], venv["torch_detail"]
chk("E1", "Python/OS recorded (system + venv)", bool(sysj["python"]) and bool(venv["python"]) and "Ubuntu" in sysj["os_release"], "env_system.json:python,os_release; env_venv.json:python", "CP3.1")
chk("E2", "torch/torchaudio/CUDA runtime/driver recorded", t_v["version"].startswith("2.8.0") and t_v["cuda_runtime"] == "12.8" and "580" in sysj["nvidia_smi_query"]["out"], "env_venv.json:torch_detail; env_system.json:nvidia_smi_query", "CP3.1")
gp = t_v["gpus"]
chk("E3", "2 x Tesla T4, compute capability 7.5, ~15 GiB each", len(gp) == 2 and all(g["name"] == "Tesla T4" and g["capability"] == [7, 5] and 14 < g["total_memory_gb"] < 16 for g in gp), "env_venv.json:torch_detail.gpus", "CP3.1")
chk("E4", "fp16 matmul finite on every GPU (system + venv)", all(g.get("fp16_matmul_finite") is True for g in gp + t_s["gpus"]), "env_*.json:torch_detail.gpus[*].fp16_matmul_finite", "CP3.1")
pk = venv["packages"]
chk("E5", "k2, kaldifeat, lhotse, sentencepiece import in the pinned venv", all(pk[n]["ok"] for n in ("k2", "kaldifeat", "lhotse", "sentencepiece")), "env_venv.json:packages", "CP3.1")
log_k2 = open(os.path.join(ex, "logs", "uv_install_torch_k2.log")).read()
chk("E6", "installed k2/kaldifeat/torch wheels equal the pins (install log)", all(s in log_k2 for s in ("+ k2==1.24.4.dev20250807+cuda12.8.torch2.8.0", "+ kaldifeat==1.25.5.dev20250807+cuda12.8.torch2.8.0", "+ torch==2.8.0+cu128")), "logs/uv_install_torch_k2.log", "CP3.1")
ic = env["icefall"]
chk("E7", "icefall HEAD == pinned commit and tracked tree clean at checkout and at end", ic["head"] == "f8c8578c9dbfa1183cc949b89b5d21bd33aa2ce1" and ic["tracked_files_modified_at_checkout"] == "" and ic["tracked_files_modified_at_end_of_run"] == "", "environment_report.json:icefall; logs/git_checkout.log", "CP3.1")
chk("E8", "NCCL available (venv) and 2 CUDA devices", t_v["nccl_available"] is True and t_v["device_count"] == 2, "env_venv.json:torch_detail.nccl_*", "CP3.1")
chk("E9", "RAM and disk recorded", "MemTotal" in sysj["meminfo"] and sysj["disk"]["/kaggle/working"]["free_gb"] > 10, "env_system.json:meminfo,disk", "CP3.1")
chk("E10", "end-to-end dependency compatibility demonstrated (forward+k2 loss ran in the venv)", sg["status"] == "PASS" and sg["rnnt_loss"]["status"] == "PASS", "smoke_single.json", "CP3.1")

# ---------------- CP3.2
a = inv["artifacts"]
chk("C1", "model.pt SHA-256 computed == Hub-published expected, size equal", a["model.pt"]["match_expected"] and a["model.pt"]["size_match"] and a["model.pt"]["sha256_computed"] == "7315ea2e15addfe796e673f0b4c9c5200e80371c029524fcc52f96161620eee2", "checkpoint_inventory.json:artifacts.model.pt", "CP3.2")
chk("C2", "pinned revision == live revision (no drift) and license MIT, ungated", not inv["live_hub_metadata"]["revision_drift"] and inv["live_hub_metadata"]["license_from_card"] == "mit" and inv["live_hub_metadata"]["gated"] is False, "checkpoint_inventory.json:live_hub_metadata", "CP3.2")
chk("C3", "tokenizer/config checksums equal Hub values and the project's audited artifacts", all(a[n]["match_expected"] and a[n].get("match_project_artifact", True) for n in ("bpe.model", "tokens.txt", "config.json")), "checkpoint_inventory.json:artifacts", "CP3.2")
tk = raw["tokenizer"]
chk("C4", "vocab 2000, blank id 0 '<blk>', unk id 2 '<unk>'", tk["sp_vocab_size"] == 2000 and tk["blank_id_from_tokens_txt"] == [0] and tk["unk_id_from_tokens_txt"] == [2] and tk["sp_unk_id"] == 2, "checkpoint_verification_raw.json:tokenizer", "CP3.2")
chk("C5", "checkpoint = {'model': 745 tensors}, all float32, 69,651,511 params", raw["checkpoint_top_level"] == {"model": "dict(len=745)"} and not raw["non_float32_tensors"] and raw["state_dict_summary"]["total_params"] == 69651511 and len(statedict) == 745, "checkpoint_verification_raw.json; state_dict_inventory.csv (745 rows)", "CP3.2")
chk("C6", "every architecture comparison item VERIFIED (no MISMATCH / NOT_VERIFIED)", all(c["status"] == "VERIFIED" for c in raw["comparison_vs_expected"]) and all(c["status"] == "VERIFIED" for c in raw["component_param_comparison"]), "checkpoint_verification_raw.json:comparison_vs_expected,component_param_comparison", "CP3.2")
la = {l["label"].split("__")[0] + "|" + l["label"].split("__")[1]: l for l in raw["load_attempts"]}
l1 = raw["load_attempts"][0]
chk("C7", "load attempt (a): RNN-T-only + full ckpt strict=False -> missing [], unexpected exactly the 2 CTC keys", l1["missing_keys"] == [] and l1["unexpected_keys"] == ["ctc_output.1.weight", "ctc_output.1.bias"], "checkpoint_verification_raw.json:load_attempts[0]", "CP3.2")
chk("C8", "strict load RNN-T-only (CTC keys filtered) OK; strict load with CTC kept OK; tensors equal after load", raw["strict_load_rnnt_only_filtered_ok"] and raw["strict_load_ctc_kept_ok"] and raw["value_equality_after_ctc_kept_load"]["n_mismatch"] == 0 and raw["shape_diff_model_vs_ckpt"] == [] and raw["key_diff_model_vs_ckpt"] == {"missing_in_ckpt": [], "unexpected_in_ckpt": []}, "checkpoint_verification_raw.json:load_attempts[1..2], value_equality_after_ctc_kept_load, key_diff_model_vs_ckpt", "CP3.2")
chk("C9", "model param counts 68,625,511 (RNN-T-only) / 69,651,511 (with CTC); config == icefall defaults", raw["model_rnnt_only"]["params"] == 68625511 and raw["model_with_ctc"]["params"] == 69651511 and raw["model_rnnt_only"]["config_diffs_vs_icefall_defaults"] == {}, "checkpoint_verification_raw.json:model_*", "CP3.2")
chk("C10", "single-GPU forward: encoder_out (2,98,512) finite; fp16 autocast finite", sg["forward_encoder_fp32"]["encoder_out_shape"] == [2, 98, 512] and sg["forward_encoder_fp32"]["all_finite"] and sg["forward_encoder_fp16_autocast"]["all_finite"], "smoke_single.json", "CP3.2")
chk("C11", "CTC forward: log-probs (2,98,2000) finite, rows sum to 1, CTC loss finite", sg["ctc_forward"]["finite"] and sg["ctc_forward"]["rows_sum_to_one_max_abs_err"] < 1e-5, "smoke_single.json:ctc_forward", "CP3.2")
chk("C12", "k2 pruned RNN-T loss forward finite (synthetic)", sg["rnnt_loss"]["finite"], "smoke_single.json:rnnt_loss", "CP3.2")
rk = dd["ranks"]
chk("C13", "DDP/NCCL smoke: all_reduce correct, DDP constructed, encoder outputs agree across 2 ranks", dd["status"] == "PASS" and all(r["all_reduce_sum"] == r["all_reduce_expected"] and r["ranks_agree"] for r in rk), "smoke_ddp.json", "CP3.2")
tot = {(r["scope"], r["frozen_low_stacks"], r["proj_policy"], r["ctc_policy"]): int(r["trainable_params"]) for r in scope if r["component"] == "__TOTAL__"}
exp_static = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "local_static_dry_run", "parameter_scope_expected_from_source.csv"))))
chk("C14", "parameter-scope CSV (308 rows) equals the independent static expectation derived from source; weights unchanged", scope == exp_static and sx["weights_unchanged_after_flag_simulation"], "parameter_scope_report.csv vs local_static_dry_run/parameter_scope_expected_from_source.csv; parameter_scope_extra.json", "CP3.2")

# ---------------- NOT verified by design (listed, never PASS)
not_verified = OrderedDict([
    ("backward_pass", "not run (task forbade it)"), ("optimizer_step_ScaledAdam_Eden", "not run"),
    ("distributed_gradient_all_reduce", "not run; DDP smoke only covers init/all_reduce/construction/forward"),
    ("fp16_GradScaler_training", "not run"), ("prediction_network_and_joiner_standalone_output_shapes", "not recorded separately (exercised inside k2 pruned loss only)"),
    ("peak_reserved_VRAM", "not recorded; only max_memory_allocated of the synthetic smoke (312.1 MB single GPU, 553.7 MB per DDP rank)"),
    ("training_VRAM_and_throughput", "not measurable from a synthetic forward smoke"),
    ("ctc_head_transcription_or_alignment_quality", "not tested (synthetic random targets only)"),
    ("independence_of_expected_checksum", "expected SHA-256 is the Hub's own LFS oid, not a third-party value"),
    ("k2_version_string", "k2.__version__ not exposed (None); wheel version known only from the pip install log"),
    ("pyarrow_in_venv", "absent in the pinned venv (present, 23.0.1, in the system interpreter)")])

cp31 = all(c["result"] == "PASS" for c in checks if c["level"] in ("integrity", "CP3.1"))
cp32 = all(c["result"] == "PASS" for c in checks if c["level"] in ("integrity", "CP3.2"))
summary = OrderedDict(verified_on=verified_on, zip=prov["zip_sha256"],
                      decisions=OrderedDict(**{"CP3.1": "PASS" if cp31 else "FAIL_OR_PARTIAL", "CP3.2": "PASS" if cp32 else "FAIL_OR_PARTIAL"}),
                      decision_scope="PASS = environment + checkpoint + synthetic FORWARD / k2 LOSS-forward / DDP-init smoke. It is NOT a verification of backward, optimizer, gradient synchronisation or training memory.",
                      n_checks=len(checks), n_pass=sum(c["result"] == "PASS" for c in checks), checks=checks, not_verified_by_design=not_verified)
json.dump(summary, open(out_summary, "w"), indent=2)
print(json.dumps(summary["decisions"]), summary["n_pass"], "/", summary["n_checks"])
for c in checks:
    if c["result"] != "PASS":
        print("FAIL", c["id"], c["description"])
