"""Spec + prepare + hash-bound authorization (the user's G3 words) for one G3 kernel. usage: make_run.py RUN_ID NOTEBOOK_NAME TIMEOUT_S"""
import datetime, hashlib, json, os, subprocess, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); os.chdir(REPO)
rid, name, timeout = sys.argv[1], sys.argv[2], int(sys.argv[3])
nb = "notebooks/Gipformer_G3_%s_Kaggle.ipynb" % name; raw = open(nb, "rb").read(); cells = ["".join(c["source"]) for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
import re; bid = json.loads(re.search(r"BUILD_IDENTITY = (\{.*?\n\})\nEMBEDDED_SHA256", next(c for c in cells if "BUILD_IDENTITY =" in c), re.S).group(1))["build_id"]
base = json.load(open("research/training_feasibility/kaggle_specs/g2_baseline_spec_run1.json"))
spec = {"_status": "G3 %s; expected declared before submission" % name, "run_id": rid, "owner": base["owner"], "notebook": nb, "frozen_notebook_sha256": hashlib.sha256(raw).hexdigest(), "build_id": bid, "dataset_sources": base["dataset_sources"], "accelerator": "gpu", "machine_shape": "NvidiaTeslaT4", "enable_internet": True, "docker_image": base["docker_image"],
        "timeout_seconds": timeout, "result_zip_name": "g3_reports_%s.zip" % name, "result_zip_destination": "audio_pipeline/reports/g3_reports_%s.zip" % name, "pilot_approval_file": "research/training_feasibility/authorization/g3_run_approval_2026-11-28.json", "checker": "audio_pipeline/scripts/g3_acceptance_check.py", "criteria": "audio_pipeline/config/g3_protocol_v1.json",
        "expected": {"gates": base["expected"]["gates"], "stages": {"closure": "PASS", "g3_train": "PASS"}, "real_audio_touched": True, "checker_overall": "PASS", "required_integrity": ["I1", "I2", "I6", "I7", "I8", "I11", "I12", "I13", "A0", "A1", "G30", "B1", "S1", "S2", "V1"]}}
sp = "research/training_feasibility/kaggle_specs/%s.json" % rid.replace("-", "_"); open(sp, "x").write(json.dumps(spec, indent=1, ensure_ascii=False))
K = ["python3", "-I", "audio_pipeline/scripts/kaggle_ops/kg_run.py"]
print(subprocess.run(K + ["prepare", sp], capture_output=True, text=True))
rd = "research/training_feasibility/reports/kaggle_runs/" + rid; prov = json.load(open(rd + "/provenance.json"))
auth = {"run_id": rid, "kernel_id": prov["kernel_id"], "notebook_sha256": prov["submitted_notebook_sha256"], "metadata_sha256": prov["metadata_sha256"], "accelerator": "gpu", "timeout_seconds": timeout, "max_submissions": 1,
        "authorized_by": "user (G3 execution authorization message, 2026-11-28); file written by the assistant within that approval",
        "statement": "Tôi phê duyệt thực hiện liên tục G3.0, G3.1, NS1, LR screening, Fine-tuning, evaluation và cập nhật báo cáo trong cùng một execution package. ... Tôi phê duyệt tối đa 15 GPU-giờ cho toàn bộ execution package.",
        "expires_utc": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")}
ap = "research/training_feasibility/authorization/%s_authorization.json" % rid.replace("-", "_"); open(ap, "x").write(json.dumps(auth, indent=1, ensure_ascii=False))
print(rd, ap); print(open(rd + "/authorization_config.diff").read()[:900])
