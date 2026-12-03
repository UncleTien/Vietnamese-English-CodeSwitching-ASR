#!/usr/bin/env python3
"""Task C: record Hugging Face Hub / Dataset Server metadata for the dataset and the Gipformer tokenizer repo (small JSON calls only)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I mode drops script dir
import json, time, urllib.request, datetime
from common import *

def get(url):
    for a in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r: return json.load(r)
        except Exception as e: err = str(e); time.sleep(5 * (a + 1))
    return {"error": err}

D = CFG["dataset_id"]
info = get(f"https://huggingface.co/api/datasets/{D}")
tree = get(f"https://huggingface.co/api/datasets/{D}/tree/main?recursive=true")
commits_api = get(f"https://huggingface.co/api/datasets/{D}/commits/main")
srv_size = get(f"https://datasets-server.huggingface.co/size?dataset={D}")
srv_info = get(f"https://datasets-server.huggingface.co/info?dataset={D}")
srv_valid = get(f"https://datasets-server.huggingface.co/is-valid?dataset={D}")
model = get("https://huggingface.co/api/models/g-group-ai-lab/gipformer1.5-68M-rnnt")
with urllib.request.urlopen(f"https://huggingface.co/datasets/{D}/raw/main/README.md", timeout=60) as r: readme = r.read().decode("utf-8")
files = [t for t in tree if isinstance(t, dict) and t.get("type") == "file"] if isinstance(tree, list) else []
data_files = [t for t in files if t["path"].startswith("data/")]
commits = [f"{c.get('id')} | {c.get('date')} | {c.get('title')}" for c in commits_api] if isinstance(commits_api, list) else [str(commits_api)]
size = (srv_size.get("size") or {}).get("dataset") or {}
rep = {
    "access_date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
    "repository_id": D, "hub_sha_at_access": info.get("sha"), "hub_last_modified": info.get("lastModified"), "hub_created_at": info.get("createdAt"),
    "private": info.get("private"), "gated": info.get("gated"), "tags": info.get("tags"),
    "license_field_in_card": (info.get("cardData") or {}).get("license"), "license_note": "No `license:` key in the dataset card; source is YouTube audio -> redistribution/usage terms NOT stated (treat as unknown/unclear)",
    "splits_declared_in_card": [c for c in (info.get("cardData") or {}).get("configs", [])],
    "data_shards": len(data_files), "data_total_bytes": sum(t["size"] for t in data_files),
    "labels_file": [t["path"] + f" ({t['size']} B)" for t in files if t["path"].startswith("labels/")],
    "commit_history_main(newest first)": commits,
    "datasets_server": {"is_valid": srv_valid, "num_rows": size.get("num_rows"), "num_columns": (srv_size.get("size") or {}).get("configs", [{}])[0].get("num_columns"),
                        "num_bytes_parquet": size.get("num_bytes_parquet_files"), "features": ((srv_info.get("dataset_info") or {}).get("default") or {}).get("features")},
    "dataset_card_sha256": __import__("hashlib").sha256(readme.encode("utf-8")).hexdigest(),
    "dataset_card_text_saved": "outputs/cache/code_switch_OM_README_at_access.md",
    "gipformer_model_repo": {"id": "g-group-ai-lab/gipformer1.5-68M-rnnt", "sha": model.get("sha"), "last_modified": model.get("lastModified"), "license": (model.get("cardData") or {}).get("license"),
                             "pinned_revision_used_for_tokenizer": "dd9227dcd8705c13f33bdbe59728d546ab94480f", "matches_notebook_revision": model.get("sha") == "dd9227dcd8705c13f33bdbe59728d546ab94480f"},
}
os.makedirs(os.path.join(OUT, "cache"), exist_ok=True)
open(os.path.join(OUT, "cache", "code_switch_OM_README_at_access.md"), "w", encoding="utf-8").write(readme)
write_json("hub_metadata.json", rep)
print(json.dumps({k: rep[k] for k in ("hub_sha_at_access", "hub_last_modified", "data_shards", "data_total_bytes")}), rep["datasets_server"]["num_rows"], rep["gipformer_model_repo"]["matches_notebook_revision"])
