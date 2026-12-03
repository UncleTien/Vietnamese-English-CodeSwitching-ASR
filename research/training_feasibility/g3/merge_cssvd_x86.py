"""Merge CSSVD adapter checkpoints into full weights with torch only (cp33_core, unchanged). usage: merge.py BASE_model.pt CORE_DIR OUT_DIR CKPT..."""
import json, os, platform, sys
import torch
sys.path.insert(0, sys.argv[2]); sys.dont_write_bytecode = True
import cp33_core as C
base = torch.load(sys.argv[1], map_location="cpu", weights_only=True)["model"]; out = sys.argv[3]; torch.set_num_threads(2)
cache = {}
for ck in sys.argv[4:]:
    P = torch.load(ck, map_location="cpu", weights_only=True); assert P["method"] == "C" and P["adapter_spec"]["p"] == 0.4
    merged = {}
    for key, A in P["state"].items():
        name = key[:-len(".provider.A")]; assert key.endswith(".provider.A")
        if name not in cache:
            W = base[name + ".weight"]; cache[name] = C.CSSVDWeight(W, 0.4, "tail_rot", init_std=1e-4, seed=0)
        prov = cache[name]
        with torch.no_grad(): prov.A.copy_(A)
        merged[name + ".weight"] = prov.merged_weight().clone()
    rid = P["config"]["run_id"]; torch.save({"merged": merged, "run_id": rid, "environment": {"machine": platform.machine(), "system": platform.system(), "torch": torch.__version__}}, os.path.join(out, rid + ".merged.pt"))
    print("merged", rid, len(merged), flush=True)
torch.save({n: {"U": p.U_s.clone(), "S": p.S_s.clone(), "V": p.V_s.clone()} for n, p in cache.items()}, os.path.join(out, "basis.pt"))
print("torch", torch.__version__, platform.machine(), torch.__config__.show().split("\n")[1:6])
