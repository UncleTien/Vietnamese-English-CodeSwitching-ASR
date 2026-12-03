"""Stage `storage` (any python with numpy/soundfile): failure-recovery drills + measured disk accounting. SYNTHETIC audio only.
usage: g12_stage_storage.py OUT.json EXEC_ID WORKDIR PREP_SRC_DIR [PATH_TO_MEASURE ...]"""
import json, os, shutil, sys, threading
out, exec_id, work, prep_src = sys.argv[1:5]; measure = sys.argv[5:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, prep_src)
from g12_common import Report
import numpy as np
from prep_v2 import flac_shards as F, storage_budget as SB
from prep_v2.util import sha256_file, read_json
R = Report("storage", exec_id, "SYNTHETIC_PREFLIGHT", out)

def du(p):
    t = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try: t += os.path.getsize(os.path.join(r, f))
            except OSError: pass
    return t

def main():
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work); rng = np.random.default_rng(3); aud = {}
    def prod(s):
        if s not in aud:
            x = (rng.standard_normal(16000) * 3000).astype(np.int16); b, h = F.encode_flac(x); aud[s] = (b, h, 1.0)
        return aud[s]
    plan = F.plan_shards([("s%03d" % i, 40000, "g%d" % i) for i in range(12)], 160000, 4); root = os.path.join(work, "st")
    r1 = F.build_store(root, plan, prod, "fp", stop_after=1); done = r1["built"]; h0 = sha256_file(F.shard_paths(root, done[0])[0])
    r2 = F.build_store(root, plan, prod, "fp")
    R.add("S1.resume_after_interruption", r1["interrupted"] and r2["skipped"] == done and sha256_file(F.shard_paths(root, done[0])[0]) == h0, "skipped=%s built=%s" % (r2["skipped"], r2["built"]), kind="SYNTHETIC")
    z0 = F.shard_paths(root, "s00000")[0]; z1, j1 = F.shard_paths(root, "s00001"); j2 = F.shard_paths(root, "s00002")[1]
    d = bytearray(open(z0, "rb").read()); d[100] ^= 1; open(z0, "wb").write(bytes(d)); open(z1, "wb").write(open(z1, "rb").read()[:-30]); os.unlink(j2)
    det = [F.verify_shard(root, n, "fp")[0] for n in ("s00000", "s00001", "s00002")]; open(os.path.join(root, ".tmp_x.part"), "wb").write(b"j")
    r3 = F.build_store(root, plan, prod, "fp")
    R.add("S2.corrupt_detected_and_rebuilt", det == [False, False, False] and sorted(r3["built"]) == ["s00000", "s00001", "s00002"], "detected=%s rebuilt=%s" % (det, r3["built"]), kind="SYNTHETIC")
    R.add("S3.temp_cleaned", ".tmp_x.part" in r3["cleaned"] and not [n for n in os.listdir(root) if n.endswith(".part")], "cleaned=%s" % r3["cleaned"], kind="SYNTHETIC")
    one = sum(m["bytes"] for m in read_json(F.shard_paths(root, "s00000")[1])["members"].values()); cache = F.ShardCache(root, os.path.join(work, "c"), int(one * 2.5)); errs = []
    names = sorted(plan["shards"])
    def w(k):
        try:
            for r in range(25):
                cache.acquire(names[(k + r) % len(names)]); assert cache.used() <= cache.max
        except Exception as e: errs.append(repr(e))
    ts = [threading.Thread(target=w, args=(k,)) for k in range(6)]; [t.start() for t in ts]; [t.join() for t in ts]
    R.add("S4.cache_bound_concurrent", not errs and cache.used() <= cache.max, "errors=%s used=%d bound=%d" % (errs[:1], cache.used(), cache.max), kind="SYNTHETIC")
    comps = {n: {"bytes": None, "status": "UNMEASURED", "note": "not measured at SYNTHETIC_PREFLIGHT"} for n in SB.REQUIRED}
    free = shutil.disk_usage(work).free; comps["venv"] = {"bytes": None, "status": "UNMEASURED"}
    meas = {p: du(p) for p in measure if os.path.exists(p)}
    rep = SB.build_budget(free, comps)
    try: SB.certify(rep); cert = True
    except SB.BudgetIncomplete: cert = False
    R.add("S5.budget_refuses_while_unmeasured", cert is False and not rep["complete"], "unmeasured=%s" % rep["unmeasured"], kind="SYNTHETIC")
    tot = sum(m["bytes"] for n in plan["shards"] for m in read_json(F.shard_paths(root, n)[1])["members"].values()); raw = sum(m["duration_sec"] * 32000 for n in plan["shards"] for m in read_json(F.shard_paths(root, n)[1])["members"].values())
    R.extra.update({"measured_paths_bytes": meas, "disk_free_bytes_at_stage": free, "synthetic_flac_ratio": {"flac_bytes": tot, "wav_pcm_bytes": raw, "ratio": tot / raw, "WARNING": "white-noise synthetic audio: NOT representative; do not size shards/cache from it"},
                    "budget_report": rep})
R.guard("S.main", main)
R.finalize()
