#!/usr/bin/env python3
"""G1.3 v6 E-R1: minimal audio retention for the pilot. stdlib only. Runs AFTER the pilot stage (all QA, hashes, FLAC checks, loader and feature measurements are already in the stage report) and removes ONLY audio / temporary audio /
caches that THIS execution created inside <WORKDIR>/pilot_work/pilot/{wav,store,store_drill,cache,cache_m0,cache_m2,cache_feat}. Never follows symlinks, never deletes anything that existed before the stage, anything outside the run
scope, or any file it does not recognise. Ledger and provenance are copied to the evidence directory and are NOT deleted. It makes NO claim about retention at the cloud provider, and it cannot run if the kernel is killed.
It does not change acceptance criteria or the checker. Verify afterwards:  g13v6_audio_retention.py --verify REPORTS.zip|DIR"""
import hashlib, json, os, shutil, stat, sys, time, traceback, zipfile

ALLOWED_DIRS = ("wav", "store", "store_drill", "cache", "cache_m0", "cache_m2", "cache_feat")
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aac")
EVIDENCE_NAMES = ("ledger.jsonl", "run_fingerprint.json", "progress.json", "materialization_summary.json", "failed_samples.jsonl.gz", "failed_samples.csv")
PROVENANCE_COPY = ("ledger.jsonl", "run_fingerprint.json", "materialization_summary.json", "failed_samples.csv")
SCOPE_NOTE = "covers files written by this execution under the run root only; no claim about copies kept by the cloud provider, memory, or a kernel that was killed before this step ran"

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def magic_is_audio(head):
    return (head[:4] == b"RIFF" and head[8:12] == b"WAVE") or head[:4] in (b"fLaC", b"OggS") or head[:3] == b"ID3"

def _shard_zip(path):
    """True only for a ZIP whose members are all .flac (a pilot shard)."""
    try:
        with zipfile.ZipFile(path) as z: n = z.namelist()
    except Exception: return False
    return bool(n) and all(x.endswith(".flac") for x in n)

def walk(root):
    """-> (regular files, symlinks, other) as relative posix paths. Never follows a symlink."""
    files, links, other = [], [], []
    for dp, dn, fs in os.walk(root, followlinks=False):
        for d in list(dn):
            p = os.path.join(dp, d)
            if os.path.islink(p): links.append(os.path.relpath(p, root).replace(os.sep, "/")); dn.remove(d)
        for f in fs:
            p = os.path.join(dp, f); rel = os.path.relpath(p, root).replace(os.sep, "/"); m = os.lstat(p).st_mode
            (links if stat.S_ISLNK(m) else files if stat.S_ISREG(m) else other).append(rel)
    return sorted(files), sorted(links), sorted(other)

def classify(root, rel):
    """audio | temp | shard_zip | evidence | unrecognised. Content (magic) wins over the file name."""
    p = os.path.join(root, rel); name = os.path.basename(rel); parts = rel.split("/")
    with open(p, "rb") as f: head = f.read(16)
    if magic_is_audio(head) or name.lower().endswith(AUDIO_SUFFIXES): return "audio"
    if name.endswith(".part") or name.endswith(".tmp") or any(x.endswith(".part") for x in parts[:-1]): return "temp"
    if name.lower().endswith(".zip"): return "shard_zip" if parts[0] in ("store", "store_drill") and _shard_zip(p) else "unrecognised"
    if name in EVIDENCE_NAMES or name.startswith("ledger.jsonl.replaced-") or name.endswith(".shard.json") or (parts[0] == "wav" and name.endswith(".json")): return "evidence"
    return "unrecognised"

def snapshot(run_root):
    """Call BEFORE the stage: every path that already exists is permanently exempt from deletion."""
    if not os.path.isdir(run_root) or os.path.islink(run_root): return []
    f, l, o = walk(run_root); return sorted(f + l + o)

def _inventory(root, hash_audio=True):
    files, links, other = walk(root); rows = []
    for rel in files:
        kind = classify(root, rel); p = os.path.join(root, rel); st = os.lstat(p)
        row = {"path": rel, "bytes": st.st_size, "kind": kind, "links": st.st_nlink}
        if hash_audio and kind != "unrecognised": row["sha256"] = sha256_file(p)
        rows.append(row)
    return rows, links, other

def _preserve(run_root, rep_dir):
    """Copy the per-sample ledger and non-audio provenance into the evidence directory, verified by hash."""
    out = os.path.join(rep_dir, "audio_provenance"); os.makedirs(out, exist_ok=True); done, problems = {}, []
    want = []
    wav = os.path.join(run_root, "wav")
    if os.path.isdir(wav) and not os.path.islink(wav):
        for n in sorted(os.listdir(wav)):
            if n in PROVENANCE_COPY or n.startswith("ledger.jsonl.replaced-") or (n.endswith(".json") and n != "progress.json"): want.append(("wav/" + n, n))
        for dp, _, fs in os.walk(wav, followlinks=False):                                                    # batch manifests
            for n in sorted(fs):
                rel = os.path.relpath(os.path.join(dp, n), run_root).replace(os.sep, "/")
                if n.endswith(".json") and rel.count("/") > 1: want.append((rel, rel.replace("/", "__")))
    for store in ("store", "store_drill"):
        d = os.path.join(run_root, store)
        if os.path.isdir(d) and not os.path.islink(d): want += [("%s/%s" % (store, n), "%s__%s" % (store, n)) for n in sorted(os.listdir(d)) if n.endswith(".shard.json")]
    for rel, name in want:
        src, dst = os.path.join(run_root, rel), os.path.join(out, name)
        if os.path.islink(src) or not os.path.isfile(src): continue
        try:
            shutil.copyfile(src, dst)
            if sha256_file(src) != sha256_file(dst): raise IOError("hash differs after copy")
            done[name] = {"from": rel, "sha256": sha256_file(dst), "bytes": os.path.getsize(dst)}
        except Exception as e: problems.append("%s: %r" % (rel, e))
    return done, problems

def _ledger_rows(path):
    rows = {}
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                try: r = json.loads(line); rows[r["sample_id"]] = r
                except Exception: pass
    return rows

def purge(run_root, pre_existing, rep_dir, workdir=None):
    """The core step. -> report dict (status COMPLETE | INCOMPLETE | NOT_APPLICABLE)."""
    rep = {"status": None, "run_root": str(run_root), "allowlist": list(ALLOWED_DIRS), "scope_note": SCOPE_NOTE, "issues": []}
    if os.path.islink(run_root): rep["issues"].append("run root is a symlink: refused, nothing deleted"); rep["status"] = "INCOMPLETE"; return rep
    if not os.path.isdir(run_root): rep["status"] = "NOT_APPLICABLE"; rep["note"] = "no pilot run root: no pilot audio was written"; return rep
    root = os.path.realpath(run_root); pre = set(pre_existing or [])
    before, links, other = _inventory(root)                                                                  # hashes of every audio copy are collected BEFORE anything is removed
    rep["before"] = {"files": before, "symlinks": links, "special_files": other}
    rep["preserved"], pres_problems = _preserve(root, rep_dir); rep["issues"] += ["provenance copy failed: " + x for x in pres_problems]
    led = _ledger_rows(os.path.join(root, "wav", "ledger.jsonl")); ok = {k: v for k, v in led.items() if v.get("status") in ("VALID", "WARNING")}
    wav_by_rel = {r["path"]: r.get("sha256") for r in before if r["path"].startswith("wav/") and r["kind"] == "audio"}
    matched = sum(1 for v in ok.values() if v.get("wav_rel") and wav_by_rel.get("wav/" + v["wav_rel"]) == v.get("sha256"))
    rep["ledger_check"] = {"rows": len(led), "ok_rows": len(ok), "ok_rows_with_pcm_sha256": sum(1 for v in ok.values() if v.get("pcm_sha256")), "wav_present": sum(1 for v in ok.values() if "wav/" + str(v.get("wav_rel")) in wav_by_rel), "wav_sha256_matches_ledger": matched}
    for l in links: rep["issues"].append("symlink present (not followed, not deleted): " + l)
    for o in other: rep["issues"].append("special file present (not deleted): " + o)
    for d in ALLOWED_DIRS:
        if os.path.islink(os.path.join(root, d)): rep["issues"].append("allowlisted directory is a symlink: refused: " + d)
    deleted = []
    for row in before:
        rel, kind = row["path"], row["kind"]; top = rel.split("/")[0]; p = os.path.join(root, rel)
        if kind == "evidence": row["action"] = "KEPT_NON_AUDIO"; continue
        if rel in pre: row["action"] = "KEPT_PRE_EXISTING"; rep["issues"].append("existed before this execution, not deleted: " + rel); continue
        if top not in ALLOWED_DIRS or "/" not in rel: row["action"] = "KEPT_OUTSIDE_ALLOWLIST"; rep["issues"].append("outside the cleanup allowlist, not deleted: " + rel); continue
        if kind == "unrecognised": row["action"] = "KEPT_UNRECOGNISED"; rep["issues"].append("unrecognised file, not deleted: " + rel); continue
        try:
            if os.path.islink(p) or not stat.S_ISREG(os.lstat(p).st_mode) or os.path.commonpath([root, os.path.realpath(p)]) != root: raise IOError("path changed or escapes the run root")
            os.unlink(p); row["action"] = "DELETED"; deleted.append(row)
            if row["links"] > 1: rep.setdefault("hardlink_notes", []).append("only this name was removed (the file had %d links): %s" % (row["links"], rel))
        except Exception as e: row["action"] = "DELETE_FAILED"; rep["issues"].append("delete failed: %s: %r" % (rel, e))
    after, alinks, _ = _inventory(root, hash_audio=False); remaining = [r["path"] for r in after if r["kind"] in ("audio", "temp", "shard_zip")]
    rep["after"] = {"files": [{"path": r["path"], "bytes": r["bytes"], "kind": r["kind"]} for r in after], "audio_like_remaining": remaining, "symlinks": alinks}
    rep["deleted_count"] = len(deleted); rep["deleted_bytes"] = sum(r["bytes"] for r in deleted)
    rep["deleted_bytes_by_dir"] = {d: sum(r["bytes"] for r in deleted if r["path"].split("/")[0] == d) for d in ALLOWED_DIRS}
    if remaining: rep["issues"].append("audio-like files remain under the run root: %d" % len(remaining))
    if workdir and os.path.isdir(workdir):                                                                   # report only: nothing outside the run root is ever touched
        outside = []
        for rel in walk(workdir)[0]:
            p = os.path.join(workdir, rel)
            if os.path.commonpath([root, os.path.realpath(p)]) == root: continue
            with open(p, "rb") as f: head = f.read(16)
            if magic_is_audio(head) or rel.lower().endswith(AUDIO_SUFFIXES): outside.append(rel)
        rep["audio_outside_run_root_in_workdir"] = outside
        if outside: rep["issues"].append("audio files in the work directory outside the run root (reported, not deleted): %d" % len(outside))
    rep["status"] = "INCOMPLETE" if rep["issues"] else "COMPLETE"
    return rep

def run(run_root, pre_existing, rep_dir, exec_id, workdir=None, executed=True):
    """Notebook entry point. NEVER raises: it always writes audio_retention.json (status FAILED if the cleanup itself broke)."""
    try:
        rep = purge(str(run_root), pre_existing, str(rep_dir), str(workdir) if workdir else None) if executed else (
            {"status": "NOT_APPLICABLE", "scope_note": SCOPE_NOTE, "note": "the pilot stage was not started in this execution", "issues": []}
            if not os.path.exists(str(run_root)) else {"status": "INCOMPLETE", "scope_note": SCOPE_NOTE, "issues": ["a pilot run root exists although the pilot stage was not started: not deleted (not created by this execution)"]})
    except BaseException as e:
        rep = {"status": "FAILED", "scope_note": SCOPE_NOTE, "issues": ["cleanup raised: %r" % (e,)], "traceback_tail": traceback.format_exc()[-1500:]}
    rep["schema"] = "g13v6.audio_retention/1"; rep["exec_id"] = exec_id; rep["pilot_stage_started"] = bool(executed); rep["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(str(rep_dir), exist_ok=True); tmp = os.path.join(str(rep_dir), "audio_retention.json.part")
    with open(tmp, "w", encoding="utf-8") as f: json.dump(rep, f, indent=1)
    os.replace(tmp, os.path.join(str(rep_dir), "audio_retention.json")); print("audio retention:", rep["status"], "| deleted", rep.get("deleted_count", 0), "files", rep.get("deleted_bytes", 0), "B | issues", len(rep["issues"]))
    return rep

def verify(path):
    """Retention verdict on returned evidence. SEPARATE from acceptance: it never changes the checker's result."""
    if os.path.isdir(path):
        names = [os.path.relpath(os.path.join(r, f), path).replace(os.sep, "/") for r, _, fs in os.walk(path) for f in fs]; rd = lambda n: open(os.path.join(path, n), "rb").read()
    else:
        z = zipfile.ZipFile(path); names = z.namelist(); rd = z.read
    bad = []; need = lambda ok, why: ok or bad.append(why)
    if "audio_retention.json" not in names: return {"retention_verdict": "NOT_VERIFIED", "problems": ["audio_retention.json is missing (the cleanup step may not have run)"]}
    r = json.loads(rd("audio_retention.json")); meta = json.loads(rd("run_metadata.json")) if "run_metadata.json" in names else {}
    need(r.get("exec_id") == meta.get("exec_id") and meta.get("exec_id"), "exec_id differs from run_metadata")
    need(not [n for n in names if n.lower().endswith(AUDIO_SUFFIXES + (".zip", ".part"))], "audio-like or archive member inside the evidence")
    if meta.get("real_audio_touched") is False:
        need(r["status"] == "NOT_APPLICABLE", "pilot did not run but status is %s" % r["status"])
    else:
        need(r["status"] == "COMPLETE", "status is %s: %s" % (r["status"], r.get("issues", [])[:5])); need((r.get("after") or {}).get("audio_like_remaining") == [], "audio-like files remain")
        man = json.loads(rd("pilot_manifest.json")) if "pilot_manifest.json" in names else None; led = {}
        if "audio_provenance/ledger.jsonl" in names:
            for line in rd("audio_provenance/ledger.jsonl").decode("utf-8").splitlines():
                if line.strip(): x = json.loads(line); led[x["sample_id"]] = x
        need(bool(led), "per-sample ledger not preserved")
        if man: need({s["sample_id"] for s in man["samples"]} <= set(led), "ledger lacks some selected samples")
        ok = [v for v in led.values() if v.get("status") in ("VALID", "WARNING")]; need(all(v.get("pcm_sha256") and v.get("sha256") for v in ok), "an ok ledger row lacks file or PCM hash")
        c = r.get("ledger_check", {}); need(c.get("wav_sha256_matches_ledger") == c.get("wav_present"), "a WAV hash differed from the ledger before deletion")
        need(any(n.startswith("audio_provenance/store__") for n in names) or not ok, "FLAC shard sidecars (file and PCM hashes) not preserved")
    return {"retention_verdict": "RETENTION_VERIFIED" if not bad else "NOT_VERIFIED", "problems": bad, "status": r.get("status"), "scope_note": SCOPE_NOTE}

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--verify":
        v = verify(sys.argv[2]); print(json.dumps(v, indent=1)); sys.exit(0 if v["retention_verdict"] == "RETENTION_VERIFIED" else 1)
    print(__doc__); sys.exit(2)
