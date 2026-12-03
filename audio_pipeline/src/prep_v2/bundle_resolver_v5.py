"""Pilot-bundle resolver (G1.3 v5; same rules as v4 - only the manifest is the UNCOMPRESSED `pilot_manifest_min.jsonl` after Kaggle was seen to decompress `.gz` uploads - plus a diagnostic `observed` inventory). stdlib only; no network. Finds the private-dataset bundle under the Kaggle input root and accepts it ONLY when (a) exactly one candidate directory exists, (b) its file inventory equals the
allowlist EXACTLY (no missing file, no extra file such as a stray report ZIP, no symlink), (c) SHA256SUMS agrees with every file, (d) every pinned hash/field matches, (e) the attestation verifies. Missing, ambiguous or invalid bundles are
REJECTED; there is never a fallback to an unverified bundle and the attestation gate is never skipped. Verifying is read-only."""
import glob, hashlib, json, os

REQUIRED_FILES = ("SHA256SUMS", "SOURCE_MANIFEST.json", "exp1_p2_v1_policy.json", "prep_v2.json", "pilot_manifest_min.jsonl", "preflight3_acceptance_attestation.json",
                  "hf_metadata_evidence/hf_metadata_report.json", "hf_metadata_evidence/row_group_table.csv")
MARKER = "SOURCE_MANIFEST.json"
MAX_WALK_DEPTH, MAX_WALK_ENTRIES = 4, 20000

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def inventory(root):
    """-> (set of relative file paths, problems). Symlinks (files or directories) are problems; nothing is followed."""
    files, problems = set(), []
    for dp, dn, fs in os.walk(root, followlinks=False):
        for d in list(dn):
            if os.path.islink(os.path.join(dp, d)): problems.append("symlinked directory: " + os.path.relpath(os.path.join(dp, d), root)); dn.remove(d)
        for f in fs:
            p = os.path.join(dp, f); rel = os.path.relpath(p, root).replace(os.sep, "/")
            if os.path.islink(p): problems.append("symlink: " + rel)
            files.add(rel)
    return files, problems

def find_candidates(configured, slug, input_root):
    """Real paths of every directory that could be the bundle: the configured path, <input>/<slug>, <input>/datasets/*/<slug>, and any directory (bounded walk) that carries SOURCE_MANIFEST.json."""
    c = set()
    for p in [configured, os.path.join(input_root, slug)] + sorted(glob.glob(os.path.join(input_root, "datasets", "*", slug))):
        if p and os.path.isdir(p): c.add(os.path.realpath(p))
    if os.path.isdir(input_root):
        n = 0; base = os.path.realpath(input_root).rstrip(os.sep).count(os.sep)
        for dp, dn, fs in os.walk(input_root, followlinks=False):
            n += len(fs) + len(dn)
            if n > MAX_WALK_ENTRIES: break
            if os.path.realpath(dp).count(os.sep) - base >= MAX_WALK_DEPTH: dn[:] = []
            if MARKER in fs: c.add(os.path.realpath(dp))
    return sorted(c)

def verify(root, pins, embedded_src):
    """Exact-inventory + hash verification of ONE candidate. Never raises: returns {ok, reasons, files}."""
    r = {"root": root, "ok": False, "reasons": [], "files": {}, "observed": {}}
    try:
        files, problems = inventory(root); r["reasons"] += problems
        r["observed"] = {k: {"bytes": os.path.getsize(os.path.join(root, k)), "sha256": sha256_file(os.path.join(root, k)) if os.path.getsize(os.path.join(root, k)) <= 64 * 2 ** 20 else "NOT_HASHED_TOO_LARGE"} for k in sorted(files) if os.path.isfile(os.path.join(root, k)) and not os.path.islink(os.path.join(root, k))}
        missing = sorted(set(REQUIRED_FILES) - files); extra = sorted(files - set(REQUIRED_FILES))
        if missing: r["reasons"].append("missing required files: %s" % missing)
        if extra: r["reasons"].append("unexpected extra files (the bundle must contain exactly the allowlist): %s" % extra[:10])
        if r["reasons"]: return r
        P = lambda rel: os.path.join(root, rel); r["files"] = {k: {"bytes": os.path.getsize(P(k)), "sha256": sha256_file(P(k))} for k in sorted(files)}
        sums = {}
        for l in open(P("SHA256SUMS"), encoding="utf-8").read().splitlines():
            if l.strip(): h, k = l.split("  ", 1); sums[k] = h
        if set(sums) != set(REQUIRED_FILES) - {"SHA256SUMS"}: r["reasons"].append("SHA256SUMS does not list exactly the allowlist")
        r["reasons"] += ["SHA256SUMS mismatch: " + k for k, h in sums.items() if k in r["files"] and r["files"][k]["sha256"] != h]
        H = lambda k: r["files"][k]["sha256"]; sm = json.load(open(P("SOURCE_MANIFEST.json")))
        for ok, why in ((H("pilot_manifest_min.jsonl") == pins["MIN_MANIFEST_SHA256"], "minimal manifest sha256 != pinned"), (H("exp1_p2_v1_policy.json") == pins["POLICY_SHA256"], "policy sha256 != pinned"),
                        (H("hf_metadata_evidence/row_group_table.csv") == pins["RG_TABLE_SHA256"] and H("hf_metadata_evidence/hf_metadata_report.json") == pins["EVIDENCE_REPORT_SHA256"], "metadata evidence sha256 != pinned"),
                        (H("preflight3_acceptance_attestation.json") == pins["ATTEST_SHA256"], "attestation sha256 != pinned"),
                        (sm.get("pilot_manifest_min_jsonl_sha256") == pins["MIN_MANIFEST_SHA256"] and sm.get("policy_sha256") == pins["POLICY_SHA256"], "SOURCE_MANIFEST disagrees with the pins"),
                        (sm.get("membership") == pins["EXPECTED_COUNTS"], "membership counts != frozen"), (sm.get("source_files") == embedded_src, "bundle built from different prep_v2 sources than this notebook embeds"),
                        (sm.get("contains_audio") is False and sm.get("contains_credentials") is False and sm.get("contains_transcripts_or_labels_or_spans") is False, "bundle declares audio/credentials/transcripts")):
            if not ok: r["reasons"].append(why)
    except Exception as e: r["reasons"].append("bundle unreadable: %r" % (e,))
    r["ok"] = not r["reasons"]; return r

def verify_attestation(root, pins, name="preflight3_acceptance_attestation.json"):
    try:
        a = json.load(open(os.path.join(root, name))); bad = [w for ok, w in [(sha256_file(os.path.join(root, name)) == pins["ATTEST_SHA256"], "attestation sha256 != pinned"),
              (a.get("checker_overall") == "PASS" and a.get("mode") == "SYNTHETIC_PREFLIGHT", "not a PASS of SYNTHETIC_PREFLIGHT"), (a.get("run_exec_id") == pins["PREFLIGHT3_EXEC_ID"], "exec id"),
              (a.get("zip_sha256") == pins["PREFLIGHT3_ZIP_SHA256"], "zip sha256"), (a.get("checker_output_sha256") == pins["PREFLIGHT3_CHECKER_OUTPUT_SHA256"], "checker output sha256"), (a.get("criteria_sha256") == pins["G12_CRITERIA_SHA256"], "criteria sha256")] if not ok]
        return {"ok": not bad, "reasons": bad}
    except Exception as e: return {"ok": False, "reasons": ["attestation unreadable: %r" % (e,)]}

def resolve(configured, slug, input_root, pins, embedded_src, attestation_name="preflight3_acceptance_attestation.json"):
    """status: RESOLVED | MISSING | AMBIGUOUS | INVALID. Only RESOLVED has ok=True and a root; the attestation is verified against that root (never skipped)."""
    cands = find_candidates(configured, slug, input_root); out = {"status": None, "ok": False, "root": None, "candidates": cands, "input_root": input_root, "slug": slug, "configured": configured, "reasons": [], "verification": None, "attestation": None, "observed": None}
    if not cands: out["status"] = "MISSING"; out["reasons"].append("no bundle directory found: attach the private Kaggle Dataset '%s' (expected %s or a directory carrying %s under %s)" % (slug, os.path.join(input_root, slug), MARKER, input_root)); return out
    if len(cands) > 1: out["status"] = "AMBIGUOUS"; out["reasons"].append("%d candidate bundle directories (refusing to choose): %s" % (len(cands), cands)); return out
    v = verify(cands[0], pins, embedded_src); out["verification"] = v; out["root"] = cands[0]; out["observed"] = v.get("observed")
    if not v["ok"]: out["status"] = "INVALID"; out["reasons"] += v["reasons"]; out["root"] = None; return out
    a = verify_attestation(cands[0], pins, attestation_name); out["attestation"] = a
    if not a["ok"]: out["status"] = "INVALID"; out["reasons"] += ["attestation: " + w for w in a["reasons"]]; out["root"] = None; return out
    out["status"], out["ok"] = "RESOLVED", True; return out
