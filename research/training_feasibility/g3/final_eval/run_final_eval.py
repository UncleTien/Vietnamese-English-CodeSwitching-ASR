#!/usr/bin/env python3
"""Frozen execution: decode a list of frozen models on one track, freeze (hash) all hypotheses, THEN score them with the composed scorer in FINAL mode (no gate is bypassed).
usage: run_final_eval.py decode TRACK MODEL_ID...   |   score TRACK PHASE_TAG MODEL_ID...   (A0 is the paired baseline)"""
import datetime, hashlib, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))); os.chdir(REPO)
SCR = os.environ["GIPBENCH_SCRATCH"]
PY = SCR + "/lh_env/bin/python"; BASE = SCR + "/g3/pre/model.pt"; ICE = SCR + "/icefall_pin"; SCORER = os.environ.get("GIPBENCH_SCORER_SRC", os.path.join(HERE, "scorer_composed", "src"))
AUDIO = os.path.join(REPO, "audio_pipeline/outputs/gipbench_eval_audio")
PACKAGE = os.environ.get("GIPBENCH_PACKAGE", os.path.join(REPO, "gipbench-bench-v1.1.2"))
TRACKS = {"C1": "cs_ggroup_v1", "C0": "code_switch_v1"}; RES = os.path.join(HERE, "results")
FOLDER = {"C1": "cs_ggroup_v1", "C0": "code_switch_v1_exact"}          # C0: the Linux x86_64 rebuild whose 658 files equal the locked audio_sha256 (c0_integrity.json)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=SCORER)
PAIRS = [("g3b-C-u-s0", "g3b-L-u-s0"), ("g3b-C-u-s0", "g3b-A1-u-s0"), ("g3b-C-u-s0", "g3b-A1sup-lrp00045-u-s0"), ("g3b-C-kbs-s0", "g3b-C-u-s0"), ("g3b-A1-kbs-s0", "g3b-A1-u-s0")]

def decode(track, models):
    bench = TRACKS[track]
    if track == "C0":          # refuse to decode unless every C0 file equals the locked hash
        for row in map(json.loads, open(os.path.join(AUDIO, FOLDER[track], "manifest.jsonl"), encoding="utf-8")): assert sha(os.path.join(AUDIO, FOLDER[track], row["audio"])) == row["audio_sha256"], "C0 audio differs from the lock"
    for m in models:
        out = os.path.join(RES, track, m)
        if os.path.isfile(os.path.join(out, "run_meta.json")): print(track, m, "already decoded", flush=True); continue
        os.makedirs(out, exist_ok=True); t = time.time()
        with open(os.path.join(out, "decode.log"), "a") as lf:
            r = subprocess.run([PY, "-B", os.path.join(HERE, "gipbench_decode.py"), os.path.join(AUDIO, FOLDER[track]), m, out, BASE, ICE, SCORER], stdout=lf, stderr=subprocess.STDOUT)
        meta = json.load(open(os.path.join(out, "run_meta.json"))) if r.returncode == 0 else {}
        print(datetime.datetime.now().strftime("%H:%M:%S"), "DECODED" if r.returncode == 0 else "FAILED", track, m, "wall %.0fs rtf %s" % (time.time() - t, meta.get("rtf")), flush=True)

def evaluate(track, hyp_dir, out, baseline=None):
    bench = TRACKS[track]; man = os.path.join(AUDIO, FOLDER[track], "manifest.jsonl")
    cmd = [PY, "-B", "-m", "gipbench.bench.evaluate", "--benchmark", os.path.join(PACKAGE, "manifests/%s.benchmark.yaml" % bench), "--manifest", man, "--hyps", os.path.join(hyp_dir, "hyps.jsonl"), "--run-meta", os.path.join(hyp_dir, "run_meta.json"), "--mode", "final", "--out", out, "--system", "exercisezca_" + os.path.basename(hyp_dir)]
    if track == "C0": cmd += ["--catalog", os.path.join(PACKAGE, "manifests/code_switch_v1.catalog.tsv")]
    if baseline: cmd += ["--baseline-hyps", os.path.join(baseline, "hyps.jsonl")]
    os.makedirs(out, exist_ok=True); r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    open(os.path.join(out, "evaluate.log"), "w").write("$ " + " ".join(os.path.relpath(c, REPO) if c.startswith(REPO) else c for c in cmd) + "\nrc=%d\n%s\n%s" % (r.returncode, r.stdout, r.stderr))
    print("EVAL", track, os.path.relpath(out, RES), "rc", r.returncode, r.stdout.strip().split("\n")[-1][:230] if r.stdout.strip() else r.stderr[-300:], flush=True)
    return r.returncode

def score(track, tag, models):
    frz = os.path.join(RES, track, "hypotheses_frozen_%s.json" % tag)
    H = {m: {f: sha(os.path.join(RES, track, m, f)) for f in ("hyps.jsonl", "run_meta.json")} for m in models}
    if os.path.exists(frz): assert json.load(open(frz))["files"] == H, "hypotheses changed after they were frozen"
    else:
        json.dump({"frozen_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "note": "written BEFORE the scorer read any reference for these systems", "files": H}, open(frz, "x"), indent=1); os.chmod(frz, 0o444)
    a0 = os.path.join(RES, track, "A0"); assert os.path.isfile(os.path.join(a0, "hyps.jsonl"))
    for m in models: evaluate(track, os.path.join(RES, track, m), os.path.join(RES, track, m, "score_vs_A0"), None if m == "A0" else a0)
    have = {m for m in os.listdir(os.path.join(RES, track)) if os.path.isfile(os.path.join(RES, track, m, "score_vs_A0", "summary.json"))}
    for a, b in PAIRS:
        out = os.path.join(RES, track, "pairs", "%s__minus__%s" % (a, b))
        if a in have and b in have and not os.path.isfile(os.path.join(out, "summary.json")): evaluate(track, os.path.join(RES, track, a), out, os.path.join(RES, track, b))

if __name__ == "__main__":
    if sys.argv[1] == "decode": decode(sys.argv[2], sys.argv[3:])
    else: score(sys.argv[2], sys.argv[3], sys.argv[4:])
