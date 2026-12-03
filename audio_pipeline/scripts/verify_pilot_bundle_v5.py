#!/usr/bin/env python3 -I
"""Local, read-only verification of a pilot bundle directory BEFORE you upload it as a private Kaggle Dataset. Uses the SAME resolver as the notebook (prep_v2.bundle_resolver) with the pins and embedded-source hashes
read from the locked notebook, so a bundle that passes here passes the notebook's bundle/attestation gates (modulo Kaggle's mount path). No network. usage: verify_pilot_bundle_v5.py BUNDLE_DIR [--notebook NB.ipynb]"""
import contextlib, io, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE); ROOT = os.path.dirname(AP); sys.path.insert(0, os.path.join(AP, "src"))
from prep_v2 import bundle_resolver_v5 as BR

def notebook_pins(nb_path):
    nb = json.load(open(nb_path, encoding="utf-8")); code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]; ns = {}
    with contextlib.redirect_stdout(io.StringIO()): exec(code[0], ns)                 # the CONFIG cell prints a banner
    t = next(x for x in code if "EMBEDDED_SHA256 =" in x); emb = json.loads(re.search(r"EMBEDDED_SHA256 = (\{.*?\n\})", t, re.S).group(1))
    return ns["CONFIG"]["PINS"], {k[len("src/"):]: v for k, v in emb.items() if k.startswith("src/prep_v2/")}, ns["CONFIG"]

def main(argv):
    if not argv or argv[0].startswith("-"): print(__doc__); return 2
    nb = argv[argv.index("--notebook") + 1] if "--notebook" in argv else os.path.join(ROOT, "notebooks", "Gipformer_G1_3_RealAudioPilot_v5_Kaggle.ipynb")
    pins, emb, cfg = notebook_pins(nb); root = os.path.abspath(argv[0]); v = BR.verify(root, pins, emb); a = BR.verify_attestation(root, pins, cfg["ATTESTATION_NAME"]) if v["ok"] else {"ok": False, "reasons": ["not checked: bundle invalid"]}
    ok = v["ok"] and a["ok"]; print(json.dumps({"bundle": root, "ok": ok, "bundle_reasons": v["reasons"], "attestation_reasons": a["reasons"], "files": v["files"], "notebook": os.path.relpath(nb, ROOT)}, indent=1)); return 0 if ok else 1

if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
