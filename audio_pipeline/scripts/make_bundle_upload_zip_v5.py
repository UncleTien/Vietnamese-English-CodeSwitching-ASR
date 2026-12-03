#!/usr/bin/env python3 -I
"""Create ONE upload ZIP of the verified v5 pilot bundle, OUTSIDE the bundle directory (so no ZIP can ever end up inside it). Refuses: an invalid bundle (same resolver/pins as the notebook), an output path inside the bundle directory, an existing output.
The ZIP holds exactly the 8 allowlisted files at its root (deterministic order and timestamps). Whether Kaggle extracts a ZIP unchanged is NOT verified; the notebook records what is actually mounted. usage: make_bundle_upload_zip_v5.py OUT.zip [BUNDLE_DIR]"""
import os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); AP = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(AP, "src"))
import verify_pilot_bundle_v5 as VB
from prep_v2 import bundle_resolver_v5 as BR

def main(argv):
    if not argv: print(__doc__); return 2
    out = os.path.abspath(argv[0]); bundle = os.path.abspath(argv[1]) if len(argv) > 1 else os.path.join(AP, "dist", "g13v5-pilot-bundle")
    if os.path.commonpath([out, bundle]) == bundle: print("refusing: the output must be OUTSIDE the bundle directory"); return 2
    if os.path.exists(out): print("refusing to overwrite an existing file: " + out); return 2
    pins, emb, cfg = VB.notebook_pins(os.path.join(os.path.dirname(AP), "notebooks", "Gipformer_G1_3_RealAudioPilot_v5_Kaggle.ipynb")); v = BR.verify(bundle, pins, emb); a = BR.verify_attestation(bundle, pins, cfg["ATTESTATION_NAME"]) if v["ok"] else {"ok": False}
    if not (v["ok"] and a["ok"]): print("refusing: the bundle does not verify:", v["reasons"]); return 1
    os.makedirs(os.path.dirname(out), exist_ok=True); tmp = out + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in sorted(BR.REQUIRED_FILES):
            zi = zipfile.ZipInfo(rel, date_time=(2026, 11, 26, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED; zi.external_attr = 0o644 << 16; z.writestr(zi, open(os.path.join(bundle, rel), "rb").read())
    os.replace(tmp, out); print("wrote %s (%d bytes, %d files)" % (out, os.path.getsize(out), len(BR.REQUIRED_FILES))); return 0

if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
