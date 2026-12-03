#!/usr/bin/env python3
"""Combine independent acceptance of several CP3.3 run archives (oldest -> newest). Each archive must pass its own integrity/provenance
checks; a component's status comes from the NEWEST valid archive in which that component was executed (earlier valid evidence is kept for
components a targeted rerun did not touch). Two criteria sets can be evaluated side by side: the OFFICIAL frozen v1 and an optional
PROPOSED amendment (informational only until the user approves it).
Usage: python3 -I cp33_combined_acceptance.py OUT.json --official CRIT_V1 [--proposed CRIT_V2] --run NAME=ZIP [--run NAME=ZIP ...]"""
import json
import os
import sys
import zipfile
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp33_acceptance_check as K  # noqa: E402


def consistency(zips):
    """Same checkpoint hash / torch / icefall commit across the archives that contribute evidence."""
    keys = OrderedDict()
    for name, zp in zips:
        z = zipfile.ZipFile(zp)
        def j(n):
            try:
                return json.loads(z.read(n))
            except Exception:
                return None
        inv, venv, ice = j("checkpoint_inventory.json"), j("env_venv.json"), j("icefall_info.json")
        keys[name] = dict(model_sha=(((inv or {}).get("artifacts") or {}).get("model.pt") or {}).get("sha256_computed"),
                          torch=((venv or {}).get("torch_detail") or {}).get("version"), icefall=(ice or {}).get("head"))
    vals = list(keys.values())
    return dict(per_run=keys, consistent=all(v == vals[0] for v in vals))


def main():
    a = sys.argv[1:]
    out = a[0]
    official = a[a.index("--official") + 1]
    proposed = a[a.index("--proposed") + 1] if "--proposed" in a else None
    runs = [(x.split("=", 1)[0], x.split("=", 1)[1]) for i, x in enumerate(a) if i and a[i - 1] == "--run"]
    res = OrderedDict(runs=[r[0] for r in runs], criteria=OrderedDict(official=official, proposed=proposed), per_run=OrderedDict(), final=OrderedDict())
    for crit_label, crit in (("official", official), ("proposed", proposed)):
        if not crit:
            continue
        per = OrderedDict()
        for name, zp in runs:
            snap = official                       # every archive carries the OFFICIAL (frozen) criteria snapshot
            per[name] = K.evaluate(zp, crit, False, snapshot_ref=snap)
        res["per_run"][crit_label] = OrderedDict((n, {"integrity_ok": s["integrity_ok"], "components": {c: v["status"] for c, v in s["components"].items()}}) for n, s in per.items())
        final = OrderedDict()
        for comp in per[runs[0][0]]["components"]:
            chosen = None
            for name, _ in runs:                  # oldest -> newest: newest executed valid evidence wins
                s = per[name]
                if s["integrity_ok"] and s["components"][comp]["status"] not in ("NOT_EXECUTED",):
                    chosen = (name, s["components"][comp])
            final[comp] = OrderedDict(status=chosen[1]["status"] if chosen else "NOT_EXECUTED", from_run=chosen[0] if chosen else None,
                                      reasons=chosen[1]["reasons"] if chosen else ["no valid run executed this component"],
                                      failed_checks=[c["id"] for c in chosen[1]["checks"] if c["result"] != "PASS"] if chosen else [])
        res["final"][crit_label] = final
    res["cross_run_consistency"] = consistency(runs)
    json.dump(res, open(out, "w"), indent=2)
    for lab, fin in res["final"].items():
        print(lab, {k: "%s(%s)" % (v["status"], v["from_run"]) for k, v in fin.items()})
    print("cross-run consistent:", res["cross_run_consistency"]["consistent"])


if __name__ == "__main__":
    main()
