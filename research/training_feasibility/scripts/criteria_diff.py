#!/usr/bin/env python3
"""Criterion-by-criterion diff of two criteria files. Usage: criteria_diff.py V1.json V2.json OUT.md"""
import json
import sys

v1, v2 = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
def idx(v):
    return {c["id"]: (comp, c) for comp, spec in v["components"].items() for c in spec["checks"]}
a, b = idx(v1), idx(v2)
def fmt(c):
    val = c["value"]
    s = json.dumps(val) if not isinstance(val, list) or len(val) <= 3 else "[%d names: %s … %s]" % (len(val), val[0].split("encoder.encoders.")[-1], val[-1].split("encoder.encoders.")[-1])
    return "`%s` %s %s (%s)" % ("/".join(map(str, c["path"])), c["op"], s, c["level"])
rows, n = [], {"UNCHANGED": 0, "REPLACED": 0, "ADDED": 0, "REMOVED": 0}
for cid in sorted(set(a) | set(b), key=lambda x: (x.split("-")[0], int(x.split("-")[1]))):
    if cid in a and cid in b:
        same = {k: a[cid][1][k] for k in ("file", "path", "op", "value", "level", "if_missing")} == {k: b[cid][1][k] for k in ("file", "path", "op", "value", "level", "if_missing")}
        st = "UNCHANGED" if same else "REPLACED"
    else:
        st = "ADDED" if cid in b else "REMOVED"
    n[st] += 1
    comp = (a.get(cid) or b.get(cid))[0]
    rows.append((cid, comp.replace("CP3.3-", ""), st, fmt(a[cid][1]) if cid in a else "—", fmt(b[cid][1]) if cid in b else "—"))
out = ["# Criteria diff v1 (frozen, official) vs %s\n" % v2["version"], "Counts: %s\n" % n, "| ID | Component | Change | v1 | v2 (proposed) |", "|---|---|---|---|---|"]
out += ["| %s | %s | **%s** | %s | %s |" % r for r in rows if r[2] != "UNCHANGED"]
out += ["", "Unchanged (%d): %s" % (n["UNCHANGED"], ", ".join(r[0] for r in rows if r[2] == "UNCHANGED"))]
open(sys.argv[3], "w").write("\n".join(out) + "\n")
print(n)
