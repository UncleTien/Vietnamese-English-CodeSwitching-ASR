#!/usr/bin/env python3
"""Evidence-reuse validity: for each CP3.3 stage, is the code REACHABLE from the stage entry point identical between two source sets?
Static analysis: function-level hashes of the (whitespace-normalised) SOURCE TEXT of each function (nested functions included; stable across Python
versions, unlike ast.dump), module-level constants referenced, and TOL keys read via C.TOL["key"]. Reachability follows same-module calls, `alias.func`
calls through import aliases and `from m import f` names. Conservative: VALID only if nothing reachable differs.
API:  fingerprint(dirs, stage) -> dict ; compare(fp_a, fp_b) -> (changed_functions, changed_constants, changed_tol_keys)
CLI:  evidence_reuse_check.py SNAP_A_DIR SNAP_B_DIR OUT.json"""
import ast
import hashlib
import json
import os
import re
import sys

MODS = ["cp33_core", "cp33_icefall", "cp33_peft_stages", "cp33_opt_resource", "cp33_ddp_worker", "cp33_stage", "cp3_build", "cp3_lib", "weighted_transducer"]
ENTRY = {"stock": [("cp33_icefall", "run_stock")], "weighted": [("cp33_icefall", "run_weighted")], "lora": [("cp33_peft_stages", "run_lora")],
         "spectral": [("cp33_peft_stages", "run_spectral")], "cssvd": [("cp33_peft_stages", "run_cssvd")], "optimizer": [("cp33_opt_resource", "run_optimizer")],
         "resource": [("cp33_opt_resource", "run_resource")], "ddp": [("cp33_stage", "run_ddp"), ("cp33_ddp_worker", "main")],
         "preflight": [("cp33_icefall", "run_preflight")]}
EXTRA = {"cp33_icefall": [("cp3_build", "build_model"), ("cp3_build", "add_paths"), ("weighted_transducer", "weighted_loss"), ("weighted_transducer", "forward_transducer_per_utt")]}
DYN = ("run_stock", "run_weighted", "run_lora", "run_cssvd", "run_optimizer", "run_resource", "run_preflight", "main", "load_model")


def _norm(seg):
    return re.sub(r"\s+", " ", re.sub(r"#[^\n]*", "", seg or "")).strip()


def load(dirs):
    if isinstance(dirs, str):
        dirs = [dirs]
    out = {}
    for m in MODS:
        for d in dirs:
            p = os.path.join(d, m + ".py")
            if os.path.exists(p):
                src = open(p, encoding="utf-8").read()
                out[m] = (ast.parse(src), src)
                break
    return out


def h(src, node):
    return hashlib.sha256(_norm(ast.get_source_segment(src, node)).encode()).hexdigest()[:16]


def index(tree):
    funcs, consts, aliases = {}, {}, {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[n.name] = n
        elif isinstance(n, ast.ClassDef):
            for b in n.body:
                if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    funcs[n.name + "." + b.name] = b
            funcs[n.name] = n
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if isinstance(t, ast.Name):
                    consts[t.id] = n
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                aliases.setdefault(a.asname or a.name, (a.name, None))
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                aliases.setdefault(a.asname or a.name, (n.module, a.name))
    return funcs, consts, aliases


def reach(mods, entries):
    idx = {m: index(t) for m, (t, _) in mods.items()}
    seen, consts, tolkeys, stack = set(), set(), set(), list(entries)
    while stack:
        m, f = stack.pop()
        if (m, f) in seen or m not in idx or f not in idx[m][0]:
            continue
        seen.add((m, f))
        funcs, cons, aliases = idx[m]
        for n in ast.walk(funcs[f]):
            if isinstance(n, ast.Call):
                fn = n.func
                if isinstance(fn, ast.Name):
                    if fn.id in funcs:
                        stack.append((m, fn.id))
                        if isinstance(funcs[fn.id], ast.ClassDef):
                            stack += [(m, k) for k in funcs if k.startswith(fn.id + ".")]
                    elif fn.id in aliases and aliases[fn.id][1] and aliases[fn.id][0] in idx:
                        stack.append((aliases[fn.id][0], aliases[fn.id][1]))
                elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in aliases and aliases[fn.value.id][0] in idx:
                    mod = aliases[fn.value.id][0]
                    stack.append((mod, fn.attr))
                    if isinstance(idx[mod][0].get(fn.attr), ast.ClassDef):
                        stack += [(mod, k) for k in idx[mod][0] if k.startswith(fn.attr + ".")]
            if isinstance(n, ast.Name) and n.id in cons:
                consts.add((m, n.id))
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in aliases and aliases[n.value.id][0] in idx:
                tm = aliases[n.value.id][0]
                if n.attr in idx[tm][1]:
                    consts.add((tm, n.attr))
                if n.attr in idx[tm][0]:
                    stack.append((tm, n.attr))
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) and n.value.attr == "TOL" and isinstance(n.slice, ast.Constant):
                tolkeys.add(n.slice.value)
        if f in DYN:
            stack += EXTRA.get(m, [])
    return seen, consts, tolkeys, idx


def tol_values(mods):
    if "cp33_core" not in mods:
        return {}
    tree, src = mods["cp33_core"]
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TOL" for t in n.targets) and isinstance(n.value, ast.Dict):
            return {k.value: _norm(ast.get_source_segment(src, v)) for k, v in zip(n.value.keys, n.value.values) if isinstance(k, ast.Constant)}
    return {}


def fingerprint(dirs, stage):
    mods = load(dirs)
    seen, consts, tolkeys, idx = reach(mods, ENTRY[stage])
    tv = tol_values(mods)
    return {"stage": stage, "functions": {"%s.%s" % k: h(mods[k[0]][1], idx[k[0]][0][k[1]]) for k in sorted(seen)},
            "constants": {"%s.%s" % k: h(mods[k[0]][1], idx[k[0]][1][k[1]]) for k in sorted(consts) if k[1] != "TOL"},
            "tol_keys": {k: hashlib.sha256(tv.get(k, "<absent>").encode()).hexdigest()[:16] for k in sorted(tolkeys)}}


def compare(a, b):
    cf = sorted(k for k in set(a["functions"]) | set(b["functions"]) if a["functions"].get(k) != b["functions"].get(k))
    cc = sorted(k for k in set(a["constants"]) | set(b["constants"]) if a["constants"].get(k) != b["constants"].get(k))
    ct = sorted(k for k in set(a["tol_keys"]) | set(b["tol_keys"]) if a["tol_keys"].get(k) != b["tol_keys"].get(k))
    return cf, cc, ct


def main():
    a, b, out = sys.argv[1:4]
    res = {"snapshot_A": a, "snapshot_B": b, "hashing": "normalised source text of each reachable function", "stages": {}}
    for st in ENTRY:
        fa, fb = fingerprint(a, st), fingerprint(b, st)
        cf, cc, ct = compare(fa, fb)
        res["stages"][st] = {"reachable_functions": len(set(fa["functions"]) | set(fb["functions"])), "changed_functions": cf, "changed_constants": cc, "changed_tol_keys": ct,
                             "tol_keys_read": sorted(set(fa["tol_keys"]) | set(fb["tol_keys"])), "verdict": "VALID" if not (cf or cc or ct) else "INVALIDATED"}
    json.dump(res, open(out, "w"), indent=2)
    for st, v in res["stages"].items():
        print("%-10s %-12s fn=%3d changed=%s consts=%s tol=%s" % (st, v["verdict"], v["reachable_functions"], v["changed_functions"][:6], v["changed_constants"], v["changed_tol_keys"]))


if __name__ == "__main__":
    main()
