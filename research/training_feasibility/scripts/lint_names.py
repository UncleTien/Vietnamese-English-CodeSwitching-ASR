#!/usr/bin/env python3
"""Tiny undefined-name linter (no third-party deps): reports names that are loaded but never bound anywhere in the file
(any scope) and are not builtins. Catches typos/missing imports in code that cannot be run locally (k2/icefall stages)."""
import ast
import builtins
import sys


def check(path):
    tree = ast.parse(open(path).read())
    bound = set(dir(builtins)) | {"__file__", "__name__"}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            bound.update(n.names)
    bad = sorted({(n.id, n.lineno) for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound})
    return bad


if __name__ == "__main__":
    rc = 0
    for p in sys.argv[1:]:
        for name, ln in check(p):
            print("%s:%d undefined name %r" % (p, ln, name))
            rc = 1
    sys.exit(rc)
