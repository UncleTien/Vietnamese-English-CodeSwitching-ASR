"""Shared helpers for G1.2 stage scripts (stdlib only). A report = {"meta": {...exec_id, stage, mode...}, "status", "checks": [...]}"""
import json, os, sys, time, traceback

class Report:
    def __init__(self, stage, exec_id, mode, out):
        self.stage, self.exec_id, self.mode, self.out, self.checks, self.extra, self.t0 = stage, exec_id, mode, out, [], {}, time.time()
    def add(self, cid, ok, detail="", hard=True, kind="SYNTHETIC"):
        self.checks.append({"id": cid, "ok": bool(ok) if ok is not None else None, "state": "PASS" if ok else ("FAIL" if ok is not None else "INFO"), "hard": bool(hard), "detail": str(detail)[:1500], "evidence_kind": kind})
        print(("PASS " if ok else "FAIL " if ok is not None else "INFO ") + cid, str(detail)[:200]); return ok
    def blocked(self, cid, reason, hard=True, kind="SYNTHETIC"):
        # a criterion whose declared prerequisite did not PASS: recorded as BLOCKED (ok=None => never counted as PASS; a hard one still fails the stage)
        self.checks.append({"id": cid, "ok": None, "state": "BLOCKED", "hard": bool(hard), "detail": "BLOCKED: " + str(reason)[:600], "evidence_kind": kind})
        print("BLOCKED " + cid, str(reason)[:200]); return None
    def guard(self, cid, fn, hard=True):
        try: return fn()
        except Exception as e:
            self.add(cid, False, "EXCEPTION " + repr(e) + " | " + traceback.format_exc()[-600:], hard); return None
    def finalize(self):
        hard_fail = [c for c in self.checks if c["hard"] and c["ok"] is not True]
        status = "PASS" if self.checks and not hard_fail else "FAIL"
        doc = {"meta": {"exec_id": self.exec_id, "stage": self.stage, "mode": self.mode, "elapsed_seconds": round(time.time() - self.t0, 2), "python": sys.version.split()[0]},
               "status": status, "checks": self.checks, "hard_failures": [c["id"] for c in hard_fail], **self.extra}
        tmp = self.out + ".part"; json.dump(doc, open(tmp, "w"), indent=1, default=str); os.replace(tmp, self.out); return doc
