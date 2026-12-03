#!/usr/bin/env python3
"""LOCAL metadata-only verification of the pinned dataset's Parquet layout (no Kaggle, no upload, no audio, no transcripts/labels, no token).
Only the footer and the `id` column chunks of every shard are requested, with explicit HTTP Range requests (prep_v2.hf_meta). Every other column (audio, text, labels...) is never requested; the audit checks
EVERY non-id column chunk of every shard against EVERY network request. DEFAULT = PLAN ONLY (no network). --execute needs --budget-ledger: a persistent cumulative byte ledger (application-layer bytes received,
including the Hub API call, retries and repeated reads) shared by all runs; the budget can never be reset implicitly and a request that could exceed the remaining budget is not sent.
  g13_hfmeta_local.py --ids-manifest M --out-dir OUT [--execute --budget-ledger L] [--max-shards N] [--per-shard-budget-mib 8] [--total-budget-mib 64]
Needs python 3.12 + pyarrow==25.0.1 + numpy<2 (no huggingface_hub, torch, lhotse, k2). --fixture-dir is for tests only."""
import argparse, csv, gzip, hashlib, json, os, sys, time, urllib.parse, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from prep_v2 import hf_meta as H, rights_gate as RG
REPO = "nhatminh/code_switch_OM"; PIN = RG.PINNED_REVISION; MiB = 2 ** 20; UA = "g13-hfmeta-local/1 (metadata-only; public dataset; no token)"

class BudgetStop(BaseException): pass          # BaseException: HttpRangeSource's retry loop catches Exception only, so a budget stop is never retried

def parse_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--ids-manifest", required=True); a.add_argument("--out-dir", required=True); a.add_argument("--execute", action="store_true"); a.add_argument("--budget-ledger", default=None); a.add_argument("--max-shards", type=int, default=0)
    a.add_argument("--per-shard-budget-mib", type=float, default=8.0); a.add_argument("--total-budget-mib", type=float, default=64.0); a.add_argument("--fixture-dir", default=None); a.add_argument("--exec-id", default=None); a.add_argument("--fixture-ignore-range", action="store_true")
    return a.parse_args()

class Meter:
    """Cumulative application-layer byte meter shared by the Hub API call and every Range request of THIS process, seeded with the bytes already spent by earlier runs (ledger)."""
    def __init__(self, remaining): self.remaining, self.consumed, self.api_bytes = int(remaining), 0, 0
    def reserve(self, n):
        if self.consumed + n > self.remaining: raise BudgetStop("remaining cumulative budget %d B would be exceeded by a request of %d B (already used in this run: %d B)" % (self.remaining, n, self.consumed))

class RecordingOpener:
    """Wraps the real (or fixture) opener: before each request it reserves the requested bytes against the cumulative budget; it records Range, status, Content-Range, final host and bytes actually read."""
    def __init__(self, meter, inner=None): self.meter, self.log, self.inner = meter, [], inner
    def __call__(self, url, headers):
        a, b = headers["Range"].split("=")[1].split("-"); want = int(b) - int(a) + 1; self.meter.reserve(want)
        if self.inner: resp = self.inner(url, headers)
        else: resp = urllib.request.urlopen(urllib.request.Request(url, headers={**headers, "User-Agent": UA}), timeout=60)
        rec = {"unit": url.split("/resolve/", 1)[1].split("/", 1)[1], "range": headers["Range"], "want": want, "status": resp.status, "content_range": (resp.headers.get("Content-Range") if resp.headers else None),
               "final_host": urllib.parse.urlparse(getattr(resp, "url", url) or url).netloc, "bytes_read": 0}; self.log.append(rec); orig = resp.read; meter = self.meter
        def rd(n=-1, _o=orig, _r=rec): d = _o(n); _r["bytes_read"] += len(d); meter.consumed += len(d); return d
        resp.read = rd; return resp

def api_revision(meter, fixture):
    """ONE public Hub API call (no token): revision sha + file list. Bytes counted against the budget."""
    if fixture: return PIN, []
    req = urllib.request.Request("https://huggingface.co/api/datasets/%s/revision/%s" % (REPO, PIN), headers={"User-Agent": UA, "Accept": "application/json"}); meter.reserve(1 << 20)
    with urllib.request.urlopen(req, timeout=60) as r: body = r.read((1 << 20) + 1); meter.consumed += len(body); meter.api_bytes += len(body)
    if len(body) > (1 << 20): raise BudgetStop("Hub API response larger than 1 MiB")
    d = json.loads(body); return d["sha"], sorted(s["rfilename"] for s in d.get("siblings", []))

def pct(a, q):
    import numpy as np
    return float(np.percentile(a, q)) if len(a) else None
def stats(a): return {"n": len(a), "min": min(a), "median": pct(a, 50), "p95": pct(a, 95), "max": max(a), "mean": sum(a) / len(a), "total": sum(a)} if a else {"n": 0}
def est_seconds(oid):
    try: s, e = oid.rsplit("_", 2)[1:]; return max(0.0, (int(e) - int(s)) / 1000.0)
    except Exception: return 0.0
def ceil_to(x, unit): return int(-(-x // unit) * unit)

def main():
    A = parse_args(); exec_id = A.exec_id or "g13-hfmeta-local-%s" % time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()); total_budget = int(A.total_budget_mib * MiB)
    plan = {"mode": "PLAN_ONLY (no network access)" if not A.execute else "EXECUTE", "repo": REPO, "pinned_revision": PIN, "url_pattern": H.hf_url(REPO, PIN, "data/train-<NNNNN>-of-<MMMMM>.parquet"), "hub_api_call": "GET /api/datasets/%s/revision/<PIN> (no token; bytes counted)" % REPO,
            "per_shard_requests": "8-byte tail, exact footer, 1-byte size probe, one id-column-chunk range per row group, plus a second footer read for the independent audit", "columns_requested": ["id"], "columns_never_requested": "audio, text, labels and every other column (checked per request)",
            "token_sent": False, "upload": "none", "per_shard_budget_bytes": int(A.per_shard_budget_mib * MiB), "cumulative_total_budget_bytes": total_budget, "budget_ledger": A.budget_ledger, "max_shards": A.max_shards or "all",
            "expected_total_bytes_INFERRED": "~2-6 MB (49,729 ids + 51 footers); NOT measured", "out_dir": os.path.abspath(A.out_dir)}
    if not A.execute: print(json.dumps(plan, indent=1)); return 0
    if not A.budget_ledger: raise SystemExit("REFUSING: --execute requires --budget-ledger (a persistent cumulative byte ledger; the budget is never reset implicitly)")
    led = json.load(open(A.budget_ledger)) if os.path.exists(A.budget_ledger) else {"budget_bytes": total_budget, "runs": []}
    if led["budget_bytes"] != total_budget: raise SystemExit("REFUSING: ledger budget %d != --total-budget-mib %d: the budget cannot be changed implicitly" % (led["budget_bytes"], total_budget))
    used0 = sum(r["bytes_received"] for r in led["runs"]); remaining = total_budget - used0
    if remaining <= 0: raise SystemExit("REFUSING: cumulative budget exhausted (%d of %d bytes used)" % (used0, total_budget))
    rows = [json.loads(l) for l in gzip.open(A.ids_manifest, "rt", encoding="utf-8")]
    extra = {k for r in rows for k in r} - {"original_sample_id", "source_row_locator"}
    if extra: raise SystemExit("REFUSING: the manifest has fields other than the two ids (%s). Build it with build_ids_only_manifest.py: no transcripts/labels may be loaded." % sorted(extra))
    snap = sorted(({"id": r["original_sample_id"], "_row_idx": int(r["source_row_locator"].split("#")[1])} for r in rows), key=lambda r: r["_row_idx"]); os.makedirs(A.out_dir, exist_ok=True)
    meter = Meter(remaining); t0 = time.time(); fails = []; per_unit, ids_by_unit, bad_w, audio_w, rgtab, srcs = {}, {}, {}, {}, [], {}; schema_hashes, codecs, first_schema = {}, {}, None; sha = None; units = []; all_units = 0
    rec = RecordingOpener(meter, H.LocalFileRangeOpener(A.fixture_dir, honour_range=not A.fixture_ignore_range) if A.fixture_dir else None)
    try:
        sha, files = api_revision(meter, bool(A.fixture_dir))
        units = sorted(os.path.relpath(os.path.join(r, f), A.fixture_dir) for r, _, fs in os.walk(os.path.join(A.fixture_dir, "data")) for f in fs if f.endswith(".parquet")) if A.fixture_dir else sorted(f for f in files if f.startswith("data/train-") and f.endswith(".parquet"))
        all_units = len(units)
        if A.max_shards: units = units[:A.max_shards]
        for u in units:
            src = H.HttpRangeSource(H.hf_url(REPO, PIN, u), opener=rec); srcs[u] = src
            per_rg, rep = H.read_ids(src, budget_bytes=int(A.per_shard_budget_mib * MiB)); size = src.size(); md, f2 = H.read_footer(src, size)           # second footer read: independent audit windows
            ids_by_unit[u] = [i for rg in per_rg for i in rg]; paths = [md.schema.column(i).path for i in range(md.num_columns)]
            audio_w[u] = [w for p in paths if p.startswith("audio") for w in H.column_windows(md, p)]; bad_w[u] = [w for p in paths if p != "id" for w in H.column_windows(md, p)]     # EVERY non-id column chunk
            sch = md.schema.to_arrow_schema().remove_metadata(); schema_hashes[u] = hashlib.sha256(str(sch).encode()).hexdigest()[:16]; first_schema = first_schema or str(sch)
            codecs[u] = sorted({md.row_group(0).column(i).compression for i in range(md.num_columns)}); ab = rep["audio_bytes_per_row_group"]; k = 0
            for g, n in enumerate(rep["rows_per_row_group"]):
                secs = sum(est_seconds(i) for i in ids_by_unit[u][k:k + n]); k += n; rgtab.append({"unit": u, "row_group": g, "rows": n, "audio_bytes": ab[g], "est_audio_seconds": round(secs, 2)})
            per_unit[u] = {"file_size": size, "num_row_groups": rep["num_row_groups"], "num_rows": rep["num_rows"], "footer_bytes": rep["footer_bytes_requested"], "id_bytes": rep["id_read_bytes_requested"], "audio_chunk_bytes_total": rep["forbidden_chunk_bytes"].get("audio"),
                           "columns": rep["columns"], "schema_hash": schema_hashes[u], "compression": codecs[u], "http_bytes_received": src.stats["http_bytes_received"]}
    except BudgetStop as e: fails.append("STOPPED: BudgetStop: %s" % e)
    except (H.RangeNotHonored, H.RangeBudgetExceeded, H.ForbiddenRange, H.TransientRangeError, H.SchemaError) as e: fails.append("STOPPED: %s: %s" % (type(e).__name__, e))
    except Exception as e: fails.append("STOPPED: %s: %s" % (type(e).__name__, str(e)[:300]))
    aud = []
    for r in rec.log:
        a_, b_ = r["range"].split("=")[1].split("-"); s_, e_ = int(a_), int(b_) + 1; ov = lambda ws: any(s_ < we and ws_ < e_ for ws_, we in ws if we > ws_)
        cr = r["content_range"] or ""; ok_cr = False
        try: rng, tot = cr.split(" ")[1].split("/"); ca, cb = rng.split("-"); ok_cr = (int(ca) == s_ and int(cb) == e_ - 1)
        except Exception: pass
        aud.append({**r, "start": s_, "end_excl": e_, "content_range_exact": ok_cr, "length_exact": r["bytes_read"] == e_ - s_, "overlaps_audio_chunk": ov(audio_w.get(r["unit"], [])), "overlaps_non_id_column": ov(bad_w.get(r["unit"], []))})
    total_app = meter.consumed; all206 = bool(aud) and all(r["status"] == 206 for r in aud); exact = bool(aud) and all(r["content_range_exact"] and r["length_exact"] for r in aud)
    mapping = {"checked_rows": sum(len(v) for v in ids_by_unit.values())}
    if units and len(units) == all_units and not fails:
        from prep_v2 import shards as SH
        mp = SH.validate_shard_mapping(units, lambda u: ids_by_unit[u], snap); mapping.update({"mode": "FULL", "verified": mp["verified"], "mapped": mp["mapped"], "snapshot_rows": mp["snapshot_rows"], "issues": mp["n_issues"]})
    else:
        flat = [i for u in units for i in ids_by_unit.get(u, [])]; mapping.update({"mode": "PREFIX (first %d of %d shards)" % (len(units), all_units), "verified": bool(flat) and flat == [s["id"] for s in snap[:len(flat)]], "issues": None})
    ab_all = [r["audio_bytes"] for r in rgtab]; rows_all = [r["rows"] for r in rgtab]; secs_all = [r["est_audio_seconds"] for r in rgtab]; bps = (sum(ab_all) / sum(secs_all)) if sum(secs_all) else None
    cols_ok = bool(per_unit) and all("id" in v["columns"] and any(c.startswith("audio") for c in v["columns"]) for v in per_unit.values()); same_schema = len(set(schema_hashes.values())) == 1
    checks = {"H1_revision_matches_pin": sha == PIN, "H2_mapping_verified": bool(mapping.get("verified")), "H3_schema_id_and_audio_leaves_and_identical_across_shards": cols_ok and same_schema,
              "H4_all_206_exact_content_range_and_body_length": all206 and exact, "H5_no_request_overlaps_audio_or_any_non_id_column_chunk": bool(aud) and not any(r["overlaps_non_id_column"] or r["overlaps_audio_chunk"] for r in aud),
              "H6_budgets_respected": not fails and total_app <= remaining and all(v["http_bytes_received"] <= A.per_shard_budget_mib * MiB for v in per_unit.values()), "H7_no_full_shard_transfer": bool(per_unit) and all(v["http_bytes_received"] < 0.05 * v["file_size"] for v in per_unit.values())}
    prop = None
    if ab_all and bps:
        mx = max(ab_all); mean_rg_s = sum(secs_all) / len(secs_all); need = -(-3600 * 1.5 // mean_rg_s) if mean_rg_s else None; mean_b = sum(ab_all) / len(ab_all)
        prop = {"status": "PROPOSED ONLY - NOT SET, NOT AN AUTHORISATION; crude first-order numbers (see g13_pilot_feasibility.py for the membership-aware analysis)", "current_proposal": {"max_download_bytes": 1024 * MiB, "max_rowgroup_audio_bytes": 320 * MiB},
                "largest_row_group_bytes": mx, "current_proposal_fits": {"largest_row_group_le_320MiB": mx <= 320 * MiB}}
    ledger_run = {"exec_id": exec_id, "out_dir": os.path.abspath(A.out_dir), "bytes_received": total_app, "api_bytes": meter.api_bytes, "requests": len(aud), "retries": sum(s.stats["retries"] for s in srcs.values()), "shards_read": len(units), "stopped": fails, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    led["runs"].append(ledger_run); json.dump(led, open(A.budget_ledger, "w"), indent=1); used_total = sum(r["bytes_received"] for r in led["runs"])
    report = {"report_schema": "g13.hf_metadata_report/2", "exec_id": exec_id, "executed_utc": ledger_run["utc"], "plan": plan, "pinned_revision": PIN, "hub_sha": sha, "shards_total": all_units, "shards_read": len(units), "checks": checks, "all_pass": all(checks.values()), "stopped": fails, "mapping": mapping,
              "parquet_schema": {"columns_first_shard": next(iter(per_unit.values()))["columns"] if per_unit else None, "arrow_schema_first_shard": first_schema, "schema_hash_per_shard": schema_hashes, "compression_per_shard": codecs},
              "row_groups": {"count": len(rgtab), "per_shard": {u: per_unit[u]["num_row_groups"] for u in per_unit}, "rows": stats(rows_all), "audio_bytes_MEASURED_from_footer": stats(ab_all), "est_audio_seconds_DERIVED_from_id_suffix": stats(secs_all), "audio_bytes_per_estimated_second_DERIVED": bps},
              "http": {"requests": len(aud), "bytes_received_application_layer": total_app, "hub_api_bytes": meter.api_bytes, "retries": ledger_run["retries"], "all_206": all206, "content_range_and_length_exact": exact, "final_hosts": sorted({r["final_host"] for r in aud}), "wall_seconds": round(time.time() - t0, 2),
                       "note": "application-layer bytes of the Hub API response and the Range responses; network-level bytes are >= these (TLS, headers, socket buffers); retried requests that failed before a body was read cost 0 here but are counted in `retries`"},
              "budget": {"cumulative_budget_bytes": total_budget, "used_before_this_run": used0, "used_by_this_run": total_app, "used_total_after": used_total, "remaining_after": total_budget - used_total, "ledger": os.path.abspath(A.budget_ledger)},
              "request_audit": {"requests": len(aud), "overlapping_an_audio_chunk": sum(1 for r in aud if r["overlaps_audio_chunk"]), "overlapping_any_non_id_column_chunk": sum(1 for r in aud if r["overlaps_non_id_column"]), "file": "request_audit.csv"},
              "per_unit": per_unit, "proposed_bounds": prop, "contains": "no transcripts, no labels, no sample ids, no source video ids, no audio"}
    json.dump(report, open(os.path.join(A.out_dir, "hf_metadata_report.json"), "w"), indent=1, default=str)
    with open(os.path.join(A.out_dir, "row_group_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["unit", "row_group", "rows", "audio_bytes", "est_audio_seconds"]); w.writeheader(); [w.writerow(r) for r in rgtab]
    with open(os.path.join(A.out_dir, "request_audit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["unit", "range", "want", "status", "content_range", "content_range_exact", "length_exact", "final_host", "bytes_read", "start", "end_excl", "overlaps_audio_chunk", "overlaps_non_id_column"]); w.writeheader(); [w.writerow({k: r[k] for k in w.fieldnames}) for r in aud]
    print(json.dumps({"all_pass": report["all_pass"], "checks": checks, "stopped": fails, "shards_read": len(units), "row_groups": len(rgtab), "bytes_received": total_app, "budget_remaining_after": total_budget - used_total, "requests": len(aud), "out_dir": os.path.abspath(A.out_dir)}, indent=1))
    return 0 if report["all_pass"] else 1

if __name__ == "__main__": sys.exit(main())
