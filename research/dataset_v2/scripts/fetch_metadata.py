#!/usr/bin/env python3
"""Fetch metadata+transcript (NO audio) of a HF dataset via the Dataset Server /rows API.

Resumable: pages already present in OUT are skipped. Stdlib only.
Usage: python3 -I fetch_metadata.py CONFIG_JSON OUT_JSONL [workers] [delay_sec]
The Dataset Server is rate-limited (HTTP 429 observed at 4 workers/no delay);
use workers=1, delay>=1.0 and 429 back-off.
"""
import json, sys, time, urllib.request, urllib.parse, urllib.error, threading
from concurrent.futures import ThreadPoolExecutor

cfg = json.load(open(sys.argv[1]))
out_path = sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
delay = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
L = cfg["page_length"]
base = cfg["datasets_server_rows_url"]

def get(offset, retries=12):
    q = urllib.parse.urlencode(dict(dataset=cfg["dataset_id"], config="default",
                                    split="train", offset=offset, length=L))
    for a in range(retries):
        try:
            with urllib.request.urlopen(base + "?" + q, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            time.sleep(min(15 * (a + 1), 120) if e.code == 429 else min(2 ** a, 30))
        except Exception:
            time.sleep(min(2 ** a, 30))
        finally:
            time.sleep(delay)
    raise RuntimeError(f"offset {offset} failed")

first = get(0)
total = first["num_rows_total"]
done = set()
try:
    for line in open(out_path, encoding="utf-8"):
        done.add(json.loads(line)["_offset"])
except FileNotFoundError:
    pass
lock = threading.Lock()
f = open(out_path, "a", encoding="utf-8")

def work(off):
    if off in done:
        return 0
    d = first if off == 0 else get(off)
    lines = []
    for i, r in enumerate(d["rows"]):
        row = r["row"]
        row.pop("audio", None)
        row["_offset"] = off
        row["_row_idx"] = r["row_idx"]
        lines.append(json.dumps(row, ensure_ascii=False))
    with lock:
        f.write("\n".join(lines) + "\n"); f.flush()
    return len(lines)

n = 0
with ThreadPoolExecutor(workers) as ex:
    for k in ex.map(work, range(0, total, L)):
        n += k
print("total_rows_reported", total, "newly_written", n)
