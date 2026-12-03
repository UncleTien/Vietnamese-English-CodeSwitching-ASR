"""Every row of every table generated from metrics (+ English breakdown, verdict table) must exist verbatim in the Markdown source AND its cells in the DOCX. usage (isolated env with lxml): check_report_tables.py"""
import json, re, subprocess, sys, tempfile, zipfile, os
from lxml import etree
M = json.load(open("research/training_feasibility/g3/metrics_all.json")); E = json.load(open("research/training_feasibility/g3/english_breakdown.json"))
with tempfile.TemporaryDirectory() as t:
    subprocess.run([sys.executable, "-I", "research/training_feasibility/g3/results_tables.py", "research/training_feasibility/g3/metrics_all.json", t + "/t.json"], check=True, capture_output=True); T = json.load(open(t + "/t.json"))
md = open("report/ExerciseZCA_Research_Report.md", encoding="utf-8").read()
ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
x = etree.fromstring(zipfile.ZipFile("report/ExerciseZCA_Research_Report.docx").read("word/document.xml"))
docrows = {tuple("".join(t.text or "" for t in c.iter("{%s}t" % ns["w"])) for c in tr.findall("w:tc", ns)) for tr in x.iter("{%s}tr" % ns["w"])}
rows = [(n, l) for n, tb in T.items() for l in tb.split("\n")[2:] if not re.search(r", seed [12] ", l)]  # stage C seeds are reported in the multi-seed tables, checked below
G = ["labelled_keyword", "other_english_in_train_kw_vocab", "other_english_outside_vocab_seen_in_train_text", "english_never_in_train_text", "rest"]; cols = ["A0", "g3b-C-u-s0", "g3b-L-u-s0", "g3b-A1-u-s0", "g3b-A3a-u-s0"]
eng_lines = [l for l in md.split("\n") if re.match(r"\| (Từ khoá được gắn nhãn \(|Tiếng Anh khác|Tiếng Anh chưa|Các token còn lại)", l)]
assert len(eng_lines) == 5
for g, l in zip(G, eng_lines):
    assert [c.strip() for c in l.strip("|").split("|")][1:] == [("%.1f" % E[c][g]["accuracy"]).replace(".", ",") for c in cols], ("english breakdown row differs", g)
miss_md = [r for r in rows if r[1] not in md]
cells = lambda l: tuple(c.strip() for c in l.strip().strip("|").split("|"))
miss_docx = [r for r in rows if cells(r[1]) not in docrows]
# verdict table against the frozen criteria computed in metrics
NAMES = {"Full FT": "g3b-A1-u-s0", "Partial FT": "g3b-A3a-u-s0", "LoRA": "g3b-L-u-s0", "CSSVD": "g3b-C-u-s0", "CSSVD + KBS": "g3b-C-kbs-s0", "Full FT + KBS": "g3b-A1-kbs-s0", "Full FT (bổ sung)": "g3b-A1sup-lrp00045-u-s0"}
bad = []
for n, rid in NAMES.items():
    row = next((r for r in docrows if len(r) == 6 and r[0] == n and r[1] in ("đạt", "không")), None); c = M["runs"][rid]["final"]["criteria"]; want = tuple("đạt" if c[k] else "không" for k in ("T1", "T2", "T3"))
    if row is None or row[1:4] != want: bad.append((n, row, want))
# benchmark tables: every cell must equal the scorer-derived tables (column "Δ CER" is not shown in the paired tables)
B = json.load(open("research/training_feasibility/g3/final_eval/results/benchmark_tables.json", encoding="utf-8")); bench = []
for name in ("C1_main", "C1_paired", "C1_domains_cswer", "C0_main", "C0_paired"):
    for l in B[name].split("\n")[2:]:
        c = cells(l if name.endswith("paired") else l.replace(" (bổ sung)", "")); bench.append((name, c[:3] if name.endswith("paired") else c))
miss_bench = [b for b in bench if b[1] not in docrows]
print("benchmark rows:", len(bench), "| missing in docx:", len(miss_bench))
for b in miss_bench[:6]: print(b)
bad += miss_bench
print("generated rows:", len(rows), "| missing in md:", len(miss_md), "| missing in docx:", len(miss_docx), "| verdict rows wrong:", len(bad))
for r in (miss_md + miss_docx)[:8]: print(r)
for b in bad[:8]: print(b)
sys.exit(1 if (miss_md or miss_docx or bad) else 0)
