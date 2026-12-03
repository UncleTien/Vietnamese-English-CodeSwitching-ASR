#!/usr/bin/env python3
"""Build the human QA listening package from a LOCAL copy of the G1.4 export (private; never publish). Stratified, deterministic. The review form is EMPTY: nothing here is a human judgement.
usage: human_qa.py EXPORT_DIR OUT_DIR"""
import collections, csv, hashlib, html, io, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))

def key(s): return hashlib.sha256(s.encode()).hexdigest()

def main(export, out):
    if os.path.exists(out): raise SystemExit("refusing to overwrite " + out)
    rows = {}
    for n in ("train_manifest.jsonl", "validation_manifest.jsonl", "excluded_manifest.jsonl"):
        for l in open(os.path.join(export, n), encoding="utf-8"): r = json.loads(l); r["_manifest"] = n.split("_")[0]; rows[r["sample_id"]] = r
    have = {s: r for s, r in rows.items() if r["shard"]}
    dis = json.load(open(os.path.join(HERE, "transcript", "label_disagreement.json")))
    kwcat = collections.defaultdict(list); kp = os.path.join(HERE, "keywords", "keyword_mismatches.csv")
    if os.path.isfile(kp):
        for k in csv.DictReader(open(kp, encoding="utf-8-sig")): kwcat[k["sample_id"]].append("%s: %s" % (k["keyword_normalized"], k["category"][2:]))
    freq = collections.Counter(w for r in rows.values() if r["_manifest"] == "train" for w in r["normalized_target_words"])
    picked = {}
    def take(name, ids, k):
        n = 0
        for s in ids:
            if n >= k: break
            if s in picked: picked[s].append(name); continue
            picked[s] = [name]; n += 1
    by = lambda f, order=None: sorted((s for s, r in have.items() if f(r)), key=order or key)
    take("audio_excluded_or_review", by(lambda r: r["_manifest"] == "excluded"), 10)
    take("audio_warning", by(lambda r: r["audio_status"] == "WARNING" and r["_manifest"] != "excluded"), 10)
    take("english_dense", sorted(have, key=lambda s: (-sum(w.isascii() for w in have[s]["normalized_target_words"]), -len(have[s]["normalized_target_words"]), key(s))), 10)
    take("rare_keyword_train_freq_le2", by(lambda r: r["_manifest"] == "train" and any(freq[w] <= 2 for w in r["normalized_target_words"])), 12)
    take("labelled_keyword_absent_from_text", by(lambda r: not all(r["keyword_present_in_text"])), 8)
    take("label_versions_disagree_most", sorted(have, key=lambda s: (-dis.get(s, 0.0), key(s))), 8)
    take("validation_random", by(lambda r: r["_manifest"] == "validation"), 10)
    take("random_control", by(lambda r: True, lambda s: key("control|" + s)), 10)
    os.makedirs(os.path.join(out, "audio"))
    order = sorted(picked, key=lambda s: (picked[s][0], key(s))); zips = {}
    cols = ["n", "sample_id", "manifest", "strata", "duration_sec", "audio_flags", "exclusion_reasons", "labelled_keywords", "keyword_present_in_text", "keyword_mismatch_category", "transcript_normalized", "transcript_raw", "audio_file",
            "REVIEW_audio_usable(y/n)", "REVIEW_transcript_matches(y/partly/n)", "REVIEW_english_words_correct(y/n/na)", "REVIEW_keywords_spoken(y/n/na)", "REVIEW_corrected_transcript", "REVIEW_notes", "REVIEW_reviewer_and_date"]
    table = []
    for i, s in enumerate(order, 1):
        r = have[s]; z = zips.get(r["shard"]) or zips.setdefault(r["shard"], zipfile.ZipFile(os.path.join(export, r["shard"] + ".flacshard")))
        b = z.read(r["member"]); assert hashlib.sha256(b).hexdigest() == r["flac_sha256"], "hash mismatch " + s
        fn = "audio/%02d_%s.flac" % (i, s)
        with open(os.path.join(out, fn), "wb") as f: f.write(b)
        table.append({"n": i, "sample_id": s, "manifest": r["_manifest"], "strata": "|".join(picked[s]), "duration_sec": r["duration_sec"], "audio_flags": "|".join(r["audio_flags"]), "exclusion_reasons": "|".join(r["exclusion_reasons"]),
                      "labelled_keywords": "; ".join(r["normalized_target_words"]), "keyword_present_in_text": "; ".join("y" if x else "n" for x in r["keyword_present_in_text"]), "keyword_mismatch_category": "; ".join(kwcat.get(s, [])), "transcript_normalized": r["text"], "transcript_raw": r["raw_text"], "audio_file": fn})
    with open(os.path.join(out, "review_form.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(table)
    e = html.escape
    # separate group: near-duplicate matches between DIFFERENT videos (a machine detector's output; only listening can confirm)
    dup = json.load(open(os.path.join(export, "duplicates_report.json"))) if os.path.isfile(os.path.join(export, "duplicates_report.json")) else {"near": {"matches": []}}
    pairs = sorted((m for m in dup["near"]["matches"] if not m.get("same_video") and m["a"] in have and m["b"] in have), key=lambda m: (m["a"], m["b"]))
    os.makedirs(os.path.join(out, "pairs"), exist_ok=True); ptable = []
    pcols = ["pair", "sample_a", "split_a", "sample_b", "split_b", "bit_error_rate", "offset_seconds_a_minus_b", "audio_a", "audio_b", "transcript_a", "transcript_b",
             "REVIEW_shared_audio(same/partly/different)", "REVIEW_what_is_shared(speech/music_or_jingle/other)", "REVIEW_notes", "REVIEW_reviewer_and_date"]
    for i, m in enumerate(pairs, 1):
        row = {"pair": i, "bit_error_rate": round(m["ber"], 4), "offset_seconds_a_minus_b": round(m["offset_frames"] * 64 / 5500, 2)}
        for side in ("a", "b"):
            s = m[side]; r = have[s]; z = zips.get(r["shard"]) or zips.setdefault(r["shard"], zipfile.ZipFile(os.path.join(export, r["shard"] + ".flacshard")))
            b = z.read(r["member"]); assert hashlib.sha256(b).hexdigest() == r["flac_sha256"], "hash mismatch " + s
            fn = "pairs/pair%02d_%s_%s.flac" % (i, side, s)
            with open(os.path.join(out, fn), "wb") as f: f.write(b)
            row.update({"sample_" + side: s, "split_" + side: r["_manifest"], "audio_" + side: fn, "transcript_" + side: r["text"]})
        ptable.append(row)
    with open(os.path.join(out, "review_form_pairs.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=pcols); w.writeheader(); w.writerows(ptable)
    pbody = "<h2>Nhóm riêng: %d cặp near-duplicate khác video (máy phát hiện, chưa ai xác nhận)</h2>" % len(ptable) + "".join(
        "<section><h3>Cặp %d <small>BER %s</small></h3><p>A: %s (%s)</p><audio controls preload=none src='%s'></audio><p>%s</p><p>B: %s (%s)</p><audio controls preload=none src='%s'></audio><p>%s</p></section>" %
        (t["pair"], t["bit_error_rate"], e(t["sample_a"]), e(t["split_a"]), e(t["audio_a"]), e(t["transcript_a"]), e(t["sample_b"]), e(t["split_b"]), e(t["audio_b"]), e(t["transcript_b"])) for t in ptable)
    body = "".join("<section><h3>%d. %s <small>%s · %s</small></h3><audio controls preload=none src='%s'></audio><p><b>Chuẩn hoá:</b> %s</p><p><b>Gốc:</b> %s</p><p>Keyword gắn nhãn: %s (có trong text: %s)<br>Cờ audio: %s · Lý do loại: %s</p></section>" %
                   (t["n"], e(t["sample_id"]), e(t["manifest"]), e(t["strata"]), e(t["audio_file"]), e(t["transcript_normalized"]), e(t["transcript_raw"]), e(t["labelled_keywords"]), e(t["keyword_present_in_text"]), e(t["audio_flags"] or "-"), e(t["exclusion_reasons"] or "-")) for t in table)
    page = "<!doctype html><meta charset=utf-8><title>G1.4 human QA (private)</title><style>body{font:15px/1.5 system-ui;max-width:52rem;margin:2rem auto;padding:0 1rem}section{border-top:1px solid #ccc;padding:.5rem 0}audio{width:100%}small{color:#666}</style><h1>G1.4 human QA — riêng tư, không phân phối lại</h1><p>Đọc <code>HUONG_DAN.md</code> trước. Nghe từng mẫu và ghi kết quả vào <code>review_form.csv</code> (cặp: <code>review_form_pairs.csv</code>), chỉ ở các cột REVIEW_*. Transcript và nhãn keyword đều do máy tạo, chưa ai kiểm.</p>" + body + pbody
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f: f.write(page)
    guide = """# Hướng dẫn human QA — G1.4 (riêng tư, không phân phối lại)

Mở `index.html` bằng trình duyệt để nghe. Ghi kết quả vào hai file CSV (mở bằng Excel/Numbers/LibreOffice), **chỉ** điền các cột `REVIEW_*`. Không sửa cột khác, không đổi tên file. Lưu lại dạng CSV UTF-8.
Nghe bằng tai nghe; được nghe lại nhiều lần. Chỉ ghi điều bạn nghe thấy; không chắc thì ghi `partly` và giải thích ở notes. Đừng coi transcript hay nhãn keyword là đúng sẵn.

## review_form.csv (mỗi dòng một mẫu)
| Cột | Giá trị | Nghĩa |
|---|---|---|
| REVIEW_audio_usable | y / n | n nếu không nghe được lời, méo/clipping nặng, hoặc gần như không có tiếng nói |
| REVIEW_transcript_matches | y / partly / n | y: đúng nội dung, tối đa bỏ qua từ đệm; partly: sai/thiếu/thừa 1 vài từ; n: sai nhiều hoặc lệch đoạn |
| REVIEW_english_words_correct | y / n / na | các từ tiếng Anh trong transcript có đúng với lời nói không; na nếu không có |
| REVIEW_keywords_spoken | y / n / na | các keyword gắn nhãn có THỰC SỰ được nói không (kể cả khi không có trong transcript). Nhiều keyword: ghi lần lượt, ví dụ `y; n` |
| REVIEW_corrected_transcript | text | chỉ khi partly/n: ghi lời bạn nghe được |
| REVIEW_notes | text | nhạc nền, nhiều người nói, cắt cụt đầu/cuối, clipping... |
| REVIEW_reviewer_and_date | tên, ngày | bắt buộc: dòng không có mục này được coi là CHƯA review |

## review_form_pairs.csv (cặp near-duplicate khác video)
`REVIEW_shared_audio`: same (cùng một đoạn audio) / partly (chung một phần) / different. `REVIEW_what_is_shared`: speech / music_or_jingle / other. Nếu cặp chéo train–validation là cùng LỜI NÓI thì đó là rò rỉ: ghi rõ vào notes.

## Hoàn thành khi
Mọi dòng của cả hai file có đủ REVIEW_* bắt buộc và người review. Tiêu chí frozen yêu cầu tối thiểu 40 mẫu do NGƯỜI nghe. Gửi lại hai file CSV; chưa có thì trạng thái vẫn không phải TRAINING_DATA_READY.
"""
    with open(os.path.join(out, "HUONG_DAN.md"), "w", encoding="utf-8") as f: f.write(guide)
    info = {"status": "NOT_REVIEWED", "cross_video_near_duplicate_pairs": len(ptable), "review_form_pairs_sha256_as_issued": hashlib.sha256(open(os.path.join(out, "review_form_pairs.csv"), "rb").read()).hexdigest(), "samples": len(table), "by_primary_stratum": dict(collections.Counter(t["strata"].split("|")[0] for t in table)), "by_manifest": dict(collections.Counter(t["manifest"] for t in table)),
            "review_form_sha256_as_issued": hashlib.sha256(open(os.path.join(out, "review_form.csv"), "rb").read()).hexdigest()}
    json.dump(info, open(os.path.join(out, "qa_package.json"), "w"), indent=1); print(json.dumps(info, indent=1))

if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
