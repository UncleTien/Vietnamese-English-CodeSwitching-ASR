"""Training-manifest adapter matching the audited notebook loader contract (C84/C85): CSV id,audio_path,text,duration,token_count.
Only rows that are text-ELIGIBLE and audio-VALID/WARNING-free are exported; <unk>-containing rows are refused. No Lhotse assumed."""
import csv, io, os
from .util import atomic_write_bytes

COLS = ["id", "audio_path", "text", "duration", "token_count"]

def export_training_csv(rows, out_path, tokenizer, audio_root="", require_status=("ELIGIBLE",), verify_checksum=False):
    """rows: reconciled manifest rows. Returns (n_written, refused list). A row needs final ELIGIBLE status, an audio path AND a recorded audio checksum;
    with verify_checksum=True the WAV on disk must also exist and match that SHA-256 (never exports unverified audio)."""
    buf = io.StringIO(newline=""); w = csv.writer(buf, lineterminator="\n"); w.writerow(COLS)
    n, refused = 0, []
    for r in rows:
        if r["asr_training_eligibility"] not in require_status:
            refused.append((r["sample_id"], "NOT_" + "/".join(require_status))); continue
        if not r.get("audio_path"):
            refused.append((r["sample_id"], "NO_AUDIO_PATH")); continue
        if not r.get("audio_checksum") or r.get("audio_validation_status") not in ("VALID", "WARNING"):
            refused.append((r["sample_id"], "AUDIO_NOT_VALIDATED")); continue
        if verify_checksum:
            from .util import sha256_file
            p = os.path.join(audio_root, r["audio_path"])
            if not os.path.isfile(p) or sha256_file(p) != r["audio_checksum"]:
                refused.append((r["sample_id"], "AUDIO_FILE_MISSING_OR_CHECKSUM_MISMATCH")); continue
        ids = tokenizer.sp.encode(r["normalized_text"], out_type=int)
        if not ids or tokenizer.unk in ids:
            refused.append((r["sample_id"], "UNK_OR_EMPTY")); continue
        w.writerow([r["sample_id"], os.path.join(audio_root, r["audio_path"]), r["normalized_text"], r["duration_sec"], len(ids)]); n += 1
    atomic_write_bytes(out_path, buf.getvalue().encode("utf-8"))
    return n, refused
