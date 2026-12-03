"""Deterministic EXACT-audio duplicate handling across splits (FIX-02). Key = SHA-256 of the decoded PCM16 samples (pcm_sha256 in the ledger).
Decisions depend ONLY on (sample_id, split, pcm hash) - never on materialisation order. Splits are never changed; master inventory untouched.
  same split only            -> FLAG (kept; redundancy, not leakage)
  train + one eval split     -> train copies EXCLUDED for training (reason EXACT_AUDIO_DUPLICATE_OF_EVAL_SPLIT); eval copy kept (flagged)
  validation + internal_test -> whole group QUARANTINED (NEEDS_REVIEW, reason EXACT_AUDIO_DUPLICATE_EVAL_SPLIT_CONFLICT), incl. any train copies
NOT covered: near-duplicates (re-encodings, trims, overlaps) need fingerprinting - reported as NOT_ASSESSED. A hash match is evidence of a duplicate,
and absence of a match is NOT evidence of speaker-disjointness or leakage-freeness."""
import collections

EVAL = ("validation", "internal_test")
USABLE = ("VALID", "WARNING")

def exact_duplicate_groups(ledger_state):
    g = collections.defaultdict(list)
    for sid, row in ledger_state.items():
        if row.get("status") in USABLE and row.get("pcm_sha256"):
            g[row["pcm_sha256"]].append(sid)
    return {h: sorted(ids) for h, ids in g.items() if len(ids) > 1}

def resolve(rows_by_id, groups):
    """-> {sample_id: {'decision': FLAG|EXCLUDE_TRAIN_COPY|QUARANTINE|KEEP_EVAL, 'reason': code, 'group': hash12, 'members': n}}"""
    out = {}
    for h, ids in sorted(groups.items()):
        ids = [i for i in ids if i in rows_by_id]
        if len(ids) < 2:
            continue
        splits = {rows_by_id[i]["split"] for i in ids}; ev = splits & set(EVAL)
        for i in ids:
            sp = rows_by_id[i]["split"]
            if len(splits) == 1:
                d = ("FLAG", "EXACT_AUDIO_DUPLICATE_WITHIN_SPLIT")
            elif len(ev) == 2:
                d = ("QUARANTINE", "EXACT_AUDIO_DUPLICATE_EVAL_SPLIT_CONFLICT")
            elif sp == "train":
                d = ("EXCLUDE_TRAIN_COPY", "EXACT_AUDIO_DUPLICATE_OF_EVAL_SPLIT")
            else:
                d = ("KEEP_EVAL", "EXACT_AUDIO_DUPLICATE_TRAIN_COPY_EXCLUDED")
            out[i] = {"decision": d[0], "reason": d[1], "group": h[:12], "members": len(ids)}
    return out
