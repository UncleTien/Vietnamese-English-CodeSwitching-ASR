"""exp1-p2-v1 membership integration (metadata only). The master manifest is the base; the policy is RE-APPLIED here and compared with the candidate files
and the policy's expected counts. internal_test is NEVER selectable for materialisation (final-evaluation split; no audio at this checkpoint)."""
import collections
from .util import sha256_obj

EXPECTED = {"train": 36590, "validation": 4592, "internal_test": 4617, "records": 45799}
MATERIALISABLE = ("train", "validation")

class MembershipError(RuntimeError): pass

def apply_policy(master_rows, policy):
    inc = policy["include_if"]; bad = set(inc["normalization_confidence_category_not_in"]); ok = set(inc["text_asr_eligibility"])
    return [r for r in master_rows if r.get("text_asr_eligibility") in ok and r.get("normalization_confidence_category") not in bad]

def check_counts(rows, expected=EXPECTED):
    c = collections.Counter(r["split"] for r in rows); c["records"] = len(rows)
    if len({r["sample_id"] for r in rows}) != len(rows): raise MembershipError("duplicate sample_id in selection")
    bad = {k: (c.get(k, 0), v) for k, v in expected.items() if c.get(k, 0) != v}
    if bad: raise MembershipError(f"membership counts differ (got, expected): {bad}")
    return dict(c)

def select_for_materialization(rows, splits=MATERIALISABLE, allow_internal_test=False):
    """Records to materialise (later, after the rights gate). internal_test is refused unless explicitly allowed (it is not, in this checkpoint)."""
    if "internal_test" in splits and not allow_internal_test:
        raise MembershipError("internal_test must not be materialised (final evaluation only; not authorised)")
    out = [r for r in rows if r["split"] in splits]
    return sorted(out, key=lambda r: r["sample_id"])

def cross_check_candidates(selected_all, candidate_rows):
    a = {r["sample_id"]: r["split"] for r in selected_all}; b = {r["sample_id"]: r["split"] for r in candidate_rows}
    if a != b: raise MembershipError(f"policy re-application differs from candidate files: only_policy={len(set(a)-set(b))} only_candidates={len(set(b)-set(a))} split_diff={sum(1 for k in a.keys()&b.keys() if a[k]!=b[k])}")
    return True

def selection_fingerprint(rows): return sha256_obj(sorted((r["sample_id"], r["split"]) for r in rows))
