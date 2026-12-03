"""Storage accounting design (G1). Components are NAMED, each with a value and a status MEASURED / DERIVED / ASSUMED / UNMEASURED. UNMEASURED items have NO number and make the
budget INCOMPLETE (the preflight refuses to certify). No cache size is hard-coded: the cache bound is whatever remains after ALL other components and the failure headroom."""
GiB = 2 ** 30
FLAC_RATIO_UNMEASURED = None            # must come from the real-data pilot; the synthetic ratio is NOT used

REQUIRED = ["venv", "pretrained_checkpoint", "icefall_and_overlay", "audio_shards_live", "audio_shard_cache", "temporary_files", "decoding_tmp",
            "training_checkpoints", "reports_logs", "parallel_arm_extra", "recovery_headroom"]

class BudgetIncomplete(RuntimeError): pass
class BudgetExceeded(RuntimeError): pass

def build_budget(total_free_bytes, components):
    """components: {name: {'bytes': int|None, 'status': str, 'note': str}}. Returns report; raises nothing (see certify)."""
    missing = [n for n in REQUIRED if n not in components]
    unmeasured = [n for n in REQUIRED if n in components and (components[n].get("bytes") is None or components[n].get("status") == "UNMEASURED")]
    known = sum(c["bytes"] for c in components.values() if c.get("bytes") is not None)
    return {"free_bytes": total_free_bytes, "required_components": REQUIRED, "missing": missing, "unmeasured": unmeasured, "known_total_bytes": known,
            "remaining_bytes": total_free_bytes - known, "complete": not missing and not unmeasured, "components": components}

def certify(report):
    if not report["complete"]: raise BudgetIncomplete(f"budget incomplete: missing={report['missing']} unmeasured={report['unmeasured']}")
    if report["remaining_bytes"] < 0: raise BudgetExceeded(f"over budget by {-report['remaining_bytes']} bytes")
    return True

def wav_bytes(hours): return int(hours * 3600 * 32000)
def pcm_hours_to_gib(hours): return wav_bytes(hours) / GiB
