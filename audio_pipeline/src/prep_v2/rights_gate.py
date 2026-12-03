"""Hard rights gate (G0) with an EXPLICIT configuration contract.

Contract (the ONLY way to open the gate): a PROJECT-level mapping
    {"dataset": {"license_status": <one of RESOLVED_VALUES>,
                 "real_audio_execution_approved_by_user": True,          # the literal bool True, set by the USER
                 "approved_dataset_revision": "<the pinned 40-char revision>"}}
It is passed as `rights=` (a RightsContext or that mapping) - NEVER read out of the audio configuration (`AUDIO_CFG`), which has no `dataset` section; handing
the audio cfg to the gate therefore fails CLOSED with an explicit "wrong configuration nesting" message instead of silently opening or silently blocking.
There is no default, environment override, free-text confirmation, fallback source or optional callback that can open it. Public availability of the dataset
is not an input. Only synthetic sources (declaring `synthetic = True`) bypass it, and a synthetic source never reaches real audio."""
PINNED_REVISION = "21beffb18c4974550a4bec66adb59c516cad1947"
RESOLVED_VALUES = frozenset({"LICENSE_RESOLVED_WRITTEN_PERMISSION", "LICENSE_RESOLVED_INTERNAL_DATASET"})

class RightsGateClosed(PermissionError): pass

class RightsContext:
    """Immutable view of the authorisation facts. Build with from_project_config(); `reason` is None only when cleared."""
    __slots__ = ("license_status", "approved_by_user", "approved_revision", "reason")
    def __init__(self, license_status=None, approved_by_user=None, approved_revision=None, reason=None):
        object.__setattr__(self, "license_status", license_status); object.__setattr__(self, "approved_by_user", approved_by_user)
        object.__setattr__(self, "approved_revision", approved_revision); object.__setattr__(self, "reason", reason)
    def __setattr__(self, k, v): raise AttributeError("RightsContext is immutable")

def from_project_config(cfg):
    if isinstance(cfg, RightsContext): return cfg
    if not isinstance(cfg, dict): return RightsContext(reason="no rights configuration supplied")
    if "dataset" not in cfg:
        hint = " (looks like the AUDIO configuration: pass the PROJECT config that contains the `dataset` section)" if ("target_sample_rate" in cfg or "batch_size" in cfg) else ""
        return RightsContext(reason="wrong configuration nesting: missing `dataset` section" + hint)
    ds = cfg["dataset"]
    if not isinstance(ds, dict): return RightsContext(reason="`dataset` section is not a mapping")
    st, ap, rv = ds.get("license_status"), ds.get("real_audio_execution_approved_by_user"), ds.get("approved_dataset_revision")
    why = None
    if st not in RESOLVED_VALUES: why = f"license_status={st!r} is not a RESOLVED value"
    elif ap is not True: why = "real_audio_execution_approved_by_user is not the literal True"
    elif rv != PINNED_REVISION: why = f"approved_dataset_revision={rv!r} does not equal the pinned revision"
    return RightsContext(st, ap, rv, why)

def is_cleared(cfg): return from_project_config(cfg).reason is None

def require_cleared(cfg, what="real-audio operation"):
    c = from_project_config(cfg)
    if c.reason is not None: raise RightsGateClosed(f"{what} blocked: {c.reason}")
    return True

def make_check(cfg, what="real-audio operation"):
    """Closure over the context at CALL time of make_check (a later mutation of the dict cannot reopen/close it)."""
    ctx = from_project_config(cfg)
    return lambda: require_cleared(ctx, what)

def mock_cleared_for_tests():
    """TEST/SYNTHETIC FIXTURE ONLY: a cleared context so positive paths can be exercised without real authorisation. Never used by notebooks."""
    return RightsContext("LICENSE_RESOLVED_INTERNAL_DATASET", True, PINNED_REVISION, None)
