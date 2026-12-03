"""Stage `real_audio_pilot` (REAL_AUDIO_PILOT mode only). NEVER executed at this checkpoint; the whole path is exercised only with fixtures + mock authorisation (tests).
Refuses unless the rights gate is cleared (first statement). usage: g12_stage_pilot.py OUT.json EXEC_ID WORKDIR PREP_SRC BUNDLE_DIR RIGHTS_JSON PILOT_JSON"""
import json, os, sys
out, exec_id, work, prep_src, bundle, rights_json, pilot_json = sys.argv[1:8]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, prep_src)
from g12_common import Report
from prep_v2 import rights_gate as RG
R = Report("real_audio_pilot", exec_id, "REAL_AUDIO_PILOT", out)
def main():
    rights_cfg = json.loads(rights_json); RG.require_cleared(rights_cfg, "REAL_AUDIO_PILOT")
    from prep_v2 import pilot as PL, shards as SH
    audio_cfg = json.load(open(os.path.join(bundle, "prep_v2.json")))["audio"]
    factory = lambda rights: SH.HFParquetSource("nhatminh/code_switch_OM", RG.PINNED_REVISION, cache_dir=os.path.join(work, "_hf"), audio_permission=True, rights=rights)
    rep = PL.run_real_pilot(bundle, rights_cfg, json.loads(pilot_json), os.path.join(work, "pilot"), audio_cfg, factory)
    R.extra["pilot"] = rep
    for k, v in rep["hard_integrity"].items(): R.add("P." + k, v, "hard integrity gate", kind="REAL")
R.guard("P.main", main); R.finalize()
