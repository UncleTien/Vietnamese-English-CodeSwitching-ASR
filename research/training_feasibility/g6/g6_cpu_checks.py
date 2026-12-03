"""No audio/model training. Reproducibility and accounting assertions for the G6 plan."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
plan = json.loads((HERE / 'cpu_dry_run.json').read_text())
assert plan['seed_index'] == 1 and plan['seed'] == 20262128
assert plan['target_steps'] == 1134
assert plan['exposure_tolerance']['passes_metadata']
assert plan['arms']['E6-Control']['steps'] == plan['arms']['E6-Diverse']['steps'] == 1134
assert plan['arms']['E6-Control']['unique_samples_exposed'] == 12597
assert plan['arms']['E6-Diverse']['unique_samples_exposed'] == 36583
assert sum(int(n)*c for n,c in plan['arms']['E6-Control']['sample_repeat_histogram'].items()) == 12597*3-37
assert sum(int(n)*c for n,c in plan['arms']['E6-Diverse']['sample_repeat_histogram'].items()) >= 36583
assert plan['exposure_difference_hours'] == round(plan['arms']['E6-Diverse']['audio_exposure_hours_metadata']-plan['arms']['E6-Control']['audio_exposure_hours_metadata'],4)
provenance = json.loads((HERE / 'confirmation_candidate_provenance.json').read_text())
assert provenance['selected'] == 1260
assert all(v == 0 for d in provenance['overlap_checks'].values() for v in d.values())
assert hashlib.sha256((HERE/'confirmation_candidate_ids.csv').read_bytes()).hexdigest() == provenance['manifest_sha256']
qa=json.loads((HERE/'reference_audit_sampling.json').read_text())
assert qa['unique_selected'] == 110 == sum(qa['counts'].values())
print(json.dumps({'status':'PASS','scope':'metadata-only plan/accounting/provenance; no model forward or audio','checks':11}))
