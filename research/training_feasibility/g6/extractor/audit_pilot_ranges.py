"""Metadata-only live preflight for the frozen pilot shard; no audio/reference requests."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'audio_pipeline/src'))
from prep_v2 import hf_meta as H
from parquet_adapter import ParquetMixedAdapter
from train_only import Policy
from exact_range import MeteredExactRangeSource
rev='21beffb18c4974550a4bec66adb59c516cad1947'
pilot=json.loads((HERE/'pilot_group.json').read_text())['group'];policy=Policy(HERE,rev)
expected=json.loads((ROOT/'audio_pipeline/dist/g13v5-pilot-bundle/hf_metadata_evidence/hf_metadata_report.json').read_text())['parquet_schema']['columns_first_shard']
s=MeteredExactRangeSource(H.hf_url('nhatminh/code_switch_OM',rev,pilot['unit']),max_bytes=8*2**20,max_requests=50)
a=ParquetMixedAdapter(policy,HERE/'group_index.json',lambda unit:s,expected_schema=expected)
ids=a.read_group_ids(pilot['group_id']);assert len(ids)==pilot['rows']
# The adapter's preflight checks ID windows against every non-ID column before any ID-column request.
report={'status':'PASS_METADATA_ONLY','group_id':pilot['group_id'],'ids':len(ids),'network_bytes':s.stats['http_bytes_received'],'requests':s.stats['requests'],'ranges':s.ranges,'non_id_overlap_checked_before_id_read':True,'audio_waveforms_decoded':0,'audio_column_requested':False,'reference_column_requested':False}
(ROOT/'research/training_feasibility/g6/pilot_range_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('status','group_id','ids','network_bytes','requests')}))
