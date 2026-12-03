"""Real PyArrow Parquet mechanics on synthetic mixed-group data, no network/audio source."""
import hashlib,json,tempfile,unittest
from pathlib import Path
import pyarrow as pa,pyarrow.parquet as pq
from train_only import Policy,Extractor,IsolationError
from parquet_adapter import ParquetMixedAdapter
from exact_range import MeteredExactRangeSource,RangeBudgetStop
from test_train_only import policy_dir,REV
from prep_v2 import hf_meta as H
class Tracking(H.BytesRangeSource):
 def __init__(self,data):super().__init__(data);self.ranges=[]
 def read_range(self,a,b):self.ranges.append((a,b));return super().read_range(a,b)
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.policy=Policy(policy_dir(self.root/'pins'),REV)
  self.rows=[{'id':'tr-1','audio':{'bytes':b'TRAIN_A','path':'a.wav'},'text':'TRAIN_REF'},
             {'id':'va-1','audio':{'bytes':b'SECRET_VAL_AUDIO','path':'v.wav'},'text':'SECRET_VAL_REF'},
             {'id':'te-1','audio':{'bytes':b'SECRET_TEST_AUDIO','path':'t.wav'},'text':'SECRET_TEST_REF'},
             {'id':'tr-2','audio':{'bytes':b'TRAIN_B','path':'b.wav'},'text':'TRAIN_REF2'}]
  self.write()
 def write(self):
  self.parquet=self.root/'fixture.parquet';pq.write_table(pa.Table.from_pylist(self.rows),self.parquet,row_group_size=4,compression='zstd')
  md=pq.read_metadata(self.parquet);aw=H.column_windows_by_rg(md,'audio')[0];ids=[r['id'] for r in self.rows]
  self.group={'group_id':'synthetic-rg0','unit':'fixture.parquet','row_group':0,'rows':4,'audio_chunk_bytes':sum(b-a for a,b in aw),'split_counts':{'train':2,'validation':1,'internal_test':1},'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest()}
  self.idx=self.root/'group_index.json';self.idx.write_text(json.dumps({'source_revision':REV,'source_master_sha256':'synthetic','groups':[self.group]}))
  (self.root/'group_index.sha256').write_text(hashlib.sha256(self.idx.read_bytes()).hexdigest()+'  group_index.json\n')
  self.md=md
 def source(self,rev=None,idx=None):
  raw=self.parquet.read_bytes();self.tr=Tracking(raw)
  a=ParquetMixedAdapter(self.policy,idx or self.idx,lambda unit:self.tr,expected_schema=[self.md.schema.column(i).path for i in range(self.md.num_columns)])
  if rev:a.revision=rev
  return a
 def test_exact_http_range_fixture(self):
  opener=H.LocalFileRangeOpener(self.root)
  src=MeteredExactRangeSource(H.hf_url('nhatminh/code_switch_OM',REV,'fixture.parquet'),opener=opener,max_bytes=1_000_000)
  a=ParquetMixedAdapter(self.policy,self.idx,lambda unit:src,expected_schema=[self.md.schema.column(i).path for i in range(self.md.num_columns)])
  m=Extractor(self.policy,self.root/'out').extract_group(a,'synthetic-rg0')
  self.assertEqual(m['counts']['train_exported'],2)
  self.assertTrue(a.accounting('synthetic-rg0')['network_bytes_total']>0)
  self.assertTrue(all(x[1]-x[0]>0 for x in src.ranges))
 def test_wrong_content_range_and_cap(self):
  inner=H.LocalFileRangeOpener(self.root)
  def wrong(url,headers):
   r=inner(url,headers);r.headers['Content-Range']='bytes 1-1/999';return r
  src=MeteredExactRangeSource(H.hf_url('nhatminh/code_switch_OM',REV,'fixture.parquet'),opener=wrong,max_bytes=1000000)
  self.assertRaises(H.RangeNotHonored,src.size)
  src2=MeteredExactRangeSource(H.hf_url('nhatminh/code_switch_OM',REV,'fixture.parquet'),opener=inner,max_bytes=0)
  self.assertRaises(RangeBudgetStop,src2.size)
 def test_mixed_group_ranges_and_export(self):
  a=self.source();m=Extractor(self.policy,self.root/'out').extract_group(a,'synthetic-rg0')
  self.assertEqual(m['counts']['train_exported'],2);self.assertEqual(a.accounting('synthetic-rg0')['parsed_rows'],4)
  self.assertEqual(a.accounting('synthetic-rg0')['decoded_waveforms'],0)
  self.assertEqual(a.accounting('synthetic-rg0')['reference_columns_requested'],0)
  refs=H.column_windows_by_rg(self.md,'text')[0]
  self.assertFalse(any(x<d and c<y for x,y in self.tr.ranges for c,d in refs))
  out=b''.join(p.read_bytes() for p in (self.root/'out/groups/synthetic-rg0').iterdir())
  self.assertNotIn(b'SECRET_VAL',out);self.assertNotIn(b'SECRET_TEST',out)
  self.assertEqual(m['resource']['audio_chunk_bytes_transferred'],a.accounting('synthetic-rg0')['audio_column_range_bytes'])
 def test_corrupt_footer(self):
  self.parquet.write_bytes(self.parquet.read_bytes()[:-4]+b'FAIL');a=self.source();self.assertRaises(Exception,a.read_group_ids,'synthetic-rg0')
 def test_duplicate_ids(self):
  self.rows[1]['id']='tr-1';self.write();a=self.source();self.assertRaises(IsolationError,a.read_group_ids,'synthetic-rg0')
 def test_unexpected_id(self):
  self.rows[0]['id']='unexpected';self.write();a=self.source();self.assertRaises(IsolationError,a.read_group_ids,'synthetic-rg0')
 def test_wrong_revision_and_index_checksum(self):
  a=self.source(rev='bad');self.assertRaises(IsolationError,Extractor(self.policy,self.root/'out').extract_group,a,'synthetic-rg0')
  self.idx.write_text(self.idx.read_text()+' ');self.assertRaises(IsolationError,self.source)
 def test_changed_allowlist(self):
  (self.root/'pins/train_ids.txt').write_text('tr-1\n');self.assertRaises(IsolationError,Policy,self.root/'pins',REV)
 def test_schema_drift(self):
  a=self.source();a.expected_schema=['id'];self.assertRaises(IsolationError,a.read_group_ids,'synthetic-rg0')
 def test_resume(self):
  a=self.source();e=Extractor(self.policy,self.root/'out');m=e.extract_group(a,'synthetic-rg0');before=len(self.tr.ranges);e.extract_group(a,'synthetic-rg0');self.assertEqual(len(self.tr.ranges),before);self.assertEqual(m['counts']['train_exported'],2)
if __name__=='__main__':unittest.main()
