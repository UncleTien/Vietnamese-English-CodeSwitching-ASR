import csv, hashlib, json, tempfile, unittest
from pathlib import Path
from train_only import Extractor, IsolationError, Policy
REV='21beffb18c4974550a4bec66adb59c516cad1947'
FIX=Path(__file__).with_name('synthetic_mixed_group.json')
class Source:
 def __init__(self, fixture=None, *, revision=REV, interrupt=False):
  self.f=fixture or json.loads(FIX.read_text());self.revision=revision;self.interrupt=interrupt;self.audio_calls=0
 def read_group_ids(self,group):return [r['id'] for r in self.f['rows']]
 def read_group_audio(self,group):
  self.audio_calls+=1
  if self.interrupt:raise KeyboardInterrupt('synthetic interruption')
  return {r['id']:r['audio'].encode() for r in self.f['rows']}
 def transferred_bytes(self,group):return sum(len(r['audio'].encode()) for r in self.f['rows'])
def policy_dir(base, train=('tr-1','tr-2'),val=('va-1',),test=('te-1',), rows=None):
 p=Path(base);p.mkdir(exist_ok=True);rows=rows or [('tr-1','train'),('tr-2','train'),('va-1','validation'),('te-1','internal_test')]
 for n,ids in [('train_ids.txt',train),('validation_ids.txt',val),('test_ids.txt',test)]: (p/n).write_text(''.join(x+'\n' for x in ids))
 with (p/'source_id_split.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['sample_id','split']);w.writerows(rows)
 names=['train_ids.txt','validation_ids.txt','test_ids.txt','source_id_split.csv'];(p/'pins.json').write_text(json.dumps({'dataset_revision':REV,'manifest_sha256':{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in names}}))
 return p
class Tests(unittest.TestCase):
 def setUp(self):self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.base=Path(self.t.name);self.p=policy_dir(self.base/'policy');self.out=self.base/'out'
 def runx(self,s=None):return Extractor(Policy(self.p,REV),self.out).extract_group(s or Source(),'synthetic-rg0')
 def test_mixed_export_and_resume(self):
  s=Source();m=self.runx(s);self.assertEqual(m['counts'],{'source_rows':4,'train_exported':2,'nontrain_not_exported':2});self.assertEqual(m['resource']['audio_chunk_bytes_transferred'],len(b'TRAIN_A')+len(b'TRAIN_B')+len(b'SECRET_VAL_AUDIO')+len(b'SECRET_TEST_AUDIO'))
  raw=b''.join(x.read_bytes() for x in (self.out/'groups'/'synthetic-rg0').iterdir());self.assertNotIn(b'SECRET_VAL',raw);self.assertNotIn(b'SECRET_TEST',raw);self.assertNotIn(b'REFERENCE',raw)
  self.runx(s);self.assertEqual(s.audio_calls,1)
 def test_unsafe_group_id(self):
  self.assertRaises(IsolationError,Extractor(Policy(self.p,REV),self.out).extract_group,Source(),'..')
 def test_wrong_revision(self):
  s=Source(revision='bad');self.assertRaises(IsolationError,self.runx,s);self.assertEqual(s.audio_calls,0)
 def test_manifest_changed(self):
  (self.p/'train_ids.txt').write_text('tr-1\n');self.assertRaises(IsolationError,self.runx)
 def test_duplicate_record(self):
  s=Source();s.f['rows'].append(dict(s.f['rows'][0]));self.assertRaises(IsolationError,self.runx,s);self.assertEqual(s.audio_calls,0)
 def test_unknown_record(self):
  s=Source();s.f['rows'][0]['id']='alien';self.assertRaises(IsolationError,self.runx,s);self.assertEqual(s.audio_calls,0)
 def test_unauthorized_split(self):
  policy_dir(self.p,train=('tr-1','te-1'),test=('tr-2',));self.assertRaises(IsolationError,self.runx)
 def test_interrupt_cleanup_resume(self):
  with self.assertRaises(KeyboardInterrupt):self.runx(Source(interrupt=True))
  self.assertEqual(list(self.out.glob('.g6-stage-*')),[]);self.assertFalse((self.out/'groups'/'synthetic-rg0').exists());self.runx()
 def test_corrupt_resume(self):
  m=self.runx();q=self.out/'groups'/'synthetic-rg0'/m['records'][0]['path'];q.write_bytes(b'bad');self.assertRaises(IsolationError,self.runx)
if __name__=='__main__':unittest.main()
