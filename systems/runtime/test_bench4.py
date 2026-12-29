"""Transport-only unit tests. No model, key or network access."""
import json,io,time,threading,unittest,contextlib
from unittest.mock import patch
import bench4 as b

class Fake:
    def __init__(self,broken=False,slots=4):
        self.http=self
        self.broken=broken
        self.slots=slots
        self.bodies=[]
    def get(self,*_):
        return [{'is_processing':bool(self.bodies)} for i in range(self.slots)]
    def open(self,request,timeout):
        self.bodies.append(json.loads(request.data))
        class Stream:
            def __enter__(self):return self
            def __exit__(self,*_):pass
            def __iter__(self_inner):
                for j in [1,2,4,7]:
                    time.sleep(.009)
                    d={'choices':[{'delta':{'content':'placeholder'},'finish_reason':'length' if j==7 else None}],
                      'timings':{'predicted_n':j,'predicted_per_second':90,'prompt_ms':42,'prompt_n':2}}
                    if j==7:d['usage']={'completion_tokens':8 if self.broken else 7,'prompt_tokens':2}
                    yield b'data: '+json.dumps(d).encode()+b'\n'
                yield b'data: [DONE]\n'
        return Stream()

class StreamingTests(unittest.TestCase):
    def test_counts(self):
        row={'events':[[1.,1],[1.3,4],[1.5,7],[2.5,11]]}
        self.assertEqual([b.count_at(row,t) for t in (.9,1.,1.2,1.3,2.5,4)],[0,1,1,4,11,11])
    def test_stream(self):
        f=Fake()
        with patch.object(b,'b',f),patch.object(b,'alias','dummy',create=True),contextlib.redirect_stdout(io.StringIO()):
            r,answers=b.trial(1,'coldcontext',7)
        self.assertEqual(4,len(r['rows']))
        self.assertEqual(4,len(set(d['messages'][0]['content'] for d in f.bodies)))
        self.assertTrue(all(d['cache_prompt']==False for d in f.bodies))
        self.assertNotIn('placeholder',json.dumps(r))
        self.assertTrue(all('placeholder' in a for a in answers))
        for row in r['rows']:
            self.assertEqual(7,row['n'])
            self.assertEqual(4,len(row['events']))
            self.assertAlmostEqual(row['tps'],6/(row['last']-row['events'][0][0]),places=4)
    def test_slot_control_and_review(self):
        import graph_workload as gw
        prompts=gw.review_requests()
        self.assertEqual(len(set(prompts)),4)
        self.assertTrue(all("class Worker" in p for p in prompts))
        self.assertEqual(len(list(gw.cases(0,3))),7)
        f=Fake()
        with patch.object(b,'b',f),patch.object(b,'alias','dummy',create=True),contextlib.redirect_stdout(io.StringIO()):
            r,_=b.trial(1,'chat',7,fixed_work=True,pin_slots=True)
            with self.assertRaisesRegex(RuntimeError,'shared endpoint'):
                b.trial([1,1,2,2],'chat',7,pin_slots=True)
        self.assertTrue(r['pin_slots'])
        self.assertEqual(sorted(d['id_slot'] for d in f.bodies),[0,1,2,3])

    def test_incomplete_stream(self):
        with patch.object(b,'b',Fake(True)),patch.object(b,'alias','dummy',create=True):
            with self.assertRaisesRegex(RuntimeError,'missing timings'):
                b.trial(1,'chat',7,width=1)
    def test_wide(self):
        f=Fake(slots=8)
        with patch.object(b,'b',f),patch.object(b,'alias','dummy',create=True),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'exceeds available'):
                b.trial(1,'chat',7,width=9)
            g,_=b.trial(1,'chat',7,width=8,fixed_work=True)
        self.assertEqual(len(g['rows']),8)
        self.assertEqual(len({r['messages'][0]['content'] for r in f.bodies}),8)
        self.assertTrue(all(x['ignore_eos'] and not x['cache_prompt'] for x in f.bodies))
if __name__=='__main__':unittest.main()
