"""Local deterministic worker doubles. No model, credentials or accelerators required."""
from pair_server import *
from concurrent.futures import ThreadPoolExecutor
import unittest

class Echo(hs.BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        idx = self.server.idx
        if self.path!="/health" and self.headers.get("Authorization")!="test-only":
            self.send_error(401)
            return
        if self.path=="/health":
            answer = {"status":self.server.status}
        elif self.path=="/slots":
            answer = [{"id":n,"is_processing":self.server.busy,"worker":idx}
                      for n in range(getattr(self.server,"capacity",2))]
        elif self.path=="/props":
            answer = {"total_slots":getattr(self.server,"capacity",2)}
        else:
            answer = {"path":self.path,"worker":idx}
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.end_headers()
        self.wfile.write(json.dumps(answer).encode())

    def do_POST(self):
        obj=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization")!="test-only":
            self.send_error(401)
            return
        if obj.get("block"):
            getattr(self.server,"barrier",rendezvous).wait(6)
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.end_headers()
        self.wfile.write(b"data: "+json.dumps((self.server.idx,obj.get("id_slot"),self.path)).encode()+b"\n\n")
        if obj.get("pause"):
            released.wait(4)
        self.wfile.write(b"data: [DONE]\n\n")

rendezvous = threading.Barrier(4)
released = threading.Event()
def chat(q,**kw):
    return {"messages":[{"role":"user","content":q}],**kw}

def arg(flags,name):
    return flags[flags.index(name)+1]

class Gateway(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workers=[hs.ThreadingHTTPServer((ROOT,0),Echo) for _ in range(2)]
        for i,s in enumerate(cls.workers):
            s.idx = i
            s.busy=False
            s.status="ok"
        cls.front=Front((ROOT,0),[s.server_port for s in cls.workers])
        for s in [*cls.workers,cls.front]:
            threading.Thread(target=s.serve_forever,daemon=True,args=(.02,)).start()
    @classmethod
    def tearDownClass(cls):
        for s in [*cls.workers,cls.front]:
            s.shutdown()
            s.server_close()

    def request(self,obj=None,path="/v1/chat/completions",auth=True):
        conn=hc.HTTPConnection(ROOT,self.front.server_port,timeout=10)
        body=json.dumps(obj).encode() if obj is not None else None
        headers={"Authorization":"test-only"} if auth else {}
        conn.request("POST" if body else "GET",path,body,headers)
        res=conn.getresponse()
        try:
            if res.status!=200:
                res.read()
                return res.status
            if obj is None:
                return json.loads(res.read())
            data=res.readline().strip()
            if obj.get("pause"):
                released.set()
            self.assertEqual(res.read().strip(),b"data: [DONE]")
            return json.loads(data[6:])
        finally:
            res.close()
            conn.close()

    def test_auth(self):
        self.assertEqual(self.request(None,"/slots",False),401)
        self.assertEqual(self.request(chat("x"),auth=False),401)
        self.assertEqual(self.request(None,"/health",False)["status"],"ok")
    def test_aggregation(self):
        self.assertEqual(self.request(None,"/props")["total_slots"],4)
        self.assertEqual([(x["id"],x["worker"])for x in self.request(None,"/slots")],[(0,0),(1,0),(2,1),(3,1)])
        self.workers[1].status="starting"
        try:self.assertEqual(self.request(None,"/health"),503)
        finally:self.workers[1].status="ok"
    def test_slot(self):
        for i in range(4):
            self.assertEqual(self.request(chat("s",id_slot=i))[:2],[i//2,i%2])
        self.assertEqual(self.request(chat("s",id_slot=4)),400)
        self.assertEqual(self.request(chat("s"),"/slots/3?action=erase"),[1,None,"/slots/1?action=erase"])
    def test_stream_not_buffered(self):
        t=time.monotonic()
        self.request(chat("utf8 中文",pause=True))
        self.assertLess(time.monotonic()-t,3)
    def test_four_active(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            a=list(pool.map(lambda i:self.request(chat(str(i),block=True))[0],range(4)))
            self.assertEqual(sorted(a),[0,0,1,1])
            time.sleep(.02)
            b=list(pool.map(lambda i:self.request(chat(str(i),block=True))[0],range(4)))
        self.assertEqual(a,b)
        time.sleep(.02)
        self.assertEqual(self.front.dispatch.busy,[0,0])
    def test_optimal(self):
        from itertools import permutations
        for sizes in permutations([4312,3818,2975,4111]):
            ids=assignment([0,0],[0,0],[(s,None) for s in sizes],0)
            self.assertEqual(sum(ids),2)
            self.assertEqual(sorted(sum(s for s,k in zip(sizes,ids) if k==i)for i in [0,1]),[7287,7929])
        self.assertEqual(assignment([1,1],[4,13000],[(42,1)],0),[1])
        self.assertEqual(assignment([2,1],[1,1],[(120,0)],0),[1])
    def test_delay(self):
        d=Dispatch(8)
        b=threading.Barrier(4)
        def issue(n):
            b.wait(4.)
            with d.acquire(size=n) as worker:
                b.wait(4.)
                return worker
        with ThreadPoolExecutor(4)as pool:
            self.assertEqual(sorted(pool.map(issue,[4101,3999,3711,2566])),[0,0,1,1])
        self.assertEqual(d.cost,[0,0])
        self.assertEqual(d.busy,[0,0])
        with d.acquire(size=9999) as k:
            self.assertIn(k,(0,1))
        self.assertFalse(d.batch)
    def test_partition(self):
        flags="--host 0.0.0.0 --port 8080 --offline -np 4 -t 120 -tb 120 -c 1048576 --api-key-file /run/secret".split()
        ids=",".join(str(i) for k in range(68) for i in (96+k,k))
        env={"DS4_PAIR_CPUS":ids,"DS4_LOCAL":"1"}
        for i in range(2):
            args,local=worker_options(flags,env,i)
            self.assertEqual([arg(args,f)for f in ("-c","-t","-tb","-np","--port","--host")],
                ["524288","60","60","2",str(8081+i),ROOT])
            self.assertEqual(local["CUDA_VISIBLE_DEVICES"],str(i))
            self.assertNotIn("PR_GRAPH_CPUS",local)
            _,with_graph=worker_options(flags,dict(env,PR_GRAPH_LANES="2"),i)
            self.assertEqual(with_graph["PR_GRAPH_CPUS"],",".join(str(96*(1-i)+x) for x in range(60)))
            self.assertEqual(set(map(int,local["DS4_LOCAL_CPUS"].split())),set(range(96*(1-i),96*(1-i)+60)))
        env["DS4_PAIR_CPUS"]=ids.replace("96,0,","96,96,")
        with self.assertRaises(ValueError):
            worker_options(flags,env,0)

if __name__=="__main__":
    unittest.main()
