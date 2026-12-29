#!/usr/bin/env python3
"""Local llama-server load test. Saves timing only. Requires SSE timings_per_token and /slots."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, os, sys, time, math, threading, bisect
import urllib.request as u
import statistics as stats
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent

class LocalServer:
    class RejectRedirect(u.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise RuntimeError('Redirects are disabled')
    def __init__(self, key=None):
        self.http=u.build_opener(u.ProxyHandler({}),self.RejectRedirect())
        if key is None:key=os.environ.get('LLAMA_API_KEY')
        if key:self.http.addheaders=[('Authorization','Bearer '+key)]
    def get(self,port,endpoint):
        with self.http.open(f'http://127.0.0.1:{port}/{endpoint}',timeout=5) as f:
            return json.load(f)
b=LocalServer()
Q=json.loads((HERE/'questions.json').read_text(encoding='utf8'))
Q['coldcontext']=Q['chat']
Q['varied']=[Q['coldcontext'][0],Q['chat'][1],Q['fresh'][2],Q['coldcontext'][3]]
Q['arrive']=[Q['chat'][0],Q['chat'][1],Q['coldcontext'][2],Q['coldcontext'][3]]

def require(ok,why):
    if not ok:raise RuntimeError(why)
def tstamp():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def percentile(vals,p):
    arr=sorted(vals)
    return arr[max(0,math.ceil(len(vals)*p)-1)] if arr else None
def compact(x):return round(x,5)
def send(port,uid,messages,limit,seed,delay,group,barrier,clock,fixed_work=False,pin_slots=False):
    body=dict(model=alias,stream=True,stream_options=dict(include_usage=True),max_tokens=limit,temperature=0.45,top_p=.95,
              seed=seed,reasoning_effort='low',messages=messages,timings_per_token=True)
    if group in ('coldcontext','arrive','varied','review'):body['cache_prompt']=False
    if pin_slots:body['id_slot']=uid
    if fixed_work:
        body.pop('reasoning_effort')
        body.update(cache_prompt=False, ignore_eos=True, temperature=0)
    req=u.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    answer=[];events=[];usage={};tim={};finish=None;first=None;prev=0;missing=0
    barrier.wait(timeout=10)
    epoch=clock[0]
    if delay:time.sleep(delay)
    begin=time.monotonic()-epoch
    with b.http.open(req,timeout=650) as f:
        replica=getattr(f,'headers',{}).get('X-Inference-Replica')
        replica=int(replica) if replica and replica.isdecimal() else None
        for line in f:
            if not line.startswith(b'data:'): continue
            raw=line[5:].strip()
            if raw==b'[DONE]':break
            tick=time.monotonic()-epoch
            d=json.loads(raw)
            if d.get('error'): raise RuntimeError('server error')
            if d.get('usage'): usage=d['usage']
            if d.get('timings'): tim=d['timings']
            num=int(tim.get('predicted_n') or 0)
            if num>prev:
                events.append([compact(tick),num])
                prev=num
            for c in d.get('choices',[]):
                part=(c.get('delta') or {}).get('content') or ''
                if part:
                    if first is None:first=tick
                    answer.append(part)
                if c.get('finish_reason'):finish=c['finish_reason']
    end=time.monotonic()-epoch
    n=usage.get('completion_tokens',0)
    require(n and n==prev and len(events)>=2 and first is not None and finish in ['stop','length'],'empty stream or missing timings')
    start,n0=events[0]
    last=events[-1][0]
    text=''.join(answer)
    dt=[(c[0]-a[0])*1000/(c[1]-a[1]) for a,c in zip(events,events[1:])]
    result=dict(client=uid,replica=replica,delay=delay,beg=compact(begin),end=compact(end),first=compact(first),last=last,
          ttft=compact(first-begin),elapsed=compact(end-begin),n=n,prompt=usage['prompt_tokens'],
          processed=tim.get('prompt_n'),cache=tim.get('cache_n',usage.get('prompt_tokens_details',{}).get('cached_tokens')),
          prompt_s=compact(tim['prompt_ms']/1000),pp_tps=compact(tim.get('prompt_per_second',0)),
          tps=compact((n-n0)/(last-start)),engine_tps=compact(tim['predicted_per_second']),e2e_tps=compact(n/(end-begin)),
          finish=finish,p95_gap_ms=compact(percentile(dt,.95)),max_gap_ms=compact(max(dt)),events=events)
    return result,text
def count_at(row,t):
    data=row['events'];i=bisect.bisect_right(data,[t,10**9]);return data[i-1][1] if i else 0
def trial(port,kind,limit,width=4,prior=None,seed=746,offset=0,tag='',fixed_work=False,pin_slots=False):
    # An explicit port per client gives an independent direct-replica control.
    single = isinstance(port, int)
    require(single or not pin_slots,'slot IDs require a shared endpoint')
    ports = [port] if single else list(port)
    require(width > 0 and (single or len(ports) == width), 'one endpoint per client required')
    def read_slots():
        return [slot for p in dict.fromkeys(ports) for slot in b.get(p,'slots')]
    slots=read_slots()
    require(1<=width<=len(slots),'width exceeds available slots')
    if single:ports *= width
    require(not any(x['is_processing'] for x in slots),'other traffic, stop trial')
    clock=[]; barrier=threading.Barrier(width+1,action=lambda:clock.append(time.monotonic()))
    start=tstamp()
    delays=[0,1.5,3.5,6.] if kind=='stagger' else ([0,0,1,1.5] if kind=='arrive' else [0])
    def chat(i):
        n=(i+offset)%4
        if kind=='follow':return [dict(role='user',content=Q['chat'][n]),dict(role='assistant',content=prior[i]),dict(role='user',content=Q[kind][n])]
        content=Q[kind][n]
        if width>4:content=f"Request {i+1}.\n"+content
        return [dict(role='user',content=content)]
    with ThreadPoolExecutor(max_workers=width) as pool:
        fs=[pool.submit(send,ports[i],i,chat(i),limit,seed+(i+offset)%width,delays[i%len(delays)],
                        kind,barrier,clock,fixed_work,pin_slots) for i in range(width)]
        barrier.wait(timeout=15)
        active=[];t0=time.monotonic()
        while not all(f.done() for f in fs):
            if time.monotonic()-t0>720:raise TimeoutError('group timeout')
            try:
                s=read_slots()
                active.append((compact(time.monotonic()-clock[0]),sum(v.get('is_processing',0) for v in s)))
            except OSError: pass
            time.sleep(.05 if fixed_work else .45)
        rs=[f.result() for f in fs]
    rows=[r[0] for r in rs]
    t1=max(x['first'] for x in rows);t2=min(x['last'] for x in rows)
    elapsed=max(x['end'] for x in rows)-min(x['beg'] for x in rows)
    for x in rows:
        x['overlap_n']=count_at(x,t2)-count_at(x,t1) if t2>t1 else 0
        x['overlap_tps']=compact(x['overlap_n']/(t2-t1)) if t2>t1 else None
    res=dict(utc=start,tag=tag,kind=kind,limit=limit,seed=seed,offset=offset,slots=len(slots),width=width,
        fixed_work=fixed_work,
        peak_active=max([0]+[x[1] for x in active]),overlap=compact(max(0,t2-t1)),window=[t1,t2],
        elapsed=compact(elapsed),aggregate_e2e=compact(sum(x['n'] for x in rows)/elapsed),
        aggregate_overlap=compact(sum(x['overlap_tps'] or 0 for x in rows)),active=active,rows=rows)
    print(tstamp(),tag,kind,'width',width,'active',res['peak_active'],'n',[x['n'] for x in rows],
           'dec',[round(x['tps'],2) for x in rows],'overlap s',round(res['overlap'],2),'simultaneous',[round(x['overlap_tps'] or 0,2) for x in rows],
           'ttft',[round(x['ttft'],2) for x in rows],'total',round(res['aggregate_e2e'],2),flush=True)
    if pin_slots:res["pin_slots"]=True
    return res,[r[1] for r in rs]

def main():
    global alias
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=18767)
    parser.add_argument('--model',default='ds41')
    parser.add_argument('--limit',type=int,default=192)
    parser.add_argument('--seed',type=int,default=746)
    parser.add_argument('--kinds',nargs='+',choices=list(Q),default=['chat'])
    parser.add_argument('--output',type=Path,default=Path('clients.ndjson'))
    parser.add_argument('--width',type=int,default=4,help='concurrent requests, up to the number of slots')
    parser.add_argument('--fixed-work',action='store_true',help='no prompt cache, greedy, ignore EOS for timing')
    parser.add_argument('--pin-slots',action='store_true',help='use client IDs as fixed global slot IDs')
    parser.add_argument('--matched',action='store_true',help='replay the original baseline sequence and seeds')
    args=parser.parse_args()
    alias=args.model
    if not (1<=args.port<=65535 and 2<=args.limit<=8192 and args.width>=1):
        parser.error('invalid port or token limit')
    if 'follow' in args.kinds and 'chat' not in args.kinds[:args.kinds.index('follow')]:
        parser.error('run chat before follow for an actual continuing dialogue')
    tasks=[(kind,args.limit,args.seed+53*i,args.width) for i,kind in enumerate(args.kinds)]
    if args.matched:
        tasks=[('chat',192,746,4),('follow',192,746,4),('fresh',256,746,4),('stagger',192,746,4),('chat',96,147,1)]
    prior=None
    with args.output.open('x',encoding='utf8') as f:
        for kind,limit,seed,width in tasks:
            group,reply=trial(args.port,kind,limit,width,prior,seed,tag='local',fixed_work=args.fixed_work,pin_slots=args.pin_slots)
            if kind=='chat':prior=reply
            print(json.dumps(group,separators=(',',':')),file=f,flush=True)
            rates=[row['overlap_tps'] for row in group['rows']]
            sufficient=(group['peak_active']==width and all(row['overlap_n']>=64 for row in group['rows']))
            if sufficient:
                print("slowest concurrent stream",min(rates),"token/s")
            else:
                print("insufficient concurrent decode")
if __name__=='__main__':
    main()
