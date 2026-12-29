"""Reproduce the two-worker experiment in one local, authenticated Docker service.
Dry-run by default. Only the 2 x EPYC 9654 / 2 x L40 topology is supported.
Run from the repository's runtime directory after checking the README.
"""
import argparse, json, os, re, shlex, subprocess, sys
from pathlib import Path
from cores import choose

ROOT=Path(__file__).resolve().parent
M="DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"
PLE="DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
def demand(b,s):
    if not b: raise ValueError(s)
def check_topology():
    p=Path('/sys/devices/system/cpu')
    for i in range(192):
        demand(int((p/f'cpu{i}/topology/physical_package_id').read_text())==i//96,'CPU mapping')
    demand(os.cpu_count()==192 and 'AMD EPYC 9654' in Path('/proc/cpuinfo').read_text(),'CPU model or SMT mode')
    def query(*args):
        return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True,timeout=12).strip()
    g=query('--query-gpu=name,memory.free,uuid').splitlines()
    demand(len(g)==2 and not query('--query-compute-apps=pid'),'expected two unoccupied L40 cards')
    uuids=[]
    for line in g:
        model,free,uuid=map(str.strip,line.split(','))
        demand(model in ('NVIDIA L40','L40') and int(free)>=44900,'GPU model or free VRAM')
        uuids.append(uuid)
    demand(int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])>440*2**20,'low memory')
    return uuids
def select_options(o):
    profiles=json.loads((ROOT/'profiles.json').read_text(encoding='utf-8'))
    if o.profile not in profiles:raise ValueError('unknown profile, choose '+', '.join(profiles))
    p=profiles[o.profile]
    for key in ('threads','cap','plan','wait_ms'):
        if getattr(o,key) is None:setattr(o,key,p[key])
    o.ub=p['ub']
    o.mib=p['mib']
    o.extra=p['extra']
    demand(o.ub in (64,128) and 32500<=o.mib<=34700,'cache and batch bounds')
    demand(o.extra.keys()<= {'DS4_FIXED','DS4_ACT','DS4_HOST_MAX','PR_HOST_FLOW','PR_GRAPH_LANES'},'unrecognised environment entry')
    demand(o.extra.get('DS4_ACT','0') in ('0','1') and o.extra.get('DS4_FIXED','map') in ('map','ticket','bulk')
           and o.extra.get('DS4_HOST_MAX','8') in ('8','64','128'),'bad kernel options')
    demand(o.extra.get("PR_HOST_FLOW","0") in ("0","1"),"invalid CPU schedule")
    if getattr(o,"graph_lanes",None) is not None:
        demand(o.profile=="graph" and 1<=o.graph_lanes<=8,"choose 1 to 8 lanes with --profile graph")
        o.extra['PR_GRAPH_LANES']=str(o.graph_lanes)
    if 'PR_GRAPH_LANES' in o.extra:
        demand(o.extra.get("DS4_FIXED")=="ticket" and o.extra["PR_GRAPH_LANES"] in list("012345678"),
               "live decode needs a valid ticket profile")
    if getattr(o,"graph_check",False):
        demand(o.profile=="graph","use --graph-check with --profile graph")
        o.extra['PR_GRAPH_CHECK']='1'
    if getattr(o,"graph_join",False):
        demand(o.profile in ("graph","graph-off"),"use --graph-join with a ticket profile")
        o.extra['PR_GRAPH_JOIN']='1'
    demand(48<=o.threads<=128 and o.threads%4==0,'thread count')
    return o
def check_cores(cpu,n):
    demand(len(cpu)==n+16 and len(set(cpu))==n+16,'thread allocation')
    demand(all(0<=i<192 and i//96==1-k%2 for k,i in enumerate(cpu)),
           'ordered CPU IDs must alternate socket 1 and socket 0')
def compose(o,cpu,uuids):
    n=o.threads
    check_cores(cpu,n)
    demand(len(uuids)==2,'GPU allocation')
    demand(1<=o.port<=65535 and 48<=n<=128 and n%4==0,'workload')
    demand(0<=o.wait_ms<=20 and 0<=o.plan<=2 and 8<=o.cap<=128,'batch policy')
    demand(o.image and not o.image.startswith('-'),'expected a local Docker image')
    env={'NVIDIA_VISIBLE_DEVICES':','.join(uuids),'NVIDIA_DRIVER_CAPABILITIES':'compute,utility',
         'LD_LIBRARY_PATH':'/opt/engine:/usr/local/cuda/lib64:/usr/local/nvidia/lib64',
         'DS4_PAIR_CPUS':','.join(map(str,cpu)),'GOMP_SPINCOUNT':'300000','DS4_RESIDENT':'1',
         'DS4_PLACEMENT':'rank','GGML_OP_OFFLOAD_MIN_BATCH':'65535','DS4_MIX_CAP':str(o.cap),
         'DS4_PROMPT_PLAN':str(o.plan),'DS4_QUEUE_MS':str(o.wait_ms),'DS4_OVERLAP':'1',**o.extra}
    if o.profile in ("upstream","native"):
        env={k:v for k,v in env.items() if not k.startswith('DS4_') or k in ('DS4_PAIR_CPUS','DS4_QUEUE_MS')}
    native=o.profile=="native"
    if native:
        env={k:v for k,v in env.items() if not k.startswith('DS4_')}
        places=[cpu[:1]+cpu[-8:]]+[[c] for c in cpu[1:n]]
        env.update(OMP_DYNAMIC='FALSE',OMP_PROC_BIND='close',
                   OMP_PLACES=','.join('{'+','.join(map(str,p))+'}' for p in places))
    env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    uid=getattr(os,'getuid',lambda:1000)()
    gid=getattr(os,'getgid',lambda:1000)()
    cmd=['docker','run','--rm','--init','--pull=never','--read-only','--runtime=nvidia','--user',f'{uid}:{gid}',
         '--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=1024','--shm-size=1g',
         '--memory=360g','--memory-swap=360g','--cpus='+str(n+16),'--ulimit','memlock=115964116992:115964116992',
         '--tmpfs','/tmp:rw,nosuid,nodev,size=1g','--tmpfs','/app:rw,nosuid,nodev,noexec,size=1m',
         '-p',f'127.0.0.1:{o.port}:8080']
    for k,v in env.items():cmd+=['-e',k+'='+v]
    files=[(o.bin,'/opt/engine'),(o.weights,'/weights'),
           (o.key_file,'/run/secret')]
    for path,where in files:
        if o.run:demand(path.exists(),'missing '+str(path))
        path=path.resolve()
        demand(',' not in str(path),'bind mount paths cannot contain commas')
        cmd+=['--mount',f'type=bind,src={path},dst={where},readonly']
    entry=['--entrypoint','/usr/bin/python3',o.image,'-I','-B','-u','/opt/engine/pair_server.py']
    if native:
        entry=['--entrypoint','/opt/engine/llama-server',o.image]
        cmd[cmd.index('--pids-limit=1024')]='--pids-limit=512'
    return cmd+entry+[
        '--host','0.0.0.0','--port','8080','--offline','--no-ui','--no-agent','--no-mmproj',
        '--jinja','--reasoning','off','--reasoning-format','deepseek','--fit','off','--no-repack',
        '--lazy-mode','on','--cache-ram','0','-np','4','-t',str(n),'-tb',str(n),'-b','256','-ub',str(o.ub),
        '-c','1048576','-a','ds41','-m','/weights/'+M,'--ple','/weights/'+PLE,'-ngl','41','-ot',
        r'blk\.([0-9]+)\.ffn_(gate|up|down)_exps\.weight=CPU','--moe-cache-mib',str(o.mib*(2 if native else 1)),
        '--moe-cache-cpu-share','1','--no-op-offload','--no-kv-unified','--cont-batching',
        '--no-ui-mcp-proxy','--api-key-file','/run/secret','--cors-origins','localhost',
        '--no-context-shift','-lv','4','--split-mode','layer','-fa','on']
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',required=True)
    for k in ('bin','weights','key-file'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--port',type=int,default=18767)
    parser.add_argument('--profile',default='release',help='see runtime/profiles.json')
    parser.add_argument('--threads',type=int)
    parser.add_argument('--cpu-list',help='reuse an ordered, comma-separated CPU allocation for A/B runs')
    parser.add_argument('--plan',type=int)
    parser.add_argument('--wait-ms',type=int)
    parser.add_argument('--cap',type=int)
    parser.add_argument('--graph-lanes',type=int,help='override queue count for the graph profile')
    parser.add_argument('--graph-check',action='store_true',help='recompute first CPU outputs per layer')
    parser.add_argument('--graph-join',action='store_true',help='fuse the mapped reply and ordered top-6 on CUDA')
    parser.add_argument('--run',action='store_true',help='Start a foreground worker using the two available GPUs')
    o=select_options(parser.parse_args())
    fixed=None
    if o.cpu_list is not None:
        fixed=[int(c) for c in o.cpu_list.split(',')]
        check_cores(fixed,o.threads)
    if o.run:
        demand(sys.platform=='linux','Linux required')
        demand(o.key_file.is_file() and o.key_file.stat().st_size>1,'local, nonempty key file required')
        demand((o.bin/'llama-server').is_file(),'compiled server missing')
        if o.extra.get("PR_HOST_FLOW") == "1":
            library = o.bin/"libggml-cpu.so"
            demand(library.is_file(), "CPU backend missing")
            symbols = subprocess.check_output(["nm", "-D", str(library)], text=True, timeout=15)
            demand(" T pr_decode_begin\n" in symbols, "flow profile needs the PocketRoute decode operator")
        if 'PR_GRAPH_LANES' in o.extra:
            demand(b'PR_GRAPH_LANES' in (o.bin/'libllama.so').read_bytes(),"rebuild with PR_LIVE_BUILD=1")
        if o.profile in ("upstream","native"):
            demand(b'PR_GRAPH_LANES' not in (o.bin/'libllama.so').read_bytes() and
                   b'pr_decode_begin' not in (o.bin/'libggml-cpu.so').read_bytes(),"expected a clean upstream build")
        for src in (ROOT/'pair_server.py',ROOT.parent/'placement'/'pref.rank'):
            file=o.bin/src.name
            demand(file.is_file() and not file.is_symlink() and file.read_bytes()==src.read_bytes(),
                   'copy the matching '+src.name+' into the build bin directory')
        for f in [PLE]+[M.replace('00001-of-',f'{k:05d}-of-') for k in range(1,6)]:
            demand((o.weights/f).is_file(),'missing shard '+f)
        cards=check_topology()
        ids=choose(o.threads+16) if fixed is None else fixed
        demand(set(ids)<=os.sched_getaffinity(0),'outside assigned CPUs')
    else:
        cards=['GPU-preview0','GPU-preview1']
        ids=[v for k in range((o.threads+16)//2) for v in (96+k,k)] if fixed is None else fixed
    cmd=compose(o,ids,cards)
    if o.run:os.execvp(cmd[0],cmd)
    else:print('Preview only. The CPU and GPU IDs below are placeholders.\n'+shlex.join(cmd))
if __name__=='__main__':main()
