"""End-to-end test: each controller chooses and carries out withdrawals on configurations that were
not used for calibration.

    python end_to_end.py 1 | 2 [smoke]

Test 1 left the final withdrawal in place until second 68, up to 52 seconds, although calibration had
watched each set for 20 seconds only. Test 2 ends 20 seconds after the final withdrawal, as in
calibration, and uses other configurations. `smoke` runs ten episodes."""
import copy, queue, threading
from testbed import *
from plan import *
TEST = int(sys.argv[1]) if len(sys.argv) > 1 else 2
C = configs(f'end_to_end_{TEST}'); rng = random.Random((777001, 888002)[TEST - 1])


def cfgs(key):       # driver settings for every withdrawal set
    app=key[0]; c=C[key]; o={}
    for W in range(8):
        j=job(0,app,0,W,0,c,0)
        o[W]=(j['On'],j['Retries'])
    return o
def episode_run(send,key,ctrl,tel,kind,rep,seed):
    c=C[key]; S=cfgs(key); ret=retention(COST[key[0]]); g=np.random.default_rng(seed*31+7); off,ro=S[0]
    ask=lambda **m: send(m)
    ask(Cmd='begin',Rate=c['demand'],Spike=c['spike'],SpikeAt=58,Total=68,Warm=3,Seed=seed,Off=off,OffRetries=ro)
    ph=lambda W,dur,guard: ask(Cmd='phase',Cfg=S[W][0],Retries=S[W][1],Dur=dur,Guard=guard)
    kept=[]; pfee=0.; alarms=0; log=[]; W=0
    if isinstance(ctrl,tuple):
        order=np.argsort(-np.array(COST[key[0]]),kind='stable'); lad=np.cumsum([0]+[1<<int(k) for k in order]); k=0
        for t in range(9):
            W=int(lad[k]); r=ph(W,8 if t<8 else -1,True); d=8. if t<8 else 4.; kept.append((ret[W]*min(r['on'],d)+ret[0]*max(d-r['on'],0),d)); alarms+=r['alarm']; v=r[kind]/(CPU_LIMIT if kind=='cpu' else 1); log.append((W,r['alarm'],round(v,4)))
            if t<8: k=max(k-1,0) if r['alarm'] else min(k+1,3) if v<ctrl[1] else k
        probes=0; keep=sum(x for x,_ in kept[-3:])/sum(d for _,d in kept[-3:])      # last 20 s
    else:
        pol=copy.deepcopy(ctrl); H=dict(n=1,hist=[]); used=0; probes=0
        for step in range(4):
            a=int(pol(step,H,g)[0])
            if a<8: W=a; break
            Q=int(PROBES[a-8]); r=ph(Q,8,True); probes+=1; ph(0,8,False); used+=16; pfee+=KAP*PC[Q]; alarms+=r['alarm']
            v=r['cpu']/CPU_LIMIT,r['pool']; H['last']=(np.array([Q]),np.array([bool(r['alarm'])]),np.array([False]),np.array([v[0]]),np.array([v[1]])); H['hist'].append(H['last']); log.append((Q,r['alarm'],round(v[0],4),round(v[1],4)))
        ph(W,-1,False) if TEST==1 else ask(Cmd='phase',Cfg=S[W][0],Retries=S[W][1],Dur=20,Guard=False,Last=True); keep=ret[W]
    med=ask(Cmd='end')['med']; run=best=0; fs=None
    for i,m in enumerate(med[3:]): 
        run=run+1 if m>1 else 0
        if run==5 and fs is None: fs=i
        best=max(best,run)
    return dict(config=key,app=key[0],rep=rep,telemetry=kind,seed=seed,ratio=c['ratio'],final=W,retention=float(keep),probe_fee=pfee,alarms=alarms,probes=probes,longest_slow_s=best,failed=int(best>=5),failed_in='' if fs is None else ('probing' if not isinstance(ctrl,tuple) and fs<used else 'final'),warm_ok=int(max(med[:3])<=1),log=log,med=med)
def main(smoke=False):
    os.makedirs(OUT,exist_ok=True); SU=setups(); B={}
    for (a,k),s in SU.items():
        c,i=s.controllers(full=(a,k)!=('B','cpu')); json.dump({x:{y:float(z) for y,z in v.items()} for x,v in i.items()},open(f'{OUT}/plan_{a}_{k}.json','w'))
        for nm,p in c.items():
            if (a,k)==('B','pool') and nm=='REMIT, individual probes' and abs(i[nm]['loss']-i['REMIT']['loss'])<1e-6: print('B, pool: joint probes gain nothing in planning, one policy run'); continue
            B[a,nm+(', processor load' if (a,k)==('B','cpu') else '')]=(p,s.tel,k)
    print({k:0 for k in B}.keys(),flush=True)
    L=[(key,nm,r) for key in C for (a,nm) in B if a==key[0] for r in range(2)]; rng.shuffle(L); L=L[:10] if smoke else L; q=queue.Queue(); [q.put(x) for x in L]; print(len(L),'episodes',flush=True); cg=cgroups(); out=open(f"{OUT}/{'smoke' if smoke else f'test_episodes_{TEST}'}.jsonl",'w'); lk=threading.Lock()
    def worker(i):
        p=start('episode',i,cg,stdout=subprocess.PIPE,text=True)
        def send(m): p.stdin.write(json.dumps(m)+'\n'); p.stdin.flush(); return json.loads(p.stdout.readline())
        while True:
            try: key,nm,r=q.get_nowait()
            except queue.Empty: break
            for attempt in range(3):
                pol,tel,kind=B[key[0],nm]; e=episode_run(send,key,pol,tel,kind,r,100000*(TEST-1)+60000+100*(ord(key[0])*50+int(key[1:]))+r); e.update(controller=nm,stack=i,attempt=attempt)
                with lk: out.write(json.dumps(e)+'\n'); out.flush()
                if e['warm_ok']: break
        p.stdin.close(); p.wait()
    T=[threading.Thread(target=worker,args=(i,)) for i in range(5)]; [t.start() for t in T]; [t.join() for t in T]; print('done',flush=True)

if __name__=='__main__': main('smoke' in sys.argv)
