"""Calibrates every controller for the end-to-end tests. Uses only the recorded calibration runs.

setups() gives the planner of tests 1 and 2, which had no failure outcome. setups(guarded=True) gives the
complete planner of test 3: the share of guarded probes that failed is the probability of that outcome,
and the guarded probes also add to the alarm and telemetry counts."""
import numpy as np, pandas as pd
import testbed
from remit.core import *
COST = {'A': (4, 5, 1), 'B': (4, 4, 2)}


class Setup:
    def __init__(s,D,app,kind,G=None):
        s.D=d=D[(D.app==app)&(D.W>0)]; s.app,s.kind,s.cost=app,kind,COST[app]; s.ret=retention(s.cost); s.conf=sorted(d.conf.unique()); T=len(s.conf)
        s.q=np.zeros((T,8)); s.uns=np.zeros((T,8),bool)
        for i,c in enumerate(s.conf):
            for W in range(1,8): x=d[(d.conf==c)&(d.W==W)].fail; assert len(x)>=2,(app,c,W); s.q[i,W]=x.mean(); s.uns[i,W]=x.mean()>=.5
        u=d[d.alarm==0][kind]; s.tel=Telemetry(kind,cuts=np.quantile(u,[.25,.5,.75])); K=s.tel.K; s.p=np.zeros((T,7,K))
        for i,c in enumerate(s.conf):
            for j,Q in enumerate(PROBES):
                x=d[(d.conf==c)&(d.W==Q)]; k=np.where(x.alarm==1,K-2,np.searchsorted(s.tel.cuts,x[kind])); s.p[i,j,:-1]=np.bincount(k,minlength=K)[:-1]+.5/(K-1)
                if G is not None:
                    z=G[(G.app==app)&(G.conf==c)&(G.W==Q)]; assert len(z)>=2,(app,c,Q); f=z.fail.mean(); z=z[z.fail==0]; k=np.where(z.alarm==1,K-2,np.searchsorted(s.tel.cuts,z[kind])); s.p[i,j,:-1]+=np.bincount(k,minlength=K)[:-1]
                    s.p[i,j]/=s.p[i,j].sum(); s.p[i,j]*=1-f; s.p[i,j,-1]=f
        s.p/=s.p.sum(-1,keepdims=True)
        s.P=Planner(s.p,s.q,s.uns,s.cost)   # same loss as in the simulations: retention of the final set, a fee per probe, alarms and failures
    def windows(s,W,i,rng):      # a recorded window of set W in configuration i
        x=s.by[i,W]; return x[rng.integers(len(x))]
    def index(s,D):
        s.by={}; z=D[(D.app==s.app)]
        for i,c in enumerate(s.conf):
            for W in range(8):
                x=z[(z.conf==c)&(z.W==W)]
                if len(x)==0: x=z[(z.conf==c)&(z.W==4)]       # idle window missing: use the lightest single withdrawal
                s.by[i,W]=x[['alarm',s.kind,'early','fail']].values
    def replay_staged(s,tau,R=40,seed=1):
        rng=np.random.default_rng(seed); order=np.argsort(-np.array(s.cost),kind='stable'); L=[];U=[];E=[]
        for i in range(len(s.conf)):
            for _ in range(R):
                cur=0; l=0.
                for k in order:
                    c=cur|(1<<k); a,v,e,f=s.windows(c,i,rng); l+=KAP*PC[c]+HARM*a
                    if not a and v<=tau: cur=c
                L.append(l+s.ret[cur]+F*s.q[i,cur]); U.append(s.uns[i,cur]); E.append(s.q[i,cur])
        return np.mean(L),np.mean(U),np.mean(E)
    def replay_feedback(s,tau,R=40,seed=1):
        rng=np.random.default_rng(seed); order=np.argsort(-np.array(s.cost),kind='stable'); lad=np.cumsum([0]+[1<<k for k in order]); L=[];E=[]
        for i in range(len(s.conf)):
            for _ in range(R):
                k=0; l=0.; fl=0; keep=[]
                for t in range(8):
                    a,v,e,f=s.windows(lad[k],i,rng); l+=HARM*a; keep.append(s.ret[lad[k]]); fl|=int(e); k=max(k-1,0) if a else min(k+1,3) if v<tau else k
                L.append(l+(sum(keep[-2:])*8+s.ret[lad[k]]*4)/20+F*fl); E.append(fl)
        return np.mean(L),np.mean(E)
    def controllers(s,full=True):
        P,out={},{}; pol=lambda M:TablePolicy(M,s.P,s.tel); info={}
        M,i=s.P.solve(); out['REMIT']=pol(M); info['REMIT']=i
        M,i=s.P.solve(banned=SINGLE_BAN); out['REMIT, individual probes']=pol(M); info['REMIT, individual probes']=i
        if not full: return out,info
        o=s.P.tune_greedy(); out['Greedy value of inf.']=pol(o[0]); info['Greedy value of inf.']=o[1]
        g=[(*s.replay_staged(t),t) for t in np.quantile(s.D[s.kind],np.linspace(.05,1,40))]; ok=[x for x in g if x[1]<=ALPHA and x[2]<=ALPHA]; b=min(ok) if ok else min(g,key=lambda x:x[1]); out['Staged canary']=Staged(s.cost,s.tel,b[3]); info['Staged canary']=dict(loss=b[0],un=b[1],ep=b[2],tau=b[3],feasible=bool(ok))
        g=[(*s.replay_feedback(t),t) for t in np.quantile(s.D[s.kind],np.linspace(.05,1,40))]; ok=[x for x in g if x[1]<=ALPHA]; b=min(ok) if ok else min(g,key=lambda x:x[1]); out['Feedback']=('feedback',b[2]); info['Feedback']=dict(loss=b[0],ep=b[1],tau=b[2],feasible=bool(ok))
        out['Each alone, together']=Singles(s.cost); return out,info
def setups(guarded=False):
    D=pd.read_csv(f'{testbed.HERE}/data/calibration_runs.csv'); S={}; G=pd.read_csv(f'{testbed.HERE}/data/guarded_probes.csv') if guarded else None
    for app,kind in (('A','cpu'),('B','pool'),('B','cpu')): x=Setup(D,app,kind,G); x.index(D); S[app,kind]=x
    return S
if __name__=='__main__':
    import sys
    for (a,k),s in setups('guarded' in sys.argv).items():
        c,i=s.controllers(full=(a,k)!=('B','cpu')); print(a,k,'configurations',len(s.conf),'cuts',s.tel.cuts.round(3),'individually safe',int((~s.uns[:,[1,2,4]]).all(1).sum()),'joint hazard',int(((~s.uns[:,[1,2,4]]).all(1)&s.uns[:,7]).sum()),'states',s.P.H)
        for n,v in i.items(): print('  ',n,{x:(round(float(y),4) if not isinstance(y,bool) else y) for x,y in v.items()})
