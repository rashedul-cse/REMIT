"""Analytical study (Section 6): policy grid, limits of probing, drift, advice, sequential test, solver size."""
import itertools, math, resource
import scipy.sparse as sp
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from common import *
from remit.analytic import *

os.chdir(RES)
PRIOR = np.array([0.50, 0.20, 0.12, 0.12, 0.06]); F = 15.
FAMS = {'Retain all': dict(banned=(0, 1, 2)), 'Single probe': dict(max_probes=1), 'Adaptive individual': dict(banned=(2,)), 'Adaptive joint (REMIT)': dict()}

# ---- policy grid and best restoration probability
rows=[]
def summ(M,y):
    e=M.evaluate(y); return dict(loss=e['loss'],risk=e['risk'],full_given_safe=e['act'][0,3],full_uncond=float(M.w[0]*e['act'][0,3]),r_max=e['r'].max(),probes=float(M.w@e['probes'].sum(1)))
for eps in [0.01,0.05,0.10,0.15,0.20]:
  for kap in [0.1,0.25,0.5]:
    M=two_intervention_model(eps,PRIOR,kappa=kap,F=F)
    for al in [0.01,0.025,0.05,0.10]:
      for f,kw in FAMS.items():
        d=dict(loss=10.0,risk=0.0,full_given_safe=0,full_uncond=0,r_max=0,probes=0) if f=='Retain all' else summ(M,M.solve(al,**kw))
        rows.append(dict(eps=eps,kappa=kap,alpha=al,policy=f,**d))
E1=pd.DataFrame(rows); E1.to_csv('analytic_grid.csv',index=False)
# E2 statewise-risk frontier: max full restoration given all-safe
rows=[]
for eps in [0.05,0.10,0.20]:
  for N in range(0,9):
    M=two_intervention_model(eps,PRIOR,F=F,N=N) if N else None
    for nm,ban in [('individual',(2,)),('any',())]:
      if N==0: v=0.05
      else:
        obj=np.zeros(M.nV); w0=np.eye(5)[0]; obj=-M.coef(w0,np.tile([0,0,0,1.],(5,1)),None)
        y=M.solve(0.05,mode='state',banned=ban,objective=obj); v=M.evaluate(y)['act'][0,3]
      rows.append(dict(eps=eps,N=N,probes=nm,max_restore=v))
E2=pd.DataFrame(rows); E2.to_csv('analytic_frontier.csv',index=False)
log('grid done')

# ---- drift of the state mix, advice of unknown quality, covering numbers
al = .05                                             # the grid above ran over other limits
M=two_intervention_model(.10,PRIOR,F=F)
# E3: distribution shift
pol={}; 
for nm,kw in {'nominal':{}, 'robust 0.05':dict(rho=.05),'robust 0.10':dict(rho=.10),'robust 0.20':dict(rho=.20),'statewise':dict(mode='state')}.items():
    pol[nm]=M.solve(al,**kw)
rows=[]
for nm,y in pol.items():
    e=M.evaluate(y)
    print(nm,'loss',round(e['loss'],4),'risk',round(e['risk'],4),'r',e['r'].round(4),'full|safe',round(e['act'][0,3],4),{r:round(worst_tv(e['r'],PRIOR,r),4) for r in (0,.05,.1,.2)})
    for d in np.round(np.arange(0,.31,.05),2):
        w=PRIOR.copy(); w[0]-=d; w[1]+=d
        for eps in (.10,.15,.20):
            Mt=two_intervention_model(eps,w,F=F); g=Mt.evaluate(y)
            ret=10.
            rows.append(dict(policy=nm,shift=d,eps=eps,risk=g['risk'],loss=g['loss'],full=g['act'][0,3]))
E3=pd.DataFrame(rows); E3.to_csv('analytic_drift.csv',index=False)
# E5: advice of unknown quality
R,mass=M.risk_rows(); nv=M.nV
def adv(eta): 
    p1=np.where(np.arange(5)==1,eta,1-eta); return np.c_[1-p1,p1]   # P(z|theta), z=1: "interaction"
def solve_menu(etahat,mode):
    Z=adv(etahat); c=np.concatenate([M.coef(PRIOR*Z[:,z],M.loss,M.pcost) for z in (0,1)])
    Aeq=sp.block_diag([M.Aeq,M.Aeq]).tocsr(); beq=np.r_[M.beq,M.beq]
    if mode=='trust':
        A=sp.csr_matrix(np.concatenate([(PRIOR*Z[:,z])@R for z in (0,1)])[None]); b=np.array([al]); ex=0
    else:
        ex=5; I=-sp.eye(5); Rs=sp.csr_matrix(R); O=sp.csr_matrix((5,nv))
        A=sp.vstack([sp.hstack([Rs,O,I]),sp.hstack([O,Rs,I]),sp.hstack([sp.csr_matrix((1,2*nv)),sp.csr_matrix(PRIOR[None])])]).tocsr(); b=np.r_[np.zeros(10),al]
        Aeq=sp.hstack([Aeq,sp.csr_matrix((Aeq.shape[0],ex))]).tocsr()
    r=linprog(np.r_[c,np.zeros(ex)],A,b,Aeq,beq,(0,None),method='highs'); assert r.status==0
    return r.x[:nv],r.x[nv:2*nv]
base=M.evaluate(pol['nominal'])['loss']; rows=[]
for etahat in (.7,.8,.9,.95):
  for mode in ('trust','certified'):
    ys=solve_menu(etahat,mode); ev=[M.evaluate(y) for y in ys]
    advr=float(PRIOR@np.maximum(ev[0]['r'],ev[1]['r']))
    for eta in np.round(np.arange(0,1.01,.05),2):
        Z=adv(eta); L=sum(PRIOR*Z[:,z]@ev[z]['L'] for z in (0,1)); rk=sum(PRIOR*Z[:,z]@ev[z]['r'] for z in (0,1))
        rows.append(dict(assumed=etahat,mode=mode,accuracy=eta,loss=L,risk=rk,adversarial_risk=advr,no_advice_loss=base))
E5=pd.DataFrame(rows); E5.to_csv('analytic_advice.csv',index=False)
for k,g in E5.groupby(['assumed','mode']):
    g=g.set_index('accuracy'); x=g.loss-base; be=[a for a in g.index if g.loss[a]<=base+1e-9]
    print(k,'adv risk',round(g.adversarial_risk.iloc[0],4),'break-even acc',be[0] if be else None,'loss@',{a:round(g.loss[a],3) for a in (.5,.7,.9,1.)},'risk@',{a:round(g.risk[a],4) for a in (0.,.5,.7,.9,1.)})
# covering numbers
def cover(t,r,k):
    B=list(itertools.combinations(range(t),r)); K=list(itertools.combinations(range(t),k))
    A=np.array([[set(a)<=set(b) for b in B] for a in K],float)
    s=milp(np.ones(len(B)),constraints=LinearConstraint(A,1),integrality=np.ones(len(B)),bounds=Bounds(0,1),options=dict(time_limit=60)); return int(round(s.fun)),s.status
kl=lambda a,b:a*math.log(a/b)+(1-a)*math.log((1-a)/(1-b))
rows=[]
for t in (4,6,8):
  for k in (2,3):
    for r in range(k,t+1):
      c,st=cover(t,r,k); rows.append(dict(t=t,k=k,r=r,cover=c,frac=math.comb(t,k)/math.comb(r,k),status=st))
C=pd.DataFrame(rows); C.to_csv('covering_numbers.csv',index=False)

# ---- policy robust to state mix and probe error
def joint_robust(rho,eps_grid,obj_eps=.10):
    M0=two_intervention_model(obj_eps,PRIOR,F=F); nv=M0.nV; C=5
    c=np.r_[M0.coef(M0.w,M0.loss,M0.pcost)]; Ab,bb=[],[]; ne=len(eps_grid); ex=(2+C)*ne
    for j,e in enumerate(eps_grid):
        R,mass=two_intervention_model(e,PRIOR,F=F).risk_rows()
        def pad(X):
            L=[sp.csr_matrix((X.shape[0],2+C))]*ne; L=list(L); L[j]=sp.csr_matrix(X); return sp.hstack(L)
        Ab+=[sp.hstack([sp.csr_matrix((mass@R)[None]),pad(np.r_[0.,rho,mass][None])]),
             sp.hstack([sp.csr_matrix(R),pad(np.c_[-np.ones((C,2)),np.zeros((C,C))])]),
             sp.hstack([sp.csr_matrix(-R),pad(np.c_[np.ones(C),np.zeros(C),-np.eye(C)])])]
        bb+=[np.r_[al,np.zeros(2*C)]]
    b=np.zeros((nv+ex,2)); b[:,1]=np.inf
    for j in range(ne): b[nv+j*(2+C),0]=-np.inf
    Aeq=sp.hstack([M0.Aeq,sp.csr_matrix((M0.Aeq.shape[0],ex))]).tocsr()
    r=linprog(np.r_[c,np.zeros(ex)],sp.vstack(Ab).tocsr(),np.concatenate(bb),Aeq,M0.beq,b,method='highs'); assert r.status==0
    return r.x[:nv]
rows=[]; pol={'mix+channel':joint_robust(.10,[.10,.125,.15,.175,.20]),'channel only':joint_robust(0.,[.10,.15,.20])}
for nm,y in pol.items():
    wc=max(worst_tv(two_intervention_model(e,PRIOR,F=F).evaluate(y)['r'],PRIOR,.10) for e in np.linspace(.10,.20,101))
    print(nm,'worst over fine eps grid and rho=.10',wc)
    for d in np.round(np.arange(0,.31,.05),2):
        w=PRIOR.copy(); w[0]-=d; w[1]+=d
        for eps in (.10,.15,.20):
            g=two_intervention_model(eps,w,F=F).evaluate(y); rows.append(dict(policy=nm,shift=d,eps=eps,risk=g['risk'],loss=g['loss'],full=g['act'][0,3]))
X=pd.DataFrame(rows); pd.concat([pd.read_csv('analytic_drift.csv').query("policy not in @pol"),X]).to_csv('analytic_drift.csv',index=False)

# ---- sequential covering test, drift certificate, solver size
kl=lambda a,b:a*math.log(a/b)+(1-a)*math.log((1-a)/(1-b))
cov=pd.read_csv('covering_numbers.csv'); rg=np.random.default_rng(9); T2=[]
def sprt(M,b,g,a,eta,pp,n=20000):
    up,dn=math.log((1-g)/b),math.log(g/(1-b)); A,B=math.log(1/a),-math.log(M/eta); L=np.zeros(n); N=np.zeros(n,int); st=np.zeros(n,int)
    while (st==0).any():
        i=st==0; ps=rg.random(i.sum())<pp; L[i]+=np.where(ps,up,dn); N[i]+=1; st[i&(L>=A-1e-12)]=1; st[i&(L<=B+1e-12)]=-1
    return st,N
for e in (.05,.10,.20):
    for s_ in (2,4,8):
        M=int(cov[(cov.t==8)&(cov.k==2)&(cov.r==s_)].cover.iloc[0]); r=math.ceil(math.log(1/.05)/math.log(1/e)-1e-9); a,eta=.05,.10
        st,N=sprt(M,e,e,a,eta,1-e,40000); pacc=(st==1).mean(); EN=N.mean(); full=pacc**M; exp_tot=EN*sum(pacc**j for j in range(M)); st2,_=sprt(M,e,e,a,eta,e,40000)
        T2.append(dict(err=e,s=s_,M=M,allpass_probes=M*r,allpass_restore=(1-e)**(M*r),seq_restore=full,seq_probes=exp_tot,seq_risk=(st2==1).mean(),upper=M*(math.log(1/a)+math.log((1-e)/e))/kl(1-e,e),lower=math.comb(8,2)/math.comb(s_,2)*kl(1-eta,a)/kl(1-e,e)))
T2=pd.DataFrame(T2); T2.to_csv('sequential_test.csv',index=False); print(T2.round(4).to_string())
# drift-certified LP on the analytical model: risk row + eps * expected probes
PR=[.5,.2,.12,.12,.06]; MM=two_intervention_model(.10,PR,F=15.); R,mass=MM.risk_rows(); NR=np.array([MM.coef(np.eye(5)[c],np.zeros((5,4)),np.ones((5,3))) for c in range(5)]); nv=MM.nV; cost_=MM.coef(MM.w,MM.loss,MM.pcost)
def solve_rows(RR,rho,al=.05):
    C=5; ex=2+C; top=np.r_[mass@RR,0.,rho,mass]; a=np.c_[RR,-np.ones((C,2)),np.zeros((C,C))]; b=np.c_[-RR,np.ones(C),np.zeros(C),-np.eye(C)]
    bd=np.zeros((nv+ex,2)); bd[:,1]=np.inf; bd[nv,0]=-np.inf
    r=linprog(np.r_[cost_,np.zeros(ex)],sp.csr_matrix(np.vstack([top,a,b])),np.r_[al,np.zeros(2*C)],sp.hstack([MM.Aeq,sp.csr_matrix((MM.Aeq.shape[0],ex))]).tocsr(),MM.beq,bd,method='highs'); assert r.status==0; return r.x[:nv]
DR=[]
for rho in (0.,.05,.10):
    for eps in (0,.005,.01,.015,.02,.03,.04,.05):
        y=solve_rows(R+eps*NR,rho); e=MM.evaluate(y); nb=MM.solve(max(.05-4*eps,0),rho=rho) if .05-4*eps>=0 else None
        worst=max(worst_tv(two_intervention_model(.10,PR,F=15.,gamma=g).evaluate(y)['r'] if False else MM.evaluate(y,p=two_intervention_model(min(.10+eps,.999),PR,F=15.).p)['r'],np.array(PR),rho) for g in (0,))
        DR.append(dict(rho=rho,eps=eps,loss=e['loss'],full=e['act'][0,3],probes=float(MM.w@e['probes'].sum(1)),worst_case_if_error_rises=worst,naive_loss=MM.evaluate(nb)['loss'] if nb is not None else np.nan))
DR=pd.DataFrame(DR); DR.to_csv('drift_certificate.csv',index=False); print(DR.round(4).to_string())
# scalability
SC=[]
for m,N in ((2,4),(3,2),(3,3),(4,2),(4,3),(5,2)):
    acts=subsets(m); q=len(acts)-1; Tn=60; r_=np.random.default_rng(m); u=r_.random((Tn,len(acts)))<.4; u[:,0]=False; pp=np.where(u[:,1:],.1,.9); p=np.stack([pp*.6,pp*.4,1-pp],-1)
    loss=np.array([[sum(10/m for i in range(m) if i not in a) for a in acts]]*Tn)+15.*u; t_=time.time(); X=Problem(p,np.full(Tn,1/Tn),loss,u.astype(float),np.full((Tn,q),.5),N); tb=time.time()-t_; X.solve(.05); SC.append(dict(m=m,horizon=N,probe_sets=q,states=len(X.states),variables=X.nV,build_s=tb,total_s=time.time()-t_,peak_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)); print(SC[-1],flush=True)
pd.DataFrame(SC).to_csv('solver_size.csv',index=False)
