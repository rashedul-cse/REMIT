/* Discrete-time (1 s) stochastic model of an overloaded service with two
   resources (database CPU, connection pool) and three temporary interventions.
   Service types: 0 A single bottleneck {recommendations, admission limit, client retries}
                  1 B hidden pool      {recommendations, admission limit, batch job}
                  2 C non-monotone     {recommendations, admission limit, autoscaler freeze}
   Bit i of W set = intervention i WITHDRAWN. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define NP 12
typedef struct { uint64_t a, b; } rng;
static float ZT[65536]; static int zt_ready = 0;
static double probit(double p){ /* Acklam */
  static const double a[]={-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00},
  b[]={-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,6.680131188771972e+01,-1.328068155288572e+01},
  c[]={-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,-2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00},
  d[]={7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,3.754408661907416e+00};
  double q,r; if(p<0.02425){q=sqrt(-2*log(p));return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5])/((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);}
  if(p>1-0.02425){return -probit(1-p);} q=p-0.5;r=q*q;return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q/(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);}
void init(void){ for(int i=0;i<65536;i++) ZT[i]=(float)probit((i+0.5)/65536.0); zt_ready=1; }
static inline uint64_t nx(rng*r){ uint64_t s1=r->a,s0=r->b,res=s0+s1; r->a=s0; s1^=s1<<23; r->b=s1^s0^(s1>>18)^(s0>>5); return res; }
static uint64_t sm(uint64_t*x){uint64_t z=(*x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
/* State carried between segments. c1 and c2 count the current unbroken run of seconds above the
   alarm and failure limits, so a violation that crosses a segment boundary is measured whole. */
typedef struct { double q,x,retry,extra; int left,c1,c2; rng g; } st;
static void seed(st*s,uint64_t k){ memset(s,0,sizeof*s); s->g.a=sm(&k); s->g.b=sm(&k); s->x=0.05*ZT[nx(&s->g)>>48]; }
/* par: D C rec lim R spike P rechold batch extra_cap - type. Returns the longest unbroken run above the
   failure limit that is in progress during the segment, counting seconds before the segment began.
   abort_delay>=0: guarded segment, all interventions restored abort_delay s after an alarm. */
static int seg(const double*p,int W,int T,double sr,st*s,int abort_delay,int stop_on_fail,int*alarm,double*cpu,double*pool,int*t_on){
  const double D=p[0],C0=p[1],rec=p[2],lim=p[3],R=p[4],sp=p[5],P0=p[6],rh=p[7],bf=p[8],ex=p[9]; const int ty=(int)p[11];
  int lo=0,c2=s->c2,c1=s->c1,al=0,on=0,ab=-1; double sc=0,sp_=0; const uint64_t thr=(uint64_t)(sr*18446744073709551615.0);
  for(int t=0;t<T;t++){
    if(ab==0) W=0; if(ab>0) ab--;
    uint64_t u=nx(&s->g),v=nx(&s->g);
    s->x=0.98*s->x+0.0099498743710662*ZT[u&65535];
    if(s->left>0) s->left--; else if(v<thr) s->left=30;
    double lam=D*(1+s->x)*(s->left>0?1+sp:1);
    if(!(W&2)) lam*=1-lim;
    double work=(W&1)?1+rec:1, hold=(W&1)?1+rh:1;
    if(ty==0&&(W&4)) lam+=s->retry;
    if(ty==2){ double tgt=(W&4)?ex:0; if(s->extra<tgt) s->extra+=ex/60; if(s->extra>tgt) s->extra=tgt; }
    double C=C0*(1+s->extra), P=P0*((ty==1&&(W&4))?1-bf:1);
    double a=lam+ZT[(u>>16)&65535]*sqrt(lam); if(a<0)a=0;
    double mc=C/work, mp=P/hold, mu=mc<mp?mc:mp;
    double off=s->q+a, served=off<mu?off:mu; s->q=off-served; if(s->q>30*mu) s->q=30*mu;
    double lat=s->q/mu; double late=lat-1; if(late<0)late=0; if(late>1)late=1; s->retry=R*late*served;
    if(ab!=0){ sc+=served*work/C; sp_+=served*hold/P; on++; }
    if(lat>1){ if(++c1>=5&&!al){al=1; if(abort_delay>=0) ab=abort_delay;} } else c1=0;
    if(lat>2){ if(++c2>lo) lo=c2; if(stop_on_fail&&lo>=30) break; } else c2=0;
  }
  s->c1=c1; s->c2=c2;
  *alarm=al; *cpu=on?sc/on:0; *pool=on?sp_/on:0; *t_on=on; return lo;
}
/* failure counts for listed (scenario, W) cells, reps k0..k0+reps-1, common random numbers across W */
void count_fail(int n,const double*par,const int*W,const uint64_t*base,int k0,int reps,int T,double sr,int*out){
  if(!zt_ready)init();
  #pragma omp parallel for schedule(dynamic,16)
  for(int i=0;i<n;i++){ int c=0; for(int k=0;k<reps;k++){ st s; seed(&s,base[i]+k0+k); int al,on; double x,y; c+=seg(par+NP*i,W[i],T,sr,&s,-1,1,&al,&x,&y,&on)>=30; } out[i]=c; }
}
/* n runs advance from their stored state: guarded probe (120 s) + settling, or unguarded final phase */
int st_size(void){return sizeof(st);}
void start(int n,const double*par,const uint64_t*sd,double sr,int warm,void*S){ if(!zt_ready)init(); st*s=S;
  #pragma omp parallel for
  for(int i=0;i<n;i++){ seed(s+i,sd[i]); int al,on;double x,y; seg(par+NP*i,0,warm,sr,s+i,-1,0,&al,&x,&y,&on);} }
void probe(int n,const double*par,const int*W,void*S,double sr,int T,int delay,int settle,uint8_t*alarm,uint8_t*fail,float*cpu,float*pool,float*on_frac){ st*s=S;
  #pragma omp parallel for schedule(dynamic,64)
  for(int i=0;i<n;i++){ if(W[i]<0) continue; int al,al2,on;double x,y,x2,y2; int f=seg(par+NP*i,W[i],T,sr,s+i,delay,0,&al,&x,&y,&on)>=30; int on1=on;
    if(settle>0) f|=seg(par+NP*i,0,settle,sr,s+i,-1,0,&al2,&x2,&y2,&on)>=30; alarm[i]=al;fail[i]=f;cpu[i]=x;pool[i]=y;on_frac[i]=(float)on1/T; } }
void final_(int n,const double*par,const int*W,void*S,double sr,const int*T,int delay,uint8_t*fail,float*on_frac){ st*s=S;
  #pragma omp parallel for schedule(dynamic,64)
  for(int i=0;i<n;i++){ if(W[i]<0) continue; int al,on;double x,y; fail[i]=seg(par+NP*i,W[i],T[i],sr,s+i,delay,delay<0,&al,&x,&y,&on)>=30; on_frac[i]=delay<0?1.f:(float)on/T[i]; } }
