// Symmetry-restricted (cyclic group G of ODD order k) flip-graph walker, trace-form terms over GF(2^n).
// Thread-per-walker. Terms stored explicitly; each term = g^IX (rep of its orbit). Flips/reductions are
// applied on orbit representatives and propagated to the whole orbit (valid for odd k: sum_{m<k} g^m t = orbit sum).
// usage: sflip cfg.bin reps.txt nthr steps launches plim excess target rseed outprefix maxsec npl nfl
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <ctime>
#ifndef KMAX
#define KMAX 256
#endif
typedef unsigned short u16; typedef unsigned long long u64;
__constant__ int cK, cQ, cN;
__constant__ int cPerm[64][3];
__device__ __forceinline__ u64 xs(u64&s){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
__device__ __forceinline__ unsigned rnd(u64&s,unsigned m){return (unsigned)(((xs(s)>>32)*(u64)m)>>32);}
struct St{ u64 t[KMAX]; int K; unsigned used[8]; };
#define FN(x,s) ((int)(((x)>>(16*(s)))&0xfff))
#define FE(x,s) ((int)(((x)>>(16*(s)+12))&3))
#define FX(x,s) ((int)(((x)>>(16*(s)))&0x3fff))
#define TO(x) ((int)(((x)>>48)&0xff))
#define TI(x) ((int)(((x)>>56)&0xff))
#define TV(x) ((x)&0xffffffffffffull)
__device__ const u16* gNR; __device__ const u16* gMW;
__device__ __forceinline__ u16 mw(int j,u16 v){ j%=3; if(j<0)j+=3; return __ldg(&gMW[j*cQ+v]); }
__device__ __forceinline__ u64 pk(const u16*t,int o,int i){u64 r=0; for(int s=0;s<3;s++) r|=(u64)__ldg(&gNR[t[s]])<<(16*s); return r|((u64)o<<48)|((u64)i<<56);}
__device__ __forceinline__ void gap(const u16* T,int m,const u16*t,u16*o){
  for(int s=0;s<3;s++) o[s]=__ldg(&T[((size_t)m*3+s)*cQ + t[cPerm[m][s]]]);
}
__device__ __forceinline__ void get(const St&S,int p,u16*t){u64 x=S.t[p]; for(int s=0;s<3;s++) t[s]=mw(FE(x,s),(u16)FN(x,s));}
__device__ void rm_orbit(St&S,int o){
  for(int p=S.K-1;p>=0;p--) if(TO(S.t[p])==o){ S.t[p]=S.t[S.K-1]; S.K--; }
  S.used[o>>5]&=~(1u<<(o&31));
}
// lambda exponent of q relative to p (both nrm-equal in all slots): sum of exponent differences mod 3
__device__ int add_orbit(St&S,const u16*T,const u16*t0,int i0){
  u16 t[3]={t0[0],t0[1],t0[2]};
  for(int round=0;round<4;round++){
    if(!t[0]||!t[1]||!t[2]) return 0;
    u64 v=pk(t,0,0); int hit=-1;
    for(int p=0;p<S.K;p++){ u64 x=S.t[p]; if(FN(x,0)==FN(v,0)&&FN(x,1)==FN(v,1)&&FN(x,2)==FN(v,2)){hit=p;break;} }
    if(hit<0) break;
    u64 x=S.t[hit]; int lam=((FE(x,0)-FE(v,0))+(FE(x,1)-FE(v,1))+(FE(x,2)-FE(v,2)))%3; if(lam<0)lam+=3;
    rm_orbit(S,TO(x));
    if(lam==0) return -1;
    // (1+w^lam) = w^(3-lam)... 1+w = w^2, 1+w^2 = w
    t[2]=mw(lam==1?2:1,t[2]);
  }
  int k=cK; u16 rep[3]; gap(T,(k-i0)%k,t,rep);
  int d=k; u16 u[3];
  for(int m=1;m<k;m++){ if(k%m) continue; gap(T,m,rep,u); if(u[0]==rep[0]&&u[1]==rep[1]&&u[2]==rep[2]){d=m;break;} }
  if(S.K+d>KMAX) return -9999;
  int id=-1; for(int w=0;w<8;w++) if(~S.used[w]){ id=w*32+__ffs(~S.used[w])-1; break; }
  if(id<0) return -9999;
  S.used[id>>5]|=1u<<(id&31);
  for(int m=0;m<d;m++){ gap(T,m,rep,u); S.t[S.K++]=pk(u,id,m); }
  return d;
}
__device__ void replace2(St&S,const u16*T,int op,int oq,const u16*tp,int ip,const u16*tq,int iq){
  rm_orbit(S,op); if(oq>=0) rm_orbit(S,oq);
  add_orbit(S,T,tp,ip); if(tq) add_orbit(S,T,tq,iq);
}
// reduction of p with q sharing nrm in >=2 slots (gauge-aware). 
__device__ void do_reduce(St&S,const u16*T,int p,int q){
  u64 xp=S.t[p], xq=S.t[q]; u16 tp[3],tq[3]; get(S,p,tp); get(S,q,tq);
  int eq[3]; for(int s=0;s<3;s++) eq[s]=FN(xp,s)==FN(xq,s);
  if(eq[0]&&eq[1]&&eq[2]){ // q = lam * p-term : p <- (1+lam) p, drop q
    int lam=((FE(xq,0)-FE(xp,0))+(FE(xq,1)-FE(xp,1))+(FE(xq,2)-FE(xp,2)))%3; if(lam<0)lam+=3;
    int op=TO(xp), oq=TO(xq), ip=TI(xp);
    if(lam==0){ rm_orbit(S,op); rm_orbit(S,oq); return; }
    u16 nt[3]={tp[0],tp[1],mw(lam==1?2:1,tp[2])};
    replace2(S,T,op,oq,nt,ip,0,0); return; }
  int w=!eq[0]?0:(!eq[1]?1:2); int s1=(w+1)%3, s2=(w+2)%3;
  int d1=FE(xp,s1)-FE(xq,s1), d2=FE(xp,s2)-FE(xq,s2);
  u16 q2[3]; q2[s1]=mw(d1,tq[s1]); q2[s2]=mw(d2,tq[s2]); q2[w]=mw(-d1-d2,tq[w]);
  u16 nt[3]={tp[0],tp[1],tp[2]}; nt[w]^=q2[w];
  replace2(S,T,TO(xp),TO(xq),nt,TI(xp),0,0);
}
__device__ bool try_reduce(St&S,const u16*T,int p){
  u64 xp=S.t[p]; int op=TO(xp);
  for(int q=0;q<S.K;q++){ u64 x=S.t[q]; if(TO(x)==op) continue;
    int e=(FN(x,0)==FN(xp,0))+(FN(x,1)==FN(xp,1))+(FN(x,2)==FN(xp,2));
    if(e>=2){ do_reduce(S,T,p,q); return true; } }
  return false;
}
__global__ void kinit(St* SS,const u16*T,const u16*reps,int nr,u64 seed){
  int id=blockIdx.x*blockDim.x+threadIdx.x; St&S=SS[id]; S.K=0; for(int w=0;w<8;w++)S.used[w]=0;
  for(int r=0;r<nr;r++) add_orbit(S,T,reps+3*r,0);
}
__global__ void kwalk(St* SS,St* BEST,int* bestK,const u16*T,u64 seed,long steps,int plim,int excess,int npl,int nfl,int scramble,int*gbest){
  int id=blockIdx.x*blockDim.x+threadIdx.x; St S=SS[id];
  u64 r=seed*0x9E3779B97F4A7C15ull+id*0xD1B54A32D192ED03ull+1; for(int i=0;i<8;i++) xs(r);
  int best=bestK[id]; int stall=0;
  if(scramble){
    for(int j=0;j<npl;j++){
      int p=rnd(r,S.K), q=rnd(r,S.K); if(TO(S.t[p])==TO(S.t[q])) continue;
      int s=rnd(r,3); u16 tp[3],tq[3]; get(S,p,tp); get(S,q,tq);
      u16 x[3]={tp[0],tp[1],tp[2]}; x[s]^=tq[s]; u16 y[3]={tp[0],tp[1],tp[2]}; y[s]=tq[s];
      if(S.K+2*cK+4>KMAX) break;
      replace2(S,T,TO(S.t[p]),-1,x,TI(S.t[p]),y,TI(S.t[p]));
    }
  }
  for(long it=0;it<steps;it++){
    int p=rnd(r,S.K); u16 t[3]; get(S,p,t); u64 xp=S.t[p]; int op=TO(xp);
    int cnt=0, cq=-1, cs=-1;
    bool red=false; int rq=-1;
    int n0=FN(xp,0),n1=FN(xp,1),n2=FN(xp,2);
    for(int q=0;q<S.K;q++){ u64 x=S.t[q]; if(TO(x)==op) continue;
      int e0=FN(x,0)==n0, e1=FN(x,1)==n1, e2=FN(x,2)==n2; int e=e0+e1+e2;
      if(e>=2){ red=true; rq=q; break; }
      if(e==1){ cnt++; if(rnd(r,cnt)==0){cq=q; cs= e0?0:(e1?1:2);} }
    }
    if(red && !(scramble && it<nfl)){
      do_reduce(S,T,p,rq);
    } else if(cnt>0){
      u16 tq[3]; get(S,cq,tq);
      int rr=(cs+1+rnd(r,2))%3; int w=3-cs-rr;
      { int dd=FE(xp,cs)-FE(S.t[cq],cs); if(dd){ tq[cs]=mw(dd,tq[cs]); tq[rr]=mw(-dd,tq[rr]); } }
      u16 np[3]={t[0],t[1],t[2]}, nq[3]={tq[0],tq[1],tq[2]};
      np[rr]^=tq[rr]; nq[w]^=t[w];
      int oq=TO(S.t[cq]), iq=TI(S.t[cq]), ip=TI(S.t[p]);
      replace2(S,T,op,oq,np,ip,nq,iq);
      // greedy reductions on new terms
      if(!(scramble && it<nfl)){
        for(int g=0;g<4;g++){ bool any=false; for(int x=S.K-1;x>=0 && x>=S.K-2*cK;x--){ if(try_reduce(S,T,x)){any=true;break;} } if(!any)break; }
      }
      stall++;
    } else stall++;
    if(S.K<best){ best=S.K; stall=0; BEST[id]=S; atomicMin(gbest,best); }
    if(stall>plim){
      stall=0;
      if(S.K < best+excess && S.K+3*cK+4<=KMAX){
        int q=rnd(r,S.K), p2=rnd(r,S.K); if(TO(S.t[q])!=TO(S.t[p2])){
          int s0=rnd(r,3), s1=(s0+1)%3, s2=(s0+2)%3; u16 tp[3],tq[3]; get(S,p2,tp); get(S,q,tq);
          // KM plus: p+q = (a+a',b,c) + (a',b+b',c) + (a',b',c+c')   (roles a,b,c = slots s0,s1,s2)
          u16 x[3],y[3],z[3];
          x[s0]=tp[s0]^tq[s0]; x[s1]=tp[s1]; x[s2]=tp[s2];
          y[s0]=tq[s0]; y[s1]=tp[s1]^tq[s1]; y[s2]=tp[s2];
          z[s0]=tq[s0]; z[s1]=tq[s1]; z[s2]=tp[s2]^tq[s2];
          rm_orbit(S,TO(S.t[p2])); rm_orbit(S,TO(S.t[q]));
          add_orbit(S,T,x,0); add_orbit(S,T,y,0); add_orbit(S,T,z,0);
        }
      } else if(S.K>=best+excess){ S=BEST[id]; }
    }
  }
  bestK[id]=best; SS[id]=S;
}
int main(int argc,char**argv){
  if(argc<14){fprintf(stderr,"usage\n");return 1;}
  FILE*f=fopen(argv[1],"rb"); int n,k; fread(&n,4,1,f); fread(&k,4,1,f); int q=1<<n;
  std::vector<int> perm(3*k); fread(perm.data(),4,3*k,f);
  std::vector<u16> tab((size_t)k*3*q); fread(tab.data(),2,tab.size(),f);
  std::vector<u16> hNR(q), hMW(3*q); size_t got=fread(hNR.data(),2,q,f); if(got==(size_t)q) fread(hMW.data(),2,3*q,f);
  else { for(int v=0;v<q;v++){hNR[v]=v; hMW[v]=hMW[q+v]=hMW[2*q+v]=v;} printf("no gauge\n"); } fclose(f);
  u16*dNR,*dMW; cudaMalloc(&dNR,2*q); cudaMalloc(&dMW,6*q); cudaMemcpy(dNR,hNR.data(),2*q,cudaMemcpyHostToDevice); cudaMemcpy(dMW,hMW.data(),6*q,cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(gNR,&dNR,sizeof(dNR)); cudaMemcpyToSymbol(gMW,&dMW,sizeof(dMW));
  std::vector<u16> reps; {FILE*g=fopen(argv[2],"r"); int a,b,c; while(fscanf(g,"%d %d %d",&a,&b,&c)==3){reps.push_back(a);reps.push_back(b);reps.push_back(c);} fclose(g);}
  int nthr=atoi(argv[3]); long steps=atol(argv[4]); int launches=atoi(argv[5]); int plim=atoi(argv[6]); int excess=atoi(argv[7]);
  int target=atoi(argv[8]); u64 seed=atoll(argv[9]); const char*outp=argv[10]; double maxsec=atof(argv[11]); int npl=atoi(argv[12]); int nfl=atoi(argv[13]);
  int perm64[64][3]; for(int m=0;m<k;m++) for(int s=0;s<3;s++) perm64[m][s]=perm[3*m+s];
  cudaMemcpyToSymbol(cK,&k,4); cudaMemcpyToSymbol(cQ,&q,4); cudaMemcpyToSymbol(cN,&n,4); cudaMemcpyToSymbol(cPerm,perm64,sizeof(perm64));
  u16*dT; cudaMalloc(&dT,tab.size()*2); cudaMemcpy(dT,tab.data(),tab.size()*2,cudaMemcpyHostToDevice);
  u16*dR; cudaMalloc(&dR,reps.size()*2); cudaMemcpy(dR,reps.data(),reps.size()*2,cudaMemcpyHostToDevice);
  St*dS,*dB; cudaMalloc(&dS,sizeof(St)*nthr); cudaMalloc(&dB,sizeof(St)*nthr);
  int*dK; cudaMalloc(&dK,4*nthr); int*dg; cudaMalloc(&dg,4);
  int bs=64; kinit<<<nthr/bs,bs>>>(dS,dT,dR,reps.size()/3,seed); cudaDeviceSynchronize();
  St s0; cudaMemcpy(&s0,dS,sizeof(St),cudaMemcpyDeviceToHost); printf("seed K=%d (reps %zu, k=%d)\n",s0.K,reps.size()/3,k);
  std::vector<int> hk(nthr,s0.K); cudaMemcpy(dK,hk.data(),4*nthr,cudaMemcpyHostToDevice);
  int g0=s0.K; cudaMemcpy(dg,&g0,4,cudaMemcpyHostToDevice);
  cudaMemcpy(dB,dS,sizeof(St)*nthr,cudaMemcpyDeviceToDevice);
  time_t t0=time(0); int gb=s0.K; int lastdump=1<<30;
  for(int L=0;L<launches;L++){
    kwalk<<<nthr/bs,bs>>>(dS,dB,dK,dT,seed+L*7919,steps,plim,excess,npl,nfl,(L==0&&npl>0)?1:0,dg);
    cudaError_t e=cudaDeviceSynchronize(); if(e){printf("cuda err %s\n",cudaGetErrorString(e));return 2;}
    cudaMemcpy(hk.data(),dK,4*nthr,cudaMemcpyDeviceToHost);
    int mn=1<<30,cnt=0,arg=0; for(int i=0;i<nthr;i++){ if(hk[i]<mn){mn=hk[i];cnt=0;arg=i;} if(hk[i]==mn)cnt++; }
    St cur; cudaMemcpy(&cur,dS,sizeof(St),cudaMemcpyDeviceToHost);
    printf("L%d t=%lds best=%d (x%d) w0cur=%d\n",L,(long)(time(0)-t0),mn,cnt,cur.K); fflush(stdout);
    if(mn<lastdump){ lastdump=mn; St b; cudaMemcpy(&b,dB+arg,sizeof(St),cudaMemcpyDeviceToHost);
      char fn[512]; sprintf(fn,"%s_K%d.txt",outp,b.K); FILE*o=fopen(fn,"w");
      for(int p=0;p<b.K;p++){ u16 tt[3]; for(int z=0;z<3;z++) tt[z]=hMW[(FE(b.t[p],z))*q+FN(b.t[p],z)]; fprintf(o,"%d %d %d %d %d\n",tt[0],tt[1],tt[2],TO(b.t[p]),TI(b.t[p])); } fclose(o); }
    if(mn<=target) break; if(difftime(time(0),t0)>maxsec) break;
  }
  return 0;
}
