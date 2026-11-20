// Warp-per-walker QUADRATIC flip-graph walker: T = sum_k (u_k ^ v_k) (x) w_k (alternating), u,v in GF(2)^N.
// Term stored canonically as plane (p1<p2 two smallest of {u,v,u^v}) + w. hole: p1==0.
// Moves: vector-share flip, w-flip (same w, disjoint planes); reductions: same plane (merge w), same w &
// intersecting planes (merge to one plane). Plus transition on two terms.
// usage: gq seed.txt N M nwarps steps L plim excess target seed out NS maxsec
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
typedef unsigned int u32; typedef unsigned long long u64;
#define FULL 0xffffffffu
__device__ __forceinline__ u64 xs(u64&s){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
__device__ __forceinline__ u32 rnd(u64&s,u32 m){return (u32)((xs(s)>>32)*(u64)m>>32);}
template<int NS> struct Mk { u32 m[NS]; };
template<int NS> __device__ __forceinline__ int popc(const Mk<NS>&a){int c=0;
#pragma unroll
  for(int s=0;s<NS;s++)c+=__popc(a.m[s]);return c;}
template<int NS> __device__ __forceinline__ int nth(const Mk<NS>&a,int n){
#pragma unroll
  for(int s=0;s<NS;s++){int c=__popc(a.m[s]); if(n<c) return s*32+__fns(a.m[s],0,n+1); n-=c;} return -1;}
template<int NS> __device__ __forceinline__ int first(const Mk<NS>&a){
#pragma unroll
  for(int s=0;s<NS;s++) if(a.m[s]) return s*32+__ffs(a.m[s])-1; return -1;}
template<int NS> struct W { u32 f[NS][3]; };
__device__ __forceinline__ void canon(u32*t){ u32 a=t[0],b=t[1],c=a^b; u32 lo=min(a,min(b,c)), hi=max(a,max(b,c)); t[0]=lo; t[1]=a^b^c^lo^hi; }
template<int NS> __device__ __forceinline__ void fetch(const W<NS>&w,int idx,u32*t){
  int own=idx&31, sl=idx>>5;
#pragma unroll
  for(int x=0;x<3;x++){u32 v=0;
#pragma unroll
    for(int s=0;s<NS;s++) if(s==sl) v=w.f[s][x];
    t[x]=__shfl_sync(FULL,v,own);} }
template<int NS> __device__ __forceinline__ void store(W<NS>&w,int idx,int lane,const u32*t){
  if(lane==(idx&31)){
#pragma unroll
    for(int s=0;s<NS;s++) if(s==(idx>>5)){w.f[s][0]=t[0];w.f[s][1]=t[1];w.f[s][2]=t[2];} } }
#define BAL(expr) ({Mk<NS> _r; _Pragma("unroll") for(int s=0;s<NS;s++){u32 p1=w.f[s][0],p2=w.f[s][1],p3=p1^p2,ww=w.f[s][2]; (void)p3;(void)ww;(void)p2; _r.m[s]=__ballot_sync(FULL,(p1!=0)&&(expr)) & ~((idx_excl>>5)==s? (1u<<(idx_excl&31)):0u);} _r;})
template<int NS> __device__ __forceinline__ Mk<NS> partners(const W<NS>&w,int lane){
  bool p[NS];
#pragma unroll
  for(int s=0;s<NS;s++) p[s]=false;
  u32 v[NS][4];
#pragma unroll
  for(int s=0;s<NS;s++){ bool h=w.f[s][0]==0; u32 sent=0x80000000u|((s*32+lane)<<2);
    v[s][0]=h?sent:w.f[s][0]; v[s][1]=h?sent+1:w.f[s][1]; v[s][2]=h?sent+2:(w.f[s][0]^w.f[s][1]); v[s][3]=h?(sent|0x40000000u):w.f[s][2]; }
  for(int d=0;d<32;d++){ int src=(lane+d)&31;
#pragma unroll
    for(int t=0;t<NS;t++){ u32 o[4];
#pragma unroll
      for(int x=0;x<4;x++) o[x]=__shfl_sync(FULL,v[t][x],src);
#pragma unroll
      for(int s=0;s<NS;s++) if(!(d==0&&s==t)){ bool m=(o[3]==v[s][3]);
#pragma unroll
        for(int x=0;x<3;x++) m|=(o[x]==v[s][0])|(o[x]==v[s][1])|(o[x]==v[s][2]);
        p[s]|=m; } } }
  Mk<NS> r;
#pragma unroll
  for(int s=0;s<NS;s++) r.m[s]=__ballot_sync(FULL,p[s]&&w.f[s][0]);
  return r;}
template<int NS> __device__ int reduce(W<NS>&w,int idx,int lane){
  int dr=0;
  while(idx>=0){
    u32 t[3]; fetch(w,idx,t); if(t[0]==0) break;
    u32 q1=t[0],q2=t[1],q3=t[0]^t[1],qw=t[2]; int idx_excl=idx;
    Mk<NS> sp=BAL(p1==q1&&p2==q2);
    int k=first(sp);
    if(k>=0){ u32 tk[3]; fetch(w,k,tk); u32 z[3]={0,0,0}; store(w,idx,lane,z); dr--;
      tk[2]^=qw; if(!tk[2]){store(w,k,lane,z);dr--;break;} store(w,k,lane,tk); idx=k; continue; }
    Mk<NS> sw=BAL(ww==qw && (p1==q1||p1==q2||p1==q3||p2==q1||p2==q2||p2==q3||p3==q1||p3==q2||p3==q3));
    k=first(sw);
    if(k>=0){ u32 tk[3]; fetch(w,k,tk); u32 a[3]={tk[0],tk[1],tk[0]^tk[1]}, b[3]={q1,q2,q3};
      u32 s=0; for(int x=0;x<3;x++)for(int y=0;y<3;y++) if(a[x]==b[y]) s=a[x];
      u32 pa=(a[0]!=s)?a[0]:a[1], pb=(b[0]!=s)?b[0]:b[1];
      u32 z[3]={0,0,0}; store(w,idx,lane,z); dr--;
      tk[0]=s; tk[1]=pa^pb; canon(tk); store(w,k,lane,tk); idx=k; continue; }
    break;
  }
  return dr;
}
template<int NS> __global__ void walk(u32*gs,int*gr,u64*grng,int*gbest,u32*gbs,long steps,int plim,int excess,int target,u64*cnt,int*found){
  const int NT=NS*32;
  int wid=(blockIdx.x*blockDim.x+threadIdx.x)>>5, lane=threadIdx.x&31;
  W<NS> w; u32*S=gs+(size_t)wid*NT*3;
#pragma unroll
  for(int s=0;s<NS;s++) for(int x=0;x<3;x++) w.f[s][x]=S[(s*32+lane)*3+x];
  u64 s_=grng[wid]; int r=gr[wid]; int best=gbest[wid]; long since=0; u64 nf=0;
  Mk<NS> PM=partners(w,lane);
  for(long st=0;st<steps;st++){
    int np=popc(PM);
    if(np){
      int i=nth(PM,rnd(s_,np)); u32 ti[3]; fetch(w,i,ti);
      u32 q1=ti[0],q2=ti[1],q3=ti[0]^ti[1],qw=ti[2]; int idx_excl=i;
      Mk<NS> m1=BAL(p1==q1||p2==q1||p3==q1), m2=BAL(p1==q2||p2==q2||p3==q2), m3=BAL(p1==q3||p2==q3||p3==q3), mw=BAL(ww==qw);
      int c1=popc(m1),c2=popc(m2),c3=popc(m3),c4=popc(mw),tot=c1+c2+c3+c4;
      if(tot){ since++; nf++;
        int k=rnd(s_,tot),j; u32 sv=0; bool wf=false;
        if(k<c1){j=nth(m1,k);sv=q1;} else if(k<c1+c2){j=nth(m2,k-c1);sv=q2;} else if(k<c1+c2+c3){j=nth(m3,k-c1-c2);sv=q3;} else {j=nth(mw,k-c1-c2-c3);wf=true;}
        u32 tj[3]; fetch(w,j,tj);
        u32 a[3]={q1,q2,q3}, b[3]={tj[0],tj[1],tj[0]^tj[1]};
        if(!wf){
          u32 p,q; { int o=rnd(s_,2); int c=0; p=0; for(int x=0;x<3;x++) if(a[x]!=sv){ if(c==o)p=a[x]; c++; } }
          { int o=rnd(s_,2); int c=0; q=0; for(int x=0;x<3;x++) if(b[x]!=sv){ if(c==o)q=b[x]; c++; } }
          if(xs(s_)&1){ ti[0]=sv;ti[1]=p;ti[2]^=tj[2]; tj[0]=sv;tj[1]=p^q; }
          else { tj[0]=sv;tj[1]=q;tj[2]^=ti[2]; ti[0]=sv;ti[1]=p^q; }
        } else {
          int x=rnd(s_,3),y=rnd(s_,3); u32 u1=a[x],v1=a[(x+1)%3],u2=b[y],v2=b[(y+1)%3];
          ti[0]=u1^u2; ti[1]=v1; tj[0]=u2; tj[1]=v1^v2;
        }
        canon(ti); canon(tj); store(w,i,lane,ti); store(w,j,lane,tj);
        r+=reduce(w,i,lane); r+=reduce(w,j,lane); PM=partners(w,lane);
        if(r<best){best=r;since=0;
          u32*B=gbs+(size_t)wid*NT*3;
#pragma unroll
          for(int q=0;q<NS;q++) for(int x2=0;x2<3;x2++) B[(q*32+lane)*3+x2]=w.f[q][x2];
          if(r<=target && lane==0) atomicExch(found,1);
        }
      }
    } else since=plim+1;
    if(since>plim){ since=0;
      if(r<best+excess && r<NT-1){
        Mk<NS> V2; for(int q=0;q<NS;q++) V2.m[q]=__ballot_sync(FULL,w.f[q][0]!=0);
        int a_=nth(V2,rnd(s_,r)), b_=nth(V2,rnd(s_,r));
        if(a_!=b_){ u32 ta[3],tb[3]; fetch(w,a_,ta); fetch(w,b_,tb);
          u32 A[3]={ta[0],ta[1],ta[0]^ta[1]}, B[3]={tb[0],tb[1],tb[0]^tb[1]};
          int x=rnd(s_,3),y=rnd(s_,3); u32 ui=A[x],vi=A[(x+1)%3],uj=B[y],vj=B[(y+1)%3];
          bool inter=false; for(int p=0;p<3;p++)for(int q=0;q<3;q++) inter|=(A[p]==B[q]);
          if(!inter && ta[2]!=tb[2]){
            u32 t1[3]={ui^uj,vi,ta[2]}, t2[3]={uj,vi^vj,ta[2]}, t3[3]={uj,vj,ta[2]^tb[2]};
            canon(t1);canon(t2);canon(t3);
            Mk<NS> F; for(int q=0;q<NS;q++) F.m[q]=~V2.m[q];
            int fr=first(F); store(w,a_,lane,t1); store(w,b_,lane,t3); store(w,fr,lane,t2); r++;
            r+=reduce(w,a_,lane); r+=reduce(w,b_,lane); r+=reduce(w,fr,lane); PM=partners(w,lane);
          } } } }
  }
#pragma unroll
  for(int q=0;q<NS;q++) for(int x=0;x<3;x++) S[(q*32+lane)*3+x]=w.f[q][x];
  if(lane==0){gr[wid]=r;grng[wid]=s_;gbest[wid]=best;atomicAdd(cnt,nf);}
}
static int N,M,NT; static std::vector<u32> TT;
static std::vector<u32> tensor(const u32*S){ std::vector<u32> t(N*N,0);
  for(int k=0;k<NT;k++){u32 u=S[k*3],v=S[k*3+1],c=S[k*3+2]; if(!u)continue;
    for(int i=0;i<N;i++)for(int j=i+1;j<N;j++) if((((u>>i)&(v>>j))^((u>>j)&(v>>i)))&1) t[i*N+j]^=c;}
  return t;}

static void hcanon(u32*t){ u32 a=t[0],b=t[1],c=a^b; u32 lo=std::min(a,std::min(b,c)), hi=std::max(a,std::max(b,c)); t[0]=lo; t[1]=a^b^c^lo^hi; }
static u64 hx(u64&s){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
// host plus transition on state S (NT slots); returns 1 if applied
static int hplus(u32*S,u64&rs){
  std::vector<int> occ,fr; for(int k=0;k<NT;k++) (S[k*3]?occ:fr).push_back(k);
  if(fr.empty()||occ.size()<2) return 0;
  for(int tries=0;tries<20;tries++){
    int a=occ[hx(rs)%occ.size()], b=occ[hx(rs)%occ.size()]; if(a==b) continue;
    u32*ta=S+a*3,*tb=S+b*3; u32 A[3]={ta[0],ta[1],ta[0]^ta[1]}, B[3]={tb[0],tb[1],tb[0]^tb[1]};
    bool inter=false; for(int p=0;p<3;p++)for(int q=0;q<3;q++) inter|=(A[p]==B[q]);
    if(inter||ta[2]==tb[2]) continue;
    int x=hx(rs)%3,y=hx(rs)%3; u32 ui=A[x],vi=A[(x+1)%3],uj=B[y],vj=B[(y+1)%3];
    u32 t1[3]={ui^uj,vi,ta[2]}, t2[3]={uj,vi^vj,ta[2]}, t3[3]={uj,vj,ta[2]^tb[2]};
    hcanon(t1);hcanon(t2);hcanon(t3); int f=fr[0];
    memcpy(ta,t1,12); memcpy(tb,t3,12); memcpy(S+f*3,t2,12); return 1; }
  return 0; }
int main(int ac,char**av){
  if(ac<17){fprintf(stderr,"usage: gq4 seed N M nwarps steps L plim excess target seed out NS maxsec epoch elitefrac npl [seedlist]\n");return 1;}
  N=atoi(av[2]); M=atoi(av[3]); int NW=atoi(av[4]); long spl=atol(av[5]); int L=atoi(av[6]),plim=atoi(av[7]),exc=atoi(av[8]),target=atoi(av[9]); u64 sd=atoll(av[10]); const char*op=av[11];
  int NS=atoi(av[12]); double maxsec=atof(av[13]); NT=NS*32; int epoch=atoi(av[14]); double ef=atof(av[15]); int npl=atoi(av[16]);
  // seeds: av[1] is the reference (tensor); optional av[17] = file listing seed files (assigned round-robin)
  auto load=[&](const char*fn,std::vector<u32>&sv)->int{ sv.assign(NT*3,0); int r0=0; FILE*f=fopen(fn,"r"); u32 a,b,c;
    while(fscanf(f,"%u %u %u",&a,&b,&c)==3){ u32 t[3]={a,b,c}; hcanon(t); sv[r0*3]=t[0];sv[r0*3+1]=t[1];sv[r0*3+2]=c;r0++;} fclose(f); return r0; };
  std::vector<u32> seed; int r0=load(av[1],seed); TT=tensor(seed.data());
  std::vector<std::vector<u32>> seeds; std::vector<int> sr;
  if(ac>17){ FILE*f=fopen(av[17],"r"); char fn[512]; while(fscanf(f,"%511s",fn)==1){ std::vector<u32> sv; int r=load(fn,sv); if(tensor(sv.data())!=TT){printf("seed %s tensor mismatch\n",fn);return 1;} seeds.push_back(sv); sr.push_back(r);} fclose(f);} 
  else { seeds.push_back(seed); sr.push_back(r0); }
  size_t SZ=(size_t)NW*NT*3; std::vector<u32> h(SZ); std::vector<int> hr(NW);
  for(int w=0;w<NW;w++){ memcpy(&h[(size_t)w*NT*3],seeds[w%seeds.size()].data(),NT*12); hr[w]=sr[w%seeds.size()]; }
  std::vector<u64> hs(NW); for(int w=0;w<NW;w++){ hs[w]=((sd*1000003ULL+w+1)*0x9E3779B97F4A7C15ULL)|1; for(int k=0;k<20;k++){u64&x=hs[w];x^=x<<13;x^=x>>7;x^=x<<17;} }
  u64 hrs=sd*7919+12345; for(int k=0;k<10;k++) hx(hrs);
  u32*gs,*gbs;int*gr,*gb,*gf;u64*grng,*cnt;
  cudaMalloc(&gs,SZ*4);cudaMalloc(&gbs,SZ*4);cudaMalloc(&gr,4*NW);cudaMalloc(&gb,4*NW);cudaMalloc(&grng,8*NW);cudaMalloc(&cnt,8);cudaMalloc(&gf,4);
  cudaMemcpy(gs,h.data(),SZ*4,cudaMemcpyHostToDevice);cudaMemcpy(gbs,h.data(),SZ*4,cudaMemcpyHostToDevice);
  cudaMemcpy(gr,hr.data(),4*NW,cudaMemcpyHostToDevice);cudaMemcpy(gb,hr.data(),4*NW,cudaMemcpyHostToDevice);
  cudaMemcpy(grng,hs.data(),8*NW,cudaMemcpyHostToDevice);cudaMemset(cnt,0,8);cudaMemset(gf,0,4);
  int gbest=1<<20; for(int x:sr) gbest=std::min(gbest,x); cudaEvent_t e0,e1;cudaEventCreate(&e0);cudaEventCreate(&e1);cudaEventRecord(e0);
  std::vector<int> hb(NW),cr(NW);
  for(int l=0;l<L;l++){
    if(NS==2) walk<2><<<NW/4,128>>>(gs,gr,grng,gb,gbs,spl,plim,exc,target,cnt,gf);
    else walk<3><<<NW/4,128>>>(gs,gr,grng,gb,gbs,spl,plim,exc,target,cnt,gf);
    cudaError_t er=cudaDeviceSynchronize(); if(er){printf("err %s\n",cudaGetErrorString(er));return 1;}
    cudaMemcpy(hb.data(),gb,4*NW,cudaMemcpyDeviceToHost); cudaMemcpy(cr.data(),gr,4*NW,cudaMemcpyDeviceToHost);
    int mb=1<<20,wi=0; std::vector<int> h1(NT+1,0),h2(NT+1,0); for(int w=0;w<NW;w++){h1[hb[w]]++;h2[cr[w]]++; if(hb[w]<mb){mb=hb[w];wi=w;}}
    u64 cc;cudaMemcpy(&cc,cnt,8,cudaMemcpyDeviceToHost);cudaEventRecord(e1);cudaEventSynchronize(e1);float ms;cudaEventElapsedTime(&ms,e0,e1);
    if(l%10==0||mb<gbest){ printf("launch %d flips %.3e t %.1fs rate %.3e best %d |",l,(double)cc,ms/1000,cc/(ms/1000),mb);
    for(int x=0;x<=NT;x++) if(h1[x]) printf(" %d:%d",x,h1[x]); printf(" || cur"); for(int x=0;x<=NT;x++) if(h2[x]) printf(" %d:%d",x,h2[x]); printf("\n"); fflush(stdout);}
    if(mb<gbest){ std::vector<u32> B(NT*3); cudaMemcpy(B.data(),gbs+(size_t)wi*NT*3,NT*12,cudaMemcpyDeviceToHost);
      int ok=(tensor(B.data())==TT); int rr=0; for(int k=0;k<NT;k++) if(B[k*3]) rr++;
      printf("NEW BEST %d (count %d) tensor_ok=%d t %.1fs\n",mb,rr,ok,ms/1000); fflush(stdout);
      if(ok){gbest=mb; char fn[512]; snprintf(fn,512,"%s_K%d.txt",op,mb); FILE*o=fopen(fn,"w");
        for(int k=0;k<NT;k++) if(B[k*3]) fprintf(o,"%u %u %u\n",B[k*3],B[k*3+1],B[k*3+2]); fclose(o);} }
    if(gbest<=target) break;
    if(ms/1000>maxsec) break;
    if(epoch>0 && (l+1)%epoch==0){
      // EA step: rank by per-walker best (ties random); bottom (1-ef) replaced by elite best-state copies + npl plus transitions
      std::vector<u32> BS(SZ); cudaMemcpy(BS.data(),gbs,SZ*4,cudaMemcpyDeviceToHost); cudaMemcpy(h.data(),gs,SZ*4,cudaMemcpyDeviceToHost);
      std::vector<std::pair<long,int>> ord(NW); for(int w=0;w<NW;w++) ord[w]={((long)hb[w]<<32)|(hx(hrs)&0xffffffff),w};
      std::sort(ord.begin(),ord.end()); int ne=std::max(1,(int)(NW*ef));
      for(int q=ne;q<NW;q++){ int w=ord[q].second, e=ord[hx(hrs)%ne].second;
        memcpy(&h[(size_t)w*NT*3],&BS[(size_t)e*NT*3],NT*12);
        int np=npl? 1+hx(hrs)%npl:0; for(int p=0;p<np;p++) hplus(&h[(size_t)w*NT*3],hrs);
        int r=0; for(int k=0;k<NT;k++) if(h[((size_t)w*NT+k)*3]) r++; cr[w]=r; hb[w]=hb[e]; }
      cudaMemcpy(gs,h.data(),SZ*4,cudaMemcpyHostToDevice); cudaMemcpy(gr,cr.data(),4*NW,cudaMemcpyHostToDevice);
      // per-walker best stays the elite's level (best state buffer copied too)
      for(int q=ne;q<NW;q++){ int w=ord[q].second; } 
      std::vector<u32> NB(BS); for(int q=ne;q<NW;q++){ int w=ord[q].second; memcpy(&NB[(size_t)w*NT*3],&h[(size_t)w*NT*3],NT*12); hb[w]=cr[w]; }
      cudaMemcpy(gbs,NB.data(),SZ*4,cudaMemcpyHostToDevice); cudaMemcpy(gb,hb.data(),4*NW,cudaMemcpyHostToDevice);
    }
  }
  return 0;
}
