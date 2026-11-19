// closure3.c : exact min-AND decision on a care set via AND-closure. Functions on R<=128 care rows = __int128 bit vectors.
// usage: closure3 inst.txt MODE   (inst: "R n M" then n input vectors then M output vectors, hex 128-bit)
// MODE r  : K = r (r = nonlinear rank of outputs): W = O+aff; y0 must lie in W; closure from aff+y0 must reach dim W.
// MODE r1 : K = r+1: W_full = O+aff+<e>; e = y0 (if y0 not in O+aff) or the first later gate outside O+aff.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned __int128 u128; typedef unsigned long long u64;
static int hib(u128 x){ u64 h=(u64)(x>>64); if(h) return 64+63-__builtin_clzll(h); return 63-__builtin_clzll((u64)x); }
typedef struct { u128 v[140]; int piv[140]; int m; } Ech;
static u128 red(const Ech*E,u128 x){ for(int i=0;i<E->m;i++) if((x>>E->piv[i])&1) x^=E->v[i]; return x; }
static int ins(Ech*E,u128 x){ x=red(E,x); if(!x) return 0; int p=hib(x);
  for(int i=0;i<E->m;i++) if((E->v[i]>>p)&1) E->v[i]^=x; E->v[E->m]=x; E->piv[E->m]=p; E->m++; return 1; }
static int R,n,M; static u128 X[64],O[64],ONE;
static long long nclos=0;
static int closure(const Ech*W,u128*ub,int m,int wdim,u128*trace,int*ntrace){
  Ech U; U.m=0; for(int i=0;i<m;i++) ins(&U,ub[i]); nclos++;
  while(1){
    int changed=0; int m0=m; u128 A=0; int nb=m0-1;
    u128 r[140]; u128 comb[140]; int pv[140];
    for(u64 g=1; g<(1ULL<<nb); g++){
      int bit=__builtin_ctzll(g); A^=ub[bit+1];
      int np=0;
      for(int j=0;j<m0;j++){
        u128 x=red(W,A&ub[j]); u128 c=(u128)1<<j;
        for(int k=0;k<np;k++) if((x>>pv[k])&1){ x^=r[k]; c^=comb[k]; }
        if(x){ r[np]=x; comb[np]=c; pv[np]=hib(x); np++; }
        else { u128 B=0; for(int k=0;k<m0;k++) if((c>>k)&1) B^=ub[k];
          u128 p=A&B; if(red(&U,p)){ ub[m]=p; if(trace){trace[2*(*ntrace)]=A;trace[2*(*ntrace)+1]=B;(*ntrace)++;} m++; ins(&U,p); changed=1;
            if(U.m>=wdim) return U.m; } }
      }
    }
    if(!changed) return U.m;
  }
}
static int cmp128(const void*a,const void*b){ u128 x=*(u128*)a,y=*(u128*)b; return x<y?-1:x>y; }
static int cands(u128*gens,int m,const Ech*Wp,const Ech*U,u128*out){
  int k=0; u128 A=0; int nb=m-1;
  for(u64 g=1; g<(1ULL<<nb); g++){ int bit=__builtin_ctzll(g); A^=gens[bit+1];
    u128 B=0; for(u64 h=1; h<(1ULL<<m); h++){ int b2=__builtin_ctzll(h); B^=gens[b2]; u128 p=A&B; if(red(Wp,p)==0) continue; out[k++]=red(U,p); } }
  qsort(out,k,sizeof(u128),cmp128); int t=0; for(int i=0;i<k;i++) if(i==0||out[i]!=out[i-1]) out[t++]=out[i]; return t;
}
static u128 rdhex(const char*s){ u128 v=0; for(;*s&&*s!='\n';s++){ int d= *s<='9'?*s-'0':(*s|32)-'a'+10; v=(v<<4)|d; } return v; }
static u128 lin(int mask){ u128 t=0; for(int i=0;i<n;i++) if((mask>>i)&1) t^=X[i]; return t; }
static void pr(u128 v){ printf("%016llx%016llx",(u64)(v>>64),(u64)v); }
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); char buf[300]; fscanf(f,"%d %d %d\n",&R,&n,&M);
  for(int i=0;i<n;i++){ fgets(buf,300,f); X[i]=rdhex(buf);} for(int j=0;j<M;j++){ fgets(buf,300,f); O[j]=rdhex(buf);} fclose(f);
  ONE = R==128? ~(u128)0 : (((u128)1<<R)-1);
  Ech Wo; Wo.m=0; ins(&Wo,ONE); for(int i=0;i<n;i++) ins(&Wo,X[i]); int da=Wo.m; for(int j=0;j<M;j++) ins(&Wo,O[j]); int r=Wo.m-da;
  int mode1=!strcmp(argv[2],"r1");
  printf("rows %d n %d M %d dim(aff) %d rank r %d mode %s K=%d\n",R,n,M,da,r,argv[2],r+mode1);
  int ny=0,best=0,nin=0; u128*cand=malloc(sizeof(u128)*(1<<22));
  for(int a=1;a<(1<<n);a++) for(int b=a+1;b<(1<<n);b++){ int c=a^b; if(c<b) continue; ny++;
    u128 y0=lin(a)&lin(b); int inW = red(&Wo,y0)==0;
    u128 ub[140]; int m=0; ub[m++]=ONE; for(int i=0;i<n;i++) ub[m++]=X[i]; ub[m++]=y0;
    u128 tr[280]; int nt=0; int bd=0;
    if(!mode1){ if(!inW) continue; nin++;
      int d=closure(&Wo,ub,m,Wo.m,tr,&nt); bd=d;
      if(d>=Wo.m){ printf("SOLUTION K=%d y0=<%d,%d>\n",r,a,b); for(int i=0;i<nt;i++){ printf(" "); pr(tr[2*i]); printf(" "); pr(tr[2*i+1]); printf("\n"); } fflush(stdout); }
    } else {
      if(!inW){ Ech W=Wo; ins(&W,y0); int d=closure(&W,ub,m,W.m,tr,&nt); bd=d;
        if(d>=W.m){ printf("SOLUTION K=%d y0=<%d,%d> (y0 outside O+aff)\n",r+1,a,b); for(int i=0;i<nt;i++){ printf(" "); pr(tr[2*i]); printf(" "); pr(tr[2*i+1]); printf("\n"); } fflush(stdout); }
      } else { nin++;
        u128 ub1[140]; memcpy(ub1,ub,sizeof(u128)*m); int d1=closure(&Wo,ub1,m,Wo.m,tr,&nt); int m1=m+nt;
        if(d1>=Wo.m){ printf("SOLUTION K=%d (r) y0=<%d,%d>\n",r,a,b); fflush(stdout); bd=d1; }
        else { Ech U1; U1.m=0; for(int i=0;i<m1;i++) ins(&U1,ub1[i]);
          int k=cands(ub1,m1,&Wo,&U1,cand);
          for(int i=0;i<k;i++){ u128 e=cand[i]; Ech W=Wo; ins(&W,e); u128 ub2[140]; memcpy(ub2,ub1,sizeof(u128)*m1); int m2=m1; ub2[m2++]=e;
            u128 tr2[280]; int nt2=0; int d=closure(&W,ub2,m2,W.m,tr2,&nt2); if(d>bd) bd=d;
            if(d>=W.m){ printf("SOLUTION K=%d y0=<%d,%d> e=",r+1,a,b); pr(e); printf("\n"); for(int j=0;j<nt;j++){ printf(" "); pr(tr[2*j]); printf(" "); pr(tr[2*j+1]); printf("\n"); } printf(" e-gate then:\n"); for(int j=0;j<nt2;j++){ printf(" "); pr(tr2[2*j]); printf(" "); pr(tr2[2*j+1]); printf("\n"); } fflush(stdout); }
          }
        }
      }
    }
    if(bd>best) best=bd;
  }
  printf("done: %d y0 subspaces (%d with y0 in O+aff), best closure dim %d (target %d), closures %lld\n",ny,nin,best,Wo.m+mode1,nclos);
  return 0;
}
