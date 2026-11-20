// bil.c: exact min bilinear rank K <= D+e (e<=4) for a bilinear map F2^a x F2^b -> F2^D given as D (a x b) matrices (bit i*b+j).
// rank-1 elements = alpha (x) beta. K<=D+e iff exists e rank-1 elements R with Y+<R> spanned by its rank-1 elements.
// input: a b D E then D hex matrices. prints solution products.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
static int A,Bn,D,E,N; static uint64_t Y[16],R1[4096]; static int ra[4096],rb[4096];
static unsigned char *isr1; // table over 2^(a*b) if <=2^26
static int rankv(uint64_t*v,int n){uint64_t p[64];memset(p,0,sizeof p);int r=0;for(int i=0;i<n;i++){uint64_t x=v[i];while(x){int h=63-__builtin_clzll(x);if(!p[h]){p[h]=x;r++;break;}x^=p[h];}}return r;}
static int check(uint64_t*g,int n,int pr){ // g independent, n<=12
  static uint64_t el[1<<12]; uint64_t r1[64]; int nr=0; int tot=1<<n; el[0]=0;
  for(int m=1;m<tot;m++){el[m]=el[m&(m-1)]^g[__builtin_ctz(m)]; if(isr1[el[m]] && nr<64) r1[nr++]=el[m];}
  if(nr<n) return 0; if(rankv(r1,nr)!=n) return 0;
  if(pr){ // print a basis of rank-1 elements
    uint64_t p[64];memset(p,0,sizeof p);int c=0; for(int i=0;i<nr;i++){uint64_t x=r1[i];while(x){int h=63-__builtin_clzll(x);if(!p[h]){p[h]=x;c++; 
      // decompose
      int al=0,be=0; for(int ii=0;ii<A;ii++){uint64_t row=(r1[i]>>(ii*Bn))&((1ULL<<Bn)-1); if(row){al|=1<<ii; be=row;}}
      printf("prod alpha %x beta %x\n",al,be); break;} x^=p[h];}}
  }
  return 1;}
static int found=0; static uint64_t g[64];
static void rec(int st,int dep,int e,int n){ if(found) return;
  if(dep==e){ if(rankv(g,n)==n && check(g,n,0)){found=1; check(g,n,1);} return;}
  for(int p=st;p<N&&!found;p++){g[n]=R1[p]; if(rankv(g,n+1)<n+1) continue; rec(p+1,dep+1,e,n+1);} }
int main(){ if(scanf("%d %d %d %d",&A,&Bn,&D,&E)!=4) return 1;
  for(int k=0;k<D;k++) if(scanf("%lx",&Y[k])!=1) return 1;
  isr1=calloc(1ULL<<(A*Bn),1);
  for(int a=1;a<(1<<A);a++) for(int b=1;b<(1<<Bn);b++){uint64_t m=0; for(int i=0;i<A;i++) if(a>>i&1) m|=(uint64_t)b<<(i*Bn); isr1[m]=1; ra[N]=a; rb[N]=b; R1[N++]=m;}
  fprintf(stderr,"rank1 %d\n",N);
  for(int k=0;k<D;k++) g[k]=Y[k]; if(rankv(g,D)!=D){printf("DEP\n");return 0;}
  for(int e=0;e<=E;e++){found=0; rec(0,0,e,D); if(found){printf("FEAS K=%d\n",D+e); return 0;} fprintf(stderr,"e=%d infeasible\n",e);}
  printf("INFEAS Kmin>=%d\n",D+E+1); return 0; }
