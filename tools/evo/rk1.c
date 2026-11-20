// rk1.c — exact neighbourhood test: does a 16-term algorithm exist that shares K-r terms (alpha_t beta_t^T) with a
// given K-term F_8-bilinear multiplication algorithm for F_{8^n}?  For every dropped r-subset R (J = kept terms):
// W = D + S_J;  need (r-1) rank-one matrices spanning W/S_J (dim W/S_J = 8 - dim(D cap S_J) must be <= r-1).
// Enumerates ALL rank-one elements of W (alpha over P^{n-1}(F_8), beta from the kernel) -> exact yes/no.
// usage: rk1 n seed.txt r_min r_max [FPOLY env]   (seed in f8flip format; target 16 = K-1 generalised: TGT env)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
static int N,K,TGT; static int fpoly[9]; static unsigned char MUL[8][8],INV[8]; static unsigned char Tt[8][8][8];
static int gmul(int a,int b){int r=0;for(int i=0;i<3;i++) if(b>>i&1) r^=a<<i; for(int i=4;i>=3;i--) if(r>>i&1) r^=0xb<<(i-3); return r;}
static unsigned char A[64][8],B[64][8],G[64][8]; static unsigned char P[64][64]; static unsigned char Dm[8][64];
// echelon basis structure
typedef struct { unsigned char v[80][64]; int piv[80]; int r; int m; } Ech;
static int ech_add(Ech*E,const unsigned char*x){ unsigned char v[64]; memcpy(v,x,E->m);
  for(int q=0;q<E->r;q++){ int c=v[E->piv[q]]; if(c) for(int j=0;j<E->m;j++) v[j]^=MUL[c][E->v[q][j]]; }
  int p=-1; for(int j=0;j<E->m;j++) if(v[j]){p=j;break;} if(p<0) return 0;
  int iv=INV[v[p]]; for(int j=0;j<E->m;j++) v[j]=MUL[iv][v[j]];
  for(int q=0;q<E->r;q++){ int c=E->v[q][p]; if(c) for(int j=0;j<E->m;j++) E->v[q][j]^=MUL[c][v[j]]; }
  memcpy(E->v[E->r],v,E->m); E->piv[E->r]=p; E->r++; return 1; }
static int rankof(unsigned char (*rows)[8],int cnt){ Ech E; E.r=0; E.m=8; for(int i=0;i<cnt;i++){ unsigned char t[64]={0}; memcpy(t,rows[i],8); ech_add(&E,t);} return E.r; }
static unsigned long long nsub, nfeas, nsucc;
static char *OUTP;
// solve gammas for kept + added (alpha,beta), verify full tensor, dump
static int build(const int*isdrop,int na,unsigned char (*aA)[8],unsigned char (*aB)[8]){
  unsigned char a[64][8],b[64][8]; int k=0;
  for(int t=0;t<K;t++) if(!isdrop[t]){ memcpy(a[k],A[t],8); memcpy(b[k],B[t],8); k++; }
  for(int t=0;t<na;t++){ memcpy(a[k],aA[t],8); memcpy(b[k],aB[t],8); k++; }
  int M[64][80]; int m=N*N, cols=k+N;
  for(int i=0;i<N;i++) for(int j=0;j<N;j++){ int row=i*N+j; for(int t=0;t<k;t++) M[row][t]=MUL[a[t][i]][b[t][j]]; for(int q=0;q<N;q++) M[row][k+q]=Tt[i][j][q]; }
  int pc[80]; int r=0;
  for(int c=0;c<k && r<m;c++){ int p=-1; for(int i=r;i<m;i++) if(M[i][c]){p=i;break;} if(p<0) continue;
    for(int x=0;x<cols;x++){int t=M[r][x];M[r][x]=M[p][x];M[p][x]=t;}
    int iv=INV[M[r][c]]; for(int x=0;x<cols;x++) M[r][x]=MUL[iv][M[r][x]];
    for(int i=0;i<m;i++) if(i!=r&&M[i][c]){ int e=M[i][c]; for(int x=0;x<cols;x++) M[i][x]^=MUL[e][M[r][x]]; }
    pc[r]=c; r++; }
  for(int i=r;i<m;i++) for(int q=0;q<N;q++) if(M[i][k+q]) return 0;
  int g[64][8]; memset(g,0,sizeof g); for(int q=0;q<r;q++) for(int z=0;z<N;z++) g[pc[q]][z]=M[q][k+z];
  unsigned char T[8][8][8]; memset(T,0,sizeof T);
  for(int t=0;t<k;t++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) for(int z=0;z<N;z++) T[i][j][z]^=MUL[MUL[a[t][i]][b[t][j]]][g[t][z]];
  int ok=memcmp(T,Tt,sizeof T)==0;
  if(ok && OUTP){ 
    #pragma omp critical
    { char fn[512]; sprintf(fn,"%s_n%d_K%d.txt",OUTP,N,k); FILE*f=fopen(fn,"w");
      fprintf(f,"# rk1 n=%d K=%d verified=%d ; alpha beta gamma (F8 digits)\n",N,k,ok);
      for(int t=0;t<k;t++){ for(int i=0;i<N;i++) fprintf(f,"%d",a[t][i]); fprintf(f," "); for(int i=0;i<N;i++) fprintf(f,"%d",b[t][i]); fprintf(f," "); for(int i=0;i<N;i++) fprintf(f,"%d",g[t][i]); fprintf(f,"\n"); }
      fclose(f); } }
  return ok;
}
static int test_subset(const int*drop,int r,int verbose){
  int isdrop[64]={0}; for(int i=0;i<r;i++) isdrop[drop[i]]=1;
  Ech S; S.r=0; S.m=N*N; for(int t=0;t<K;t++) if(!isdrop[t]) ech_add(&S,P[t]);
  Ech W=S; for(int k=0;k<N;k++) ech_add(&W,Dm[k]);
  int need=W.r-S.r; int avail=TGT-S.r; // new rank-ones allowed
  if(need>avail) return 0; // dimension count kills it
  __atomic_add_fetch(&nfeas,1,__ATOMIC_RELAXED);
  // annihilator of W: H with sum_e H[e] w[e] = 0 for all w in W. W in RREF: free columns -> basis of W^perp
  int m=N*N; int ispiv[64]={0}; for(int q=0;q<W.r;q++) ispiv[W.piv[q]]=1;
  static __thread unsigned char H[64][64]; int nh=0;
  for(int f=0;f<m;f++){ if(ispiv[f]) continue; // H: H[f]=1, H[piv_q] = -W.v[q][f] (char 2: = W.v[q][f]); others 0
    memset(H[nh],0,64); H[nh][f]=1; for(int q=0;q<W.r;q++) H[nh][W.piv[q]]=W.v[q][f]; nh++; }
  // span of found rank-ones mod S: start from S
  Ech F=S; int target=W.r; int na=0; unsigned char addA[16][8], addB[16][8];
  int tot=1; for(int i=0;i<N;i++) tot*=8;
  for(int code=1;code<tot;code++){
    int al[8]; int x=code; for(int i=0;i<N;i++){al[i]=x&7;x>>=3;}
    int lead=0; for(int i=0;i<N;i++) if(al[i]){lead=al[i];break;} if(lead!=1) continue;
    // rows E_l[j] = sum_i al_i H_l[i*N+j]; incremental echelon over 8 unknowns
    Ech R; R.r=0; R.m=N;
    for(int l=0;l<nh && R.r<N;l++){ unsigned char row[64]={0};
      for(int i=0;i<N;i++) if(al[i]) for(int j=0;j<N;j++) row[j]^=MUL[al[i]][H[l][i*N+j]];
      ech_add(&R,row); }
    if(R.r>=N) continue;
    // kernel of R (RREF): free vars
    int isp[8]={0}; for(int q=0;q<R.r;q++) isp[R.piv[q]]=1;
    for(int f=0;f<N;f++){ if(isp[f]) continue; int be[8]={0}; be[f]=1; for(int q=0;q<R.r;q++) be[R.piv[q]]=R.v[q][f];
      unsigned char pr[64]; for(int i=0;i<N;i++) for(int j=0;j<N;j++) pr[i*N+j]=MUL[al[i]][be[j]];
      if(ech_add(&F,pr)){ for(int i=0;i<N;i++){addA[na][i]=al[i]; addB[na][i]=be[i];} na++;
        if(F.r==target){ int ok=build(isdrop,na,addA,addB); if(verbose){ printf("  SUCCESS drop {"); for(int i=0;i<r;i++) printf("%d ",drop[i]); printf("} -> %d-term algorithm verified=%d\n",K-r+na,ok);} return 1; } } }
  }
  return 0;
}
int main(int argc,char**argv){
  N=atoi(argv[1]); int rmin=atoi(argv[3]), rmax=atoi(argv[4]);
  for(int a=0;a<8;a++) for(int b=0;b<8;b++) MUL[a][b]=gmul(a,b);
  for(int a=1;a<8;a++) for(int b=1;b<8;b++) if(MUL[a][b]==1) INV[a]=b;
  char*fe=getenv("FPOLY"); char*p=fe; for(int i=0;i<N;i++) fpoly[i]=strtol(p,&p,10); fpoly[N]=1;
  int pw[16][8]; memset(pw,0,sizeof pw); pw[0][0]=1;
  for(int e=1;e<2*N-1;e++){ int lead=pw[e-1][N-1]; for(int k=N-1;k>0;k--) pw[e][k]=pw[e-1][k-1]; pw[e][0]=0; if(lead) for(int k=0;k<N;k++) pw[e][k]^=gmul(lead,fpoly[k]); }
  for(int i=0;i<N;i++) for(int j=0;j<N;j++) for(int k=0;k<N;k++) Tt[i][j][k]=pw[i+j][k];
  for(int k=0;k<N;k++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) Dm[k][i*N+j]=Tt[i][j][k];
  FILE*f=fopen(argv[2],"r"); char line[256]; K=0;
  while(fgets(line,sizeof line,f)){ if(line[0]=='#') continue; int s; unsigned a,b,c; if(sscanf(line,"%d %x %x %x",&s,&a,&b,&c)!=4) continue;
    for(int k=0;k<N;k++){ A[K][k]=((a>>k)&1)|(((a>>(8+k))&1)<<1)|(((a>>(16+k))&1)<<2); B[K][k]=((b>>k)&1)|(((b>>(8+k))&1)<<1)|(((b>>(16+k))&1)<<2);
      int cc=((c>>k)&1)|(((c>>(8+k))&1)<<1)|(((c>>(16+k))&1)<<2); G[K][k]=MUL[s][cc]; }
    K++; }
  fclose(f);
  OUTP=getenv("OUTP"); TGT=getenv("TGT")?atoi(getenv("TGT")):K-1;
  for(int t=0;t<K;t++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) P[t][i*N+j]=MUL[A[t][i]][B[t][j]];
  // sanity: seed valid?
  { unsigned char T[8][8][8]; memset(T,0,sizeof T); for(int t=0;t<K;t++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) for(int k=0;k<N;k++) T[i][j][k]^=MUL[P[t][i*N+j]][G[t][k]];
    printf("seed K=%d valid=%d target=%d\n",K,memcmp(T,Tt,sizeof T)==0,TGT); }
  // sanity: the no-drop test must report success at TGT=K (positive control) -> run with r=0 when rmin==0
  for(int r=rmin;r<=rmax;r++){
    // enumerate r-subsets
    int idx[64]; for(int i=0;i<r;i++) idx[i]=i;
    int (*subs)[16]=malloc(sizeof(int[16])*200000); long ns=0;
    while(1){ memcpy(subs[ns++],idx,sizeof(int)*r);
      int i=r-1; while(i>=0 && idx[i]==K-r+i) i--; if(i<0) break; idx[i]++; for(int j=i+1;j<r;j++) idx[j]=idx[j-1]+1; if(r==0) break; }
    if(r==0) ns=1;
    nfeas=0; unsigned long long succ=0;
    #pragma omp parallel for schedule(dynamic,1) reduction(+:succ)
    for(long s=0;s<ns;s++){ succ+=test_subset(subs[s],r,1); }
    printf("r=%d: subsets %ld, dimension-feasible %llu, rank-one completions found %llu\n",r,ns,nfeas,succ); fflush(stdout);
    free(subs);
  }
  return 0;
}
