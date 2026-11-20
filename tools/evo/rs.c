// rs.c — EXACT "all-r" neighbourhood test for F_8-bilinear multiplication algorithms in F_{8^n}.
// Lemma (evo40 gf24-rk1): for a valid K-term seed with product span S (D subset S), every (K-1)-term algorithm
// found by rk1 (any drop set R that is tight, rank Gamma_R = r-1) has all its rank-ones in W = D + S_J subset S.
// Slack drop sets (rank Gamma_R <= r-2) give W of dim <= TGT-1 and are never completed by rk1 (mu_8(8) >= 16).
// Hence rk1 over ALL r and ALL drop sets == "does R(S) (all rank-ones inside S) contain TGT independent elements
// whose span contains D".  This tool enumerates R(S) exactly (alpha over P^{n-1}(F_8), beta = kernel of the S^perp
// system, all projective kernel points) and then searches all subspaces U of S/D spanned by images of R(S) of dim
// TGT-n (DFS, closure) -> exact yes/no and graded fitness (max closure rank).  Successes are rebuilt and verified.
// usage: rs n seed.txt [TGT env, default dimS-1] [FPOLY env] [OUTP env] [QUIET env]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
static int N,K,M,TGT; static int fpoly[9]; static unsigned char MUL[8][8],INV[8]; static unsigned char Tt[8][8][8];
static int gmul(int a,int b){int r=0;for(int i=0;i<3;i++) if(b>>i&1) r^=a<<i; for(int i=4;i>=3;i--) if(r>>i&1) r^=0xb<<(i-3); return r;}
static unsigned char A[128][8],B[128][8],G[128][8]; static unsigned char P[128][64]; static unsigned char Dm[8][64];
typedef struct { unsigned char v[72][64]; int piv[72]; int r; int m; } Ech;
static int ech_add(Ech*E,const unsigned char*x){ unsigned char v[64]; memcpy(v,x,E->m);
  for(int q=0;q<E->r;q++){ int c=v[E->piv[q]]; if(c) for(int j=0;j<E->m;j++) v[j]^=MUL[c][E->v[q][j]]; }
  int p=-1; for(int j=0;j<E->m;j++) if(v[j]){p=j;break;} if(p<0) return 0;
  int iv=INV[v[p]]; for(int j=0;j<E->m;j++) v[j]=MUL[iv][v[j]];
  for(int q=0;q<E->r;q++){ int c=E->v[q][p]; if(c) for(int j=0;j<E->m;j++) E->v[q][j]^=MUL[c][v[j]]; }
  memcpy(E->v[E->r],v,E->m); E->piv[E->r]=p; E->r++; return 1; }
static void ech_red(const Ech*E,unsigned char*v){ for(int q=0;q<E->r;q++){ int c=v[E->piv[q]]; if(c) for(int j=0;j<E->m;j++) v[j]^=MUL[c][E->v[q][j]]; } }
#define RMAX 20000
static unsigned char RA[RMAX][8],RB[RMAX][8],RV[RMAX][64],RC[RMAX][16]; static int NR=0, ROVF=0;
static Ech ED,EQ,ES; static int QD;
static int build(int k,unsigned char (*a)[8],unsigned char (*b)[8],const char*tag){
  static int M2[64][160]; int m=N*N, cols=k+N;
  for(int i=0;i<N;i++) for(int j=0;j<N;j++){ int row=i*N+j; for(int t=0;t<k;t++) M2[row][t]=MUL[a[t][i]][b[t][j]]; for(int q=0;q<N;q++) M2[row][k+q]=Tt[i][j][q]; }
  int pc[160]; int r=0;
  for(int c=0;c<k && r<m;c++){ int p=-1; for(int i=r;i<m;i++) if(M2[i][c]){p=i;break;} if(p<0) continue;
    for(int x=0;x<cols;x++){int t=M2[r][x];M2[r][x]=M2[p][x];M2[p][x]=t;}
    int iv=INV[M2[r][c]]; for(int x=0;x<cols;x++) M2[r][x]=MUL[iv][M2[r][x]];
    for(int i=0;i<m;i++) if(i!=r&&M2[i][c]){ int e=M2[i][c]; for(int x=0;x<cols;x++) M2[i][x]^=MUL[e][M2[r][x]]; }
    pc[r]=c; r++; }
  for(int i=r;i<m;i++) for(int q=0;q<N;q++) if(M2[i][k+q]) return 0;
  static int g[160][8]; memset(g,0,sizeof g); for(int q=0;q<r;q++) for(int z=0;z<N;z++) g[pc[q]][z]=M2[q][k+z];
  unsigned char T[8][8][8]; memset(T,0,sizeof T);
  for(int t=0;t<k;t++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) for(int z=0;z<N;z++) T[i][j][z]^=MUL[MUL[a[t][i]][b[t][j]]][g[t][z]];
  int ok=memcmp(T,Tt,sizeof T)==0; int used=0; for(int t=0;t<k;t++){int nz=0; for(int z=0;z<N;z++) nz|=g[t][z]; used+=nz!=0;}
  char*op=getenv("OUTP");
  if(ok && op){ char fn[512]; sprintf(fn,"%s_%s_n%d_K%d.txt",op,tag,N,used); FILE*f=fopen(fn,"w");
    fprintf(f,"# rs n=%d K=%d verified=%d ; alpha beta gamma (F8 digits)\n",N,used,ok);
    for(int t=0;t<k;t++){ int nz=0; for(int z=0;z<N;z++) nz|=g[t][z]; if(!nz) continue; for(int i=0;i<N;i++) fprintf(f,"%d",a[t][i]); fprintf(f," "); for(int i=0;i<N;i++) fprintf(f,"%d",b[t][i]); fprintf(f," "); for(int i=0;i<N;i++) fprintf(f,"%d",g[t][i]); fprintf(f,"\n"); }
    fclose(f); }
  return ok?used:0;
}
// DFS over subspaces U of S/D spanned by images of R(S)
static int DEP; static long long nodes, nsucc; static int bestcl=0; static long long nbest=0; static int chosen[16];
static void closure_check(Ech*U){
  // closure: all rank-ones whose image lies in U
  Ech V; V.r=0; V.m=M; int idx[RMAX/4]; int ni=0;
  for(int t=0;t<NR;t++){ unsigned char c[64]; memset(c,0,64); memcpy(c,RC[t],QD); ech_red(U,c); int z=1; for(int j=0;j<QD;j++) if(c[j]){z=0;break;} if(!z) continue;
    if(ech_add(&V,RV[t])){ if(ni<RMAX/4) idx[ni++]=t; } }
  if(V.r>bestcl){bestcl=V.r; nbest=0;} if(V.r==bestcl) nbest++;
  if(V.r>=TGT){ nsucc++; if(nsucc<=3){ unsigned char a[160][8],b[160][8]; for(int i=0;i<ni;i++){memcpy(a[i],RA[idx[i]],8);memcpy(b[i],RB[idx[i]],8);}
      char tag[16]; sprintf(tag,"s%lld",nsucc); int u=build(ni,a,b,tag); printf("  SUCCESS closure rank %d -> rebuilt %d-term algorithm verified=%d\n",V.r,u,u>0); } }
}
static void dfs(Ech*U,int start,int depth){
  nodes++;
  if(depth==DEP){ closure_check(U); return; }
  for(int t=start;t<NR;t++){ if(NR-t < DEP-depth) break; Ech U2=*U; unsigned char c[64]; memset(c,0,64); memcpy(c,RC[t],QD);
    if(!ech_add(&U2,c)) continue; chosen[depth]=t; dfs(&U2,t+1,depth+1); }
}
int main(int argc,char**argv){
  N=atoi(argv[1]); M=N*N;
  for(int a=0;a<8;a++) for(int b=0;b<8;b++) MUL[a][b]=gmul(a,b);
  for(int a=1;a<8;a++) for(int b=1;b<8;b++) if(MUL[a][b]==1) INV[a]=b;
  char*fe=getenv("FPOLY"); char*p=fe; for(int i=0;i<N;i++) fpoly[i]=strtol(p,&p,10); fpoly[N]=1;
  int pw[16][8]; memset(pw,0,sizeof pw); pw[0][0]=1;
  for(int e=1;e<2*N-1;e++){ int lead=pw[e-1][N-1]; for(int k=N-1;k>0;k--) pw[e][k]=pw[e-1][k-1]; pw[e][0]=0; if(lead) for(int k=0;k<N;k++) pw[e][k]^=gmul(lead,fpoly[k]); }
  for(int i=0;i<N;i++) for(int j=0;j<N;j++) for(int k=0;k<N;k++) Tt[i][j][k]=pw[i+j][k];
  for(int k=0;k<N;k++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) Dm[k][i*N+j]=Tt[i][j][k];
  FILE*f=fopen(argv[2],"r"); char line[512]; K=0;
  while(fgets(line,sizeof line,f)){ if(line[0]=='#') continue;
    int s; unsigned a,b,c; char sa[64],sb[64],sc[64];
    if(sscanf(line,"%d %x %x %x",&s,&a,&b,&c)==4 && strlen(strtok(strdup(line)," "))<3 && strchr(line,' ')){
      // f8flip format (s packed packed packed)
      for(int k=0;k<N;k++){ A[K][k]=((a>>k)&1)|(((a>>(8+k))&1)<<1)|(((a>>(16+k))&1)<<2); B[K][k]=((b>>k)&1)|(((b>>(8+k))&1)<<1)|(((b>>(16+k))&1)<<2);
        int cc=((c>>k)&1)|(((c>>(8+k))&1)<<1)|(((c>>(16+k))&1)<<2); G[K][k]=MUL[s][cc]; }
      K++; continue; }
    if(sscanf(line,"%63s %63s %63s",sa,sb,sc)==3 && (int)strlen(sa)==N){ for(int k=0;k<N;k++){A[K][k]=sa[k]-'0';B[K][k]=sb[k]-'0';G[K][k]=sc[k]-'0';} K++; }
  }
  fclose(f);
  for(int t=0;t<K;t++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) P[t][i*N+j]=MUL[A[t][i]][B[t][j]];
  { unsigned char T[8][8][8]; memset(T,0,sizeof T); for(int t=0;t<K;t++) for(int i=0;i<N;i++) for(int j=0;j<N;j++) for(int k=0;k<N;k++) T[i][j][k]^=MUL[P[t][i*N+j]][G[t][k]];
    printf("seed %s n=%d K=%d valid=%d\n",argv[2],N,K,memcmp(T,Tt,sizeof T)==0); }
  ES.r=0; ES.m=M; for(int t=0;t<K;t++) ech_add(&ES,P[t]);
  ED.r=0; ED.m=M; for(int k=0;k<N;k++) ech_add(&ED,Dm[k]);
  { Ech X=ES; int inc=1; for(int k=0;k<N;k++) if(ech_add(&X,Dm[k])) inc=0; printf("dimS=%d D in S=%d\n",ES.r,inc); if(!inc) return 1; }
  TGT=getenv("TGT")?atoi(getenv("TGT")):ES.r-1;
  // quotient echelon S/D
  EQ.r=0; EQ.m=M; for(int t=0;t<K;t++){ unsigned char v[64]; memcpy(v,P[t],M); ech_red(&ED,v); ech_add(&EQ,v); }
  QD=EQ.r; // = dimS - n
  // annihilator H of S
  int ispiv[64]={0}; for(int q=0;q<ES.r;q++) ispiv[ES.piv[q]]=1;
  static unsigned char H[64][64]; int nh=0;
  for(int fcol=0;fcol<M;fcol++){ if(ispiv[fcol]) continue; memset(H[nh],0,64); H[nh][fcol]=1; for(int q=0;q<ES.r;q++) H[nh][ES.piv[q]]=ES.v[q][fcol]; nh++; }
  int tot=1; for(int i=0;i<N;i++) tot*=8;
  #pragma omp parallel for schedule(dynamic,4096)
  for(int code=1;code<tot;code++){
    int al[8]; int x=code; for(int i=0;i<N;i++){al[i]=x&7;x>>=3;}
    int lead=0; for(int i=0;i<N;i++) if(al[i]){lead=al[i];break;} if(lead!=1) continue;
    Ech R; R.r=0; R.m=N;
    for(int l=0;l<nh && R.r<N;l++){ unsigned char row[64]={0};
      for(int i=0;i<N;i++) if(al[i]) for(int j=0;j<N;j++) row[j]^=MUL[al[i]][H[l][i*N+j]];
      ech_add(&R,row); }
    if(R.r>=N) continue;
    int fr[8],nf=0; int isp[8]={0}; for(int q=0;q<R.r;q++) isp[R.piv[q]]=1; for(int j=0;j<N;j++) if(!isp[j]) fr[nf++]=j;
    unsigned char kb[8][8]; for(int u=0;u<nf;u++){ memset(kb[u],0,8); kb[u][fr[u]]=1; for(int q=0;q<R.r;q++) kb[u][R.piv[q]]=R.v[q][fr[u]]; }
    int kt=1; for(int u=0;u<nf;u++) kt*=8;
    for(int cc=1;cc<kt;cc++){ int co[8]; int y=cc; for(int u=0;u<nf;u++){co[u]=y&7;y>>=3;}
      int ld=0; for(int u=nf-1;u>=0;u--) if(co[u]){ld=co[u];break;} if(ld!=1) continue;
      unsigned char be[8]={0}; for(int u=0;u<nf;u++) if(co[u]) for(int j=0;j<N;j++) be[j]^=MUL[co[u]][kb[u][j]];
      int lb=0; for(int j=0;j<N;j++) if(be[j]){lb=be[j];break;} int ib=INV[lb]; for(int j=0;j<N;j++) be[j]=MUL[ib][be[j]];
      int slot;
      #pragma omp atomic capture
      slot=NR++;
      if(slot>=RMAX){ ROVF=1; continue; }
      memcpy(RA[slot],al,0); for(int i=0;i<N;i++){RA[slot][i]=al[i]; RB[slot][i]=be[i];}
      for(int i=0;i<N;i++) for(int j=0;j<N;j++) RV[slot][i*N+j]=MUL[al[i]][be[j]];
    }
  }
  if(NR>RMAX){ printf("R(S) overflow (%d > %d)\n",NR,RMAX); NR=RMAX; }
  // sort for determinism
  for(int t=0;t<NR;t++){ unsigned char v[64]; memcpy(v,RV[t],M); ech_red(&ED,v); memset(RC[t],0,16); for(int q=0;q<QD;q++) RC[t][q]=v[EQ.piv[q]]; }
  // count seed terms present
  printf("|R(S)| = %d rank-ones (projective) in S; dim S/D = %d; target %d (need U of dim %d)\n",NR,QD,TGT,TGT-N);
  { Ech X; X.r=0; X.m=M; for(int t=0;t<NR;t++) ech_add(&X,RV[t]); printf("rank of R(S) = %d\n",X.r); }
  if(getenv("DUMPR")){ FILE*g=fopen(getenv("DUMPR"),"w"); for(int t=0;t<NR;t++){ for(int i=0;i<N;i++) fprintf(g,"%d",RA[t][i]); fprintf(g," "); for(int i=0;i<N;i++) fprintf(g,"%d",RB[t][i]); fprintf(g,"\n"); } fclose(g); }
  DEP=TGT-N; if(DEP>QD){ printf("target too big\n"); return 0; }
  double comb=1; for(int i=0;i<DEP;i++) comb=comb*(NR-i)/(i+1);
  printf("DFS bound C(%d,%d)=%.3g\n",NR,DEP,comb); fflush(stdout);
  if(comb>3e9){ printf("too many, skipped\n"); return 0; }
  Ech U; U.r=0; U.m=QD; dfs(&U,0,0);
  printf("RESULT %s: |R|=%d nodes=%lld successes=%lld best closure rank %d (target %d, x%lld)\n",argv[2],NR,nodes,nsucc,bestcl,TGT,nbest);
  return 0;
}
