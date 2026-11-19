// trace2b + 1024-bit random linear code per value (XOR-linear in the atom set). At each segment start S (from unt.txt:
// "S E n k1..kn" = wires untouched over [S,E]) do GF(2) elimination on the codes of those wires + ONE with identity
// augmentation; wires in the support of a left-kernel vector are XOR-combinations of the others (+1): releasable for free.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define NQ 1024
#define NB 100000
#define CW 16
typedef struct {uint64_t x,y;} H;
typedef struct {H h; uint64_t c[CW];} V;
static V q[NQ], b[NB], cst[256]; static int sp=0;
static long lt[NQ];
static uint64_t sm(uint64_t z){z+=0x9E3779B97F4A7C15ULL; z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31);}
static uint64_t ctr=1;
static void expand(V*v){ for(int i=0;i<CW;i++) v->c[i]=sm(v->h.x + sm(v->h.y + i*0x1234567ULL) + i*0xABCDEF123ULL); }
static V fresh(void){V v; v.h.x=sm(ctr*2+0x1234567ULL); v.h.y=sm(ctr*2+1+0x7654321ULL^0xABCDEFULL); ctr++; expand(&v); return v;}
static V ONE; static V Z0;
static int isz(V a){return !a.h.x&&!a.h.y;} static int eq(V a,V c){return a.h.x==c.h.x&&a.h.y==c.h.y;}
static V X(V a,V c){V r; r.h.x=a.h.x^c.h.x; r.h.y=a.h.y^c.h.y; for(int i=0;i<CW;i++) r.c[i]=a.c[i]^c.c[i]; return r;}
static V AND(V a,V c){ if(isz(a)||isz(c)) return Z0; if(eq(a,ONE)) return c; if(eq(c,ONE)) return a; if(eq(a,c)) return a;
  if(a.h.x>c.h.x||(a.h.x==c.h.x&&a.h.y>c.h.y)){V t=a;a=c;c=t;}
  V r; r.h.x=sm(a.h.x*0x9E3779B97F4A7C15ULL ^ sm(c.h.x+0x51ULL) ^ sm(a.h.y+3)); r.h.y=sm(c.h.y*0xC2B2AE3D27D4EB4FULL ^ sm(a.h.y+0x77ULL) ^ sm(c.h.x+5)); expand(&r); return r; }
static int qi(const char*s){return atoi(s+1);}
#define MAXS 4000
static long SL[MAXS], EL[MAXS]; static int SN[MAXS]; static int *SW[MAXS]; static int nseg=0;
#define RW (CW+16)   /* 1024 code bits + up to 1024 identity bits */
static uint64_t rows[1024][RW];
static void elim(int si, const char*tag){
  int n=890; long S=SL[si];
  for(int i=0;i<=n;i++){ V*v = (i<n)? &q[i] : &ONE; memset(rows[i],0,sizeof rows[i]); memcpy(rows[i],v->c,CW*8); rows[i][CW+i/64] |= 1ULL<<(i%64); }
  int m=n+1; uint64_t rel[16]; memset(rel,0,sizeof rel); int rank=0;
  // elimination over the code part (bits 0..1023)
  int piv_row[1024]; for(int i=0;i<1024;i++) piv_row[i]=-1;
  for(int i=0;i<m;i++){
    for(;;){
      int p=-1; for(int w=CW-1;w>=0 && p<0;w--) if(rows[i][w]) { p=w*64+63-__builtin_clzll(rows[i][w]); }
      if(p<0){ for(int w=0;w<16;w++) rel[w]|=rows[i][CW+w]; break; }
      if(piv_row[p]<0){ piv_row[p]=i; rank++; break; }
      int j=piv_row[p]; for(int w=0;w<RW;w++) rows[i][w]^=rows[j][w];
    }
  }
  int cnt=0; for(int i=0;i<n;i++) if((rel[i/64]>>(i%64))&1) cnt++;
  printf("%s %ld %ld rank %d releasable %d :",tag,S,EL[si],rank,cnt);
  for(int i=0;i<n;i++) if((rel[i/64]>>(i%64))&1) printf(" q%d",i);
  printf("\n");
}
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r");
  { FILE*g=fopen(argv[2],"r"); long a,e; int n; while(fscanf(g,"%ld %ld %d",&a,&e,&n)==3){SL[nseg]=a;EL[nseg]=e;SN[nseg]=n;SW[nseg]=malloc(n*sizeof(int)); for(int i=0;i<n;i++) fscanf(g,"%d",&SW[nseg][i]); nseg++;} fclose(g);} int si=0, ei=0;
  memset(&Z0,0,sizeof Z0); ONE=fresh(); cst[0]=ONE;
  char line[512]; long ln=0;
  while(fgets(line,sizeof line,f)){
    ln++;
    while(si<nseg && SL[si]==ln){ elim(si,"RELS"); si++; }
    while(ei<nseg && EL[ei]+1==ln){ elim(ei,"RELE"); ei++; }
    char*tok[8]; int nt=0; char*p=strtok(line," \n");
    while(p&&nt<8){tok[nt++]=p;p=strtok(NULL," \n");}
    if(!nt) continue;
    V m=cst[sp];
    if(nt>=3 && !strcmp(tok[nt-2],"if")){ m=AND(m,b[qi(tok[nt-1])]); nt-=2; }
    char*op=tok[0];
    if(!strcmp(op,"PUSH_CONDITION")){ cst[++sp]=m; continue;}
    if(!strcmp(op,"POP_CONDITION")){ sp--; continue;}
    if(!strcmp(op,"REGISTER")||!strcmp(op,"INFO_TAG")) continue;
    int Q[3],nqo=0; for(int j=1;j<nt;j++) if(tok[j][0]=='q') Q[nqo++]=qi(tok[j]);
    if(!strcmp(op,"APPEND_TO_REGISTER")){ if(tok[1][0]=='q') q[Q[0]]=fresh(); else b[qi(tok[1])]=fresh(); }
    else if(!strcmp(op,"CX")){ q[Q[1]]=X(q[Q[1]],AND(m,q[Q[0]])); }
    else if(!strcmp(op,"X")){ q[Q[0]]=X(q[Q[0]],m); }
    else if(!strcmp(op,"SWAP")){ V d=AND(m,X(q[Q[0]],q[Q[1]])); q[Q[0]]=X(q[Q[0]],d); q[Q[1]]=X(q[Q[1]],d); }
    else if(!strcmp(op,"CSWAP")){ V d=AND(m,AND(q[Q[0]],X(q[Q[1]],q[Q[2]]))); q[Q[1]]=X(q[Q[1]],d); q[Q[2]]=X(q[Q[2]],d); }
    else if(!strcmp(op,"R")){ q[Q[0]]=X(q[Q[0]],AND(m,q[Q[0]])); }
    else if(!strcmp(op,"HMR")){ int c=qi(tok[2]); q[Q[0]]=X(q[Q[0]],AND(m,q[Q[0]])); b[c]=X(b[c],AND(m,X(b[c],fresh()))); }
    else if(!strcmp(op,"BIT_STORE0")){ int c=qi(tok[1]); b[c]=X(b[c],AND(m,b[c])); }
    else if(!strcmp(op,"BIT_STORE1")){ int c=qi(tok[1]); b[c]=X(b[c],AND(m,X(b[c],ONE))); }
    else if(!strcmp(op,"BIT_INVERT")){ int c=qi(tok[1]); b[c]=X(b[c],m); }
    else if(!strcmp(op,"CCX")){ V pr=AND(m,AND(q[Q[0]],q[Q[1]])); q[Q[2]]=X(q[Q[2]],pr); }
    else if(!strcmp(op,"CZ")||!strcmp(op,"Z")||!strcmp(op,"CCZ")||!strcmp(op,"NEG")||!strcmp(op,"S")||!strcmp(op,"T")){}
    else { fprintf(stderr,"unknown op %s line %ld\n",op,ln); return 1; }
    for(int j=0;j<nqo;j++) lt[Q[j]]=ln;
  }
  fprintf(stderr,"lines %ld atoms %llu\n",ln,(unsigned long long)ctr);
}
