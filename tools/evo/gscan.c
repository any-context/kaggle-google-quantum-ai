// Bitsliced classical value simulation of a kmx DQI circuit on W*64 valid shots (verifier distribution).
// Phases ignored (CZ/CCZ/Z/S/T/NEG). HMR/R zero the qubit; HMR outcome bit = random.
// Output (stdout): per qubit, intervals where the wire is CONSTANT over all shots: "Z k a b" (all 0) / "O k a b" (all 1),
// meaning the value after executing every line a..b is that constant.  stderr: final check + Toffoli-like per shot.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifndef W
#define W 16
#endif
#define NQ 1024
#define NB 200000
typedef uint64_t V[W];
static V q[NQ], b[NB], cs[64]; static int sp=0;
static int st[NQ]; static long zs[NQ];
static int sreg[70][12], ereg[4095][12], scount[70], ecount[4095];
static uint64_t rs=0x9E3779B97F4A7C15ULL;
static uint64_t rnd(void){rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs;}
static int qi(const char*s){return atoi(s+1);}
static int status(V v){int z=1,o=1; for(int i=0;i<W;i++){ if(v[i]) z=0; if(~v[i]) o=0;} return z?0:(o?1:2);}
static long ln=0;
static void upd(int k){ (void)k; }

static uint64_t hv(const uint64_t*v){ uint64_t h=0x12345; for(int i=0;i<W;i++){ h^=v[i]+0x9E3779B97F4A7C15ULL+(h<<6)+(h>>2); h*=0xff51afd7ed558ccdULL; } return h; }
static int iszero(const uint64_t*v){ for(int i=0;i<W;i++) if(v[i]) return 0; return 1; }
static int eqv(const uint64_t*a,const uint64_t*b){ return memcmp(a,b,sizeof(V))==0; }
static int pc(const uint64_t*v){ int c=0; for(int i=0;i<W;i++) c+=__builtin_popcountll(v[i]); return c; }
// test whether target vector p (already masked by m) equals m&w, m&~w, or m&(w1^w2) (w over all live qubits)
static int NQL=890;
static void probe(const char*tag,long line,const uint64_t*p,const uint64_t*m,int*ops,int nops){
  int pcp=pc(p), pcm=pc(m);
  if(pcm==0){ printf("%ld %s NEVER\n",line,tag); return; }
  if(pcp==0){ printf("%ld %s ZERO m=%d\n",line,tag,pcm); return; }
  if(eqv(p,m)){ printf("%ld %s ONE m=%d\n",line,tag,pcm); return; }
  V t,u; uint64_t hp=hv(p);
  static uint64_t HW[NQ], HN[NQ];
  for(int k=0;k<NQL;k++){ for(int i=0;i<W;i++){ t[i]=m[i]&q[k][i]; u[i]=m[i]&~q[k][i]; } HW[k]=hv(t); HN[k]=hv(u); }
  for(int k=0;k<NQL;k++){
    if(HW[k]==hp){ for(int i=0;i<W;i++) t[i]=m[i]&q[k][i]; if(eqv(t,p)){ int isop=0; for(int j=0;j<nops;j++) if(ops[j]==k) isop=1; printf("%ld %s EQW %d op%d p=%d m=%d\n",line,tag,k,isop,pcp,pcm); return; } }
    if(HN[k]==hp){ for(int i=0;i<W;i++) t[i]=m[i]&~q[k][i]; if(eqv(t,p)){ printf("%ld %s EQNW %d p=%d m=%d\n",line,tag,k,pcp,pcm); return; } }
  }
  // pairs: p == m&(w1^w2): use hash of m&(p^w1)... compute p^ (m&w1) then compare with HW
  // build small open hash of HW
  static int tab[4096]; static uint64_t tk[4096];
  for(int i=0;i<4096;i++) tab[i]=-1;
  for(int k=0;k<NQL;k++){ int s=(int)(HW[k]&4095); while(tab[s]>=0 && tk[s]!=HW[k]) s=(s+1)&4095; if(tab[s]<0){ tab[s]=k; tk[s]=HW[k]; } }
  for(int k=0;k<NQL;k++){
    for(int i=0;i<W;i++) t[i]=p[i]^(m[i]&q[k][i]);
    uint64_t h=hv(t); int s=(int)(h&4095);
    while(tab[s]>=0){ if(tk[s]==h){ int j=tab[s]; for(int i=0;i<W;i++) u[i]=m[i]&q[j][i]; if(eqv(u,t) && j!=k){ printf("%ld %s EQX %d %d p=%d m=%d\n",line,tag,k,j,pcp,pcm); return; } break; } s=(s+1)&4095; }
  }
}
static long S0[W*64][70]; static long M0[W*64][4095];
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); FILE*fi=fopen(argv[2],"r");
  int NS=W*64; for(int s=0;s<NS;s++){ for(int i=0;i<70;i++) fscanf(fi,"%ld",&S0[s][i]); for(int j=0;j<4095;j++) fscanf(fi,"%ld",&M0[s][j]); int ph; fscanf(fi,"%d",&ph);} fclose(fi);
  for(int i=0;i<W;i++) cs[0][i]=~0ULL;
  for(int k=0;k<NQ;k++){st[k]=0; zs[k]=0;}
  char line[512]; int loaded=0; double tof=0; int nq=890;
  int curq[64], curb[64], ncq=0, ncb=0; (void)curb;
  // register parse: APPEND_TO_REGISTER x rR, then REGISTER rR "name"
  static int rl[5000][12]; static int rn[5000]; static int rq[5000];
  while(fgets(line,sizeof line,f)){
    ln++;
    char*tok[8]; int nt=0; char*p=strtok(line," \n");
    while(p&&nt<8){tok[nt++]=p;p=strtok(NULL," \n");}
    if(!nt) continue;
    char*op=tok[0];
    if(!strcmp(op,"APPEND_TO_REGISTER")){ int r=qi(tok[2]); rl[r][rn[r]++]=qi(tok[1]); rq[r]=(tok[1][0]=='q'); if(tok[1][0]=='q' && qi(tok[1])+1>nq) nq=qi(tok[1])+1; continue; }
    if(!strcmp(op,"REGISTER")){ int r=qi(tok[1]); char*nm=tok[2]+1; int idx=atoi(nm+1);
      if(nm[0]=='S'){ for(int j=0;j<12;j++) sreg[idx][j]=rl[r][j]; scount[idx]=rn[r]; } else { for(int j=0;j<12;j++) ereg[idx][j]=rl[r][j]; ecount[idx]=rn[r]; } continue; }
    if(!strcmp(op,"INFO_TAG")) continue;
    if(!loaded){ loaded=1;
      for(int s=0;s<NS;s++){ int w=s/64; uint64_t bit=1ULL<<(s%64);
        for(int i=0;i<70;i++) for(int j=0;j<12;j++) if((S0[s][i]>>j)&1) q[sreg[i][j]][w]|=bit;
        for(int i=0;i<4095;i++) for(int j=0;j<12;j++) if((M0[s][i]>>j)&1) b[ereg[i][j]][w]|=bit; }
      long save=ln; ln=ln; for(int k=0;k<nq;k++) upd(k); ln=save; fprintf(stderr,"loaded at line %ld nq %d\n",ln,nq);
    }
    V m; memcpy(m,cs[sp],sizeof m);
    if(nt>=3 && !strcmp(tok[nt-2],"if")){ int c=qi(tok[nt-1]); for(int i=0;i<W;i++) m[i]&=b[c][i]; nt-=2; }
    if(!strcmp(op,"PUSH_CONDITION")){ sp++; memcpy(cs[sp],m,sizeof m); continue;}
    if(!strcmp(op,"POP_CONDITION")){ sp--; continue;}
    int Q[3],nqo=0; for(int j=1;j<nt;j++) if(tok[j][0]=='q') Q[nqo++]=qi(tok[j]);
    if(!strcmp(op,"CX")){ for(int i=0;i<W;i++) q[Q[1]][i]^=m[i]&q[Q[0]][i]; upd(Q[1]); }
    else if(!strcmp(op,"X")){ for(int i=0;i<W;i++) q[Q[0]][i]^=m[i]; upd(Q[0]); }
    else if(!strcmp(op,"SWAP")){ for(int i=0;i<W;i++){ uint64_t d=m[i]&(q[Q[0]][i]^q[Q[1]][i]); q[Q[0]][i]^=d; q[Q[1]][i]^=d;} upd(Q[0]); upd(Q[1]); }
    else if(!strcmp(op,"CSWAP")){ { V p; for(int i=0;i<W;i++) p[i]=m[i]&q[Q[0]][i]&(q[Q[1]][i]^q[Q[2]][i]); probe("CSWAP",ln,p,m,Q,3); V a; for(int i=0;i<W;i++) a[i]=m[i]&(q[Q[1]][i]^q[Q[2]][i]); if(eqv(a,p) && !iszero(p)) printf("%ld CSWAP ALWAYS\n",ln); } for(int i=0;i<W;i++){ uint64_t d=m[i]&q[Q[0]][i]&(q[Q[1]][i]^q[Q[2]][i]); q[Q[1]][i]^=d; q[Q[2]][i]^=d; tof+=__builtin_popcountll(m[i]);} upd(Q[1]); upd(Q[2]); }
    else if(!strcmp(op,"CCX")){ { V p; for(int i=0;i<W;i++) p[i]=m[i]&q[Q[0]][i]&q[Q[1]][i]; probe("CCX",ln,p,m,Q,3); } for(int i=0;i<W;i++){ q[Q[2]][i]^=m[i]&q[Q[0]][i]&q[Q[1]][i]; tof+=__builtin_popcountll(m[i]);} upd(Q[2]); }
    else if(!strcmp(op,"CCZ")){ { V p; for(int i=0;i<W;i++) p[i]=m[i]&q[Q[0]][i]&q[Q[1]][i]&q[Q[2]][i]; if(iszero(p)) printf("%ld CCZ ZERO m=%d\n",ln,pc(m)); else { V p2; int hit=0; for(int a=0;a<3&&!hit;a++){ int x=Q[a],y=Q[(a+1)%3],z=Q[(a+2)%3]; for(int i=0;i<W;i++) p2[i]=m[i]&q[x][i]&q[y][i]; if(eqv(p2,p)){ printf("%ld CCZ CZ %d %d (drop %d)\n",ln,x,y,z); hit=1; } } } } for(int i=0;i<W;i++) tof+=__builtin_popcountll(m[i]); }
    else if(!strcmp(op,"R")){ for(int i=0;i<W;i++) q[Q[0]][i]&=~m[i]; upd(Q[0]); }
    else if(!strcmp(op,"HMR")){ int c=qi(tok[2]); for(int i=0;i<W;i++){ q[Q[0]][i]&=~m[i]; b[c][i]=(b[c][i]&~m[i])|(rnd()&m[i]);} upd(Q[0]); }
    else if(!strcmp(op,"BIT_STORE0")){ int c=qi(tok[1]); for(int i=0;i<W;i++) b[c][i]&=~m[i]; }
    else if(!strcmp(op,"BIT_STORE1")){ int c=qi(tok[1]); for(int i=0;i<W;i++) b[c][i]|=m[i]; }
    else if(!strcmp(op,"BIT_INVERT")){ int c=qi(tok[1]); for(int i=0;i<W;i++) b[c][i]^=m[i]; }
    else if(!strcmp(op,"CZ")||!strcmp(op,"Z")||!strcmp(op,"NEG")||!strcmp(op,"S")||!strcmp(op,"T")){}
    else { fprintf(stderr,"unknown op %s line %ld\n",op,ln); return 1; }
  }
  ln++;
  // final check
  int bad=0; for(int s=0;s<NS;s++){ int w=s/64; uint64_t bit=1ULL<<(s%64); int ok=1;
    for(int i=0;i<70;i++) for(int j=0;j<12;j++){ int v=(q[sreg[i][j]][w]&bit)!=0; if(v!=((S0[s][i]>>j)&1)) ok=0; }
    for(int k=840;k<nq;k++) if(q[k][w]&bit) ok=0;
    if(!ok) bad++; }
  fprintf(stderr,"lines %ld shots %d value-fail %d mean toffoli-like %.2f\n",ln-1,NS,bad,tof/NS);
}
