// Symbolic write-trace with hash-consed expressions (no input sampling).
// Every qubit/bit holds an XOR-set of atoms, represented by a 128-bit linear hash (XOR of atom keys).
// Atoms: register inputs, measurement outcomes, the constant ONE, and AND(x,y) of two canonical hashes.
// Equal hash => equal expression (up to 2^-128 collisions); hash==0 => value proven identically 0.
// Sound (never claims zero/equality falsely, modulo collision), incomplete (AND is not distributed).
// Output: spans file "S wire start end" (untouched, hash 0 throughout), and stdout per CCX:
//   "P line a b t hlo hhi sp"  (hash of the XOR-ed product m&a&b; 0 0 if product is 0).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define NQ 1024
#define NB 70000
typedef struct {uint64_t x,y;} H;
static H q[NQ], b[NB], cst[256]; static int sp=0;
static long lt[NQ];
static uint64_t sm(uint64_t z){z+=0x9E3779B97F4A7C15ULL; z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31);}
static uint64_t ctr=1;
static H fresh(void){H h; h.x=sm(ctr*2+0x1234567ULL); h.y=sm(ctr*2+1+0x7654321ULL^0xABCDEFULL); ctr++; return h;}
static H ONE; static const H Z0={0,0};
static int isz(H a){return !a.x&&!a.y;} static int eq(H a,H c){return a.x==c.x&&a.y==c.y;}
static H X(H a,H c){H r={a.x^c.x,a.y^c.y}; return r;}
static H AND(H a,H c){ if(isz(a)||isz(c)) return Z0; if(eq(a,ONE)) return c; if(eq(c,ONE)) return a; if(eq(a,c)) return a;
  if(a.x>c.x||(a.x==c.x&&a.y>c.y)){H t=a;a=c;c=t;}
  H r; r.x=sm(a.x*0x9E3779B97F4A7C15ULL ^ sm(c.x+0x51ULL) ^ sm(a.y+3)); r.y=sm(c.y*0xC2B2AE3D27D4EB4FULL ^ sm(a.y+0x77ULL) ^ sm(c.x+5)); return r; }
static int qi(const char*s){return atoi(s+1);}
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); FILE*fs=fopen(argv[2],"w"); long minspan=atol(argv[3]);
  ONE=fresh(); cst[0]=ONE;
  char line[512]; long ln=0;
  while(fgets(line,sizeof line,f)){
    ln++;
    char*tok[8]; int nt=0; char*p=strtok(line," \n");
    while(p&&nt<8){tok[nt++]=p;p=strtok(NULL," \n");}
    if(!nt) continue;
    H m=cst[sp];
    if(nt>=3 && !strcmp(tok[nt-2],"if")){ m=AND(m,b[qi(tok[nt-1])]); nt-=2; }
    char*op=tok[0];
    if(!strcmp(op,"PUSH_CONDITION")){ cst[++sp]=m; continue;}
    if(!strcmp(op,"POP_CONDITION")){ sp--; continue;}
    if(!strcmp(op,"REGISTER")||!strcmp(op,"INFO_TAG")) continue;
    int Q[3],nqo=0; for(int j=1;j<nt;j++) if(tok[j][0]=='q') Q[nqo++]=qi(tok[j]);
    for(int j=0;j<nqo;j++){int k=Q[j]; if(isz(q[k]) && ln-lt[k]>=minspan) fprintf(fs,"S %d %ld %ld\n",k,lt[k],ln);}
    if(!strcmp(op,"APPEND_TO_REGISTER")){ if(tok[1][0]=='q') q[Q[0]]=fresh(); else b[qi(tok[1])]=fresh(); }
    else if(!strcmp(op,"CX")){ q[Q[1]]=X(q[Q[1]],AND(m,q[Q[0]])); }
    else if(!strcmp(op,"X")){ q[Q[0]]=X(q[Q[0]],m); }
    else if(!strcmp(op,"SWAP")){ H d=AND(m,X(q[Q[0]],q[Q[1]])); q[Q[0]]=X(q[Q[0]],d); q[Q[1]]=X(q[Q[1]],d); }
    else if(!strcmp(op,"R")){ q[Q[0]]=X(q[Q[0]],AND(m,q[Q[0]])); }
    else if(!strcmp(op,"HMR")){ int c=qi(tok[2]); q[Q[0]]=X(q[Q[0]],AND(m,q[Q[0]])); b[c]=X(b[c],AND(m,X(b[c],fresh()))); }
    else if(!strcmp(op,"BIT_STORE0")){ int c=qi(tok[1]); b[c]=X(b[c],AND(m,b[c])); }
    else if(!strcmp(op,"BIT_STORE1")){ int c=qi(tok[1]); b[c]=X(b[c],AND(m,X(b[c],ONE))); }
    else if(!strcmp(op,"BIT_INVERT")){ int c=qi(tok[1]); b[c]=X(b[c],m); }
    else if(!strcmp(op,"CCX")){ H pr=AND(m,AND(q[Q[0]],q[Q[1]]));
      printf("P %ld %d %d %d %016llx %016llx %d %d\n",ln,Q[0],Q[1],Q[2],(unsigned long long)pr.x,(unsigned long long)pr.y,sp,eq(q[Q[2]],pr));
      q[Q[2]]=X(q[Q[2]],pr); }
    else if(!strcmp(op,"CZ")||!strcmp(op,"Z")||!strcmp(op,"CCZ")||!strcmp(op,"NEG")||!strcmp(op,"S")||!strcmp(op,"T")){}
    else { fprintf(stderr,"unknown op %s line %ld\n",op,ln); return 1; }
    for(int j=0;j<nqo;j++) lt[Q[j]]=ln;
  }
  for(int k=0;k<890;k++) if(isz(q[k]) && ln-lt[k]>=minspan) fprintf(fs,"S %d %ld %ld\n",k,lt[k],ln+1);
  fclose(fs); fprintf(stderr,"lines %ld atoms %llu\n",ln,(unsigned long long)ctr);
}
