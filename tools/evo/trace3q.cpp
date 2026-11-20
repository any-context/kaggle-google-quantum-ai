// trace3q: trace2q with AND as factor-SET union (exact Boolean AND idempotence/associativity over opaque XOR-sum factors).
// Sound: hash 0 => identically 0 (mod 2^-128). Query file: "line w1 w2 ..." prints w:0 if proven zero before executing that 1-based line.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <algorithm>
struct H{uint64_t x,y; bool operator==(const H&o)const{return x==o.x&&y==o.y;} bool operator<(const H&o)const{return x<o.x||(x==o.x&&y<o.y);}};
struct HH{size_t operator()(const H&h)const{return h.x^(h.y*0x9E3779B97F4A7C15ULL);}};
static uint64_t sm(uint64_t z){z+=0x9E3779B97F4A7C15ULL; z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31);}
static uint64_t ctr=1; static H fresh(){H h; h.x=sm(ctr*2+0x1234567ULL); h.y=sm((ctr*2+1+0x7654321ULL)^0xABCDEFULL); ctr++; return h;}
static const H Z0={0,0}; static H ONE;
static bool isz(H a){return !a.x&&!a.y;}
static H X(H a,H c){return H{a.x^c.x,a.y^c.y};}
static std::unordered_map<H,std::vector<H>,HH> mono; // AND-atom -> sorted factor set
static H hashset(const std::vector<H>&f){ uint64_t a=0x51,b=0x77; for(auto&h:f){a=sm(a^h.x)+h.y; b=sm(b+h.y*3)^h.x;} return H{sm(a^0xAAAA),sm(b^0x5555)}; }
static void factors(H a,std::vector<H>&out){ auto it=mono.find(a); if(it!=mono.end()) out.insert(out.end(),it->second.begin(),it->second.end()); else out.push_back(a); }
static H AND(H a,H c){ if(isz(a)||isz(c)) return Z0; if(a==ONE) return c; if(c==ONE) return a; if(a==c) return a;
  std::vector<H> f; factors(a,f); factors(c,f); std::sort(f.begin(),f.end()); f.erase(std::unique(f.begin(),f.end()),f.end());
  if(f.size()==1) return f[0];
  H r=hashset(f); if(!mono.count(r)) mono[r]=f; return r; }
#define NQ 1024
#define NB 200000
static H q[NQ], b[NB], cst[256]; static int sp=0;
static int qi(const char*s){return atoi(s+1);}
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); FILE*fq=fopen(argv[2],"r");
  std::vector<long> qln; std::vector<std::vector<int>> qw; char ql[2048];
  while(fgets(ql,sizeof ql,fq)){ char*p=strtok(ql," \n"); if(!p) continue; qln.push_back(atol(p)); qw.push_back({}); while((p=strtok(NULL," \n"))) qw.back().push_back(atoi(p)); }
  size_t qp=0; ONE=fresh(); cst[0]=ONE; char line[512]; long ln=0;
  while(fgets(line,sizeof line,f)){
    ln++;
    while(qp<qln.size() && qln[qp]==ln){ printf("Q %ld",ln); for(int w:qw[qp]) printf(" %d:%s",w,isz(q[w])?"0":"?"); printf("\n"); qp++; }
    char*tok[8]; int nt=0; char*p=strtok(line," \n");
    while(p&&nt<8){tok[nt++]=p;p=strtok(NULL," \n");}
    if(!nt) continue;
    H m=cst[sp];
    if(nt>=3 && !strcmp(tok[nt-2],"if")){ m=AND(m,b[qi(tok[nt-1])]); nt-=2; }
    char*op=tok[0];
    if(!strcmp(op,"PUSH_CONDITION")){ cst[sp+1]=m; sp++; continue;}
    if(!strcmp(op,"POP_CONDITION")){ sp--; continue;}
    if(!strcmp(op,"REGISTER")||!strcmp(op,"INFO_TAG")) continue;
    int Q[4],nqo=0; for(int j=1;j<nt;j++) if(tok[j][0]=='q') Q[nqo++]=qi(tok[j]);
    if(!strcmp(op,"APPEND_TO_REGISTER")){ if(tok[1][0]=='q') q[Q[0]]=fresh(); else b[qi(tok[1])]=fresh(); }
    else if(!strcmp(op,"CX")){ q[Q[1]]=X(q[Q[1]],AND(m,q[Q[0]])); }
    else if(!strcmp(op,"X")){ q[Q[0]]=X(q[Q[0]],m); }
    else if(!strcmp(op,"SWAP")){ H d=AND(m,X(q[Q[0]],q[Q[1]])); q[Q[0]]=X(q[Q[0]],d); q[Q[1]]=X(q[Q[1]],d); }
    else if(!strcmp(op,"CSWAP")){ H d=AND(m,AND(q[Q[0]],X(q[Q[1]],q[Q[2]]))); q[Q[1]]=X(q[Q[1]],d); q[Q[2]]=X(q[Q[2]],d); }
    else if(!strcmp(op,"R")){ q[Q[0]]=X(q[Q[0]],AND(m,q[Q[0]])); }
    else if(!strcmp(op,"HMR")){ int c=qi(tok[2]); q[Q[0]]=X(q[Q[0]],AND(m,q[Q[0]])); b[c]=X(b[c],AND(m,X(b[c],fresh()))); }
    else if(!strcmp(op,"BIT_STORE0")){ int c=qi(tok[1]); b[c]=X(b[c],AND(m,b[c])); }
    else if(!strcmp(op,"BIT_STORE1")){ int c=qi(tok[1]); b[c]=X(b[c],AND(m,X(b[c],ONE))); }
    else if(!strcmp(op,"BIT_INVERT")){ int c=qi(tok[1]); b[c]=X(b[c],m); }
    else if(!strcmp(op,"CCX")){ q[Q[2]]=X(q[Q[2]],AND(m,AND(q[Q[0]],q[Q[1]]))); }
    else if(!strcmp(op,"CZ")||!strcmp(op,"Z")||!strcmp(op,"CCZ")||!strcmp(op,"NEG")||!strcmp(op,"S")||!strcmp(op,"T")){}
    else { fprintf(stderr,"unknown op %s line %ld\n",op,ln); return 1; }
  }
  fprintf(stderr,"lines %ld atoms %llu monos %zu\n",ln,(unsigned long long)ctr,mono.size());
}
