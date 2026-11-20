// win.c: cut a DQI kmx into windows of consecutive classical-reversible quantum ops
// (CX CCX CCZ CSWAP X SWAP CZ Z), boundaries at HMR/R, PUSH/POP_CONDITION, any 'if' op.
// window cap: <= MAXW wires, <= MAXT Toffoli-like. Canonical relabel (first appearance) + 64-bit hash.
// output (binary-ish text): one line per window with >=1 Toffoli-like:
//   hash start_line end_line nwires ntof ngates cond_depth wires...
// usage: win in.kmx MAXW MAXT > windows.txt
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define NQ 1024
#define MAXG 100000
static int MAXW, MAXT;
typedef struct { uint8_t op; int q[3]; } G;
static G g[MAXG]; static int ng=0, ntof=0, nw=0; static int wl[64]; static int slot[NQ];
static long start=0, last=0; static int depth=0;
enum {OCX=1,OCCX,OCCZ,OCSWAP,OX,OSWAP,OCZ,OZ};
static const int nar[]={0,2,3,3,3,1,2,2,1};
static void flush(void){
  if(ng && ntof>0){
    uint64_t h=1469598103934665603ULL;
    for(int i=0;i<ng;i++){ h^=g[i].op; h*=1099511628211ULL;
      for(int k=0;k<nar[g[i].op];k++){ h^=(uint64_t)(slot[g[i].q[k]]+1); h*=1099511628211ULL; } }
    printf("%016llx %ld %ld %d %d %d %d",(unsigned long long)h,start,last,nw,ntof,ng,depth);
    for(int i=0;i<nw;i++) printf(" %d",wl[i]);
    printf("\n");
  }
  for(int i=0;i<nw;i++) slot[wl[i]]=-1;
  ng=0; ntof=0; nw=0;
}
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); MAXW=atoi(argv[2]); MAXT=atoi(argv[3]);
  for(int i=0;i<NQ;i++) slot[i]=-1;
  static char line[512]; long ln=0;
  while(fgets(line,sizeof line,f)){
    ln++;
    char c=line[0];
    if(c=='A'||c=='B') continue;                 // APPEND_TO_REGISTER, BIT_*: classical, no qubit
    if(c=='R' && line[1]=='E') continue;         // REGISTER
    if(c=='P'){ flush(); if(line[1]=='U') depth++; else depth--; continue; }
    if(strstr(line," if ")){ flush(); continue; }
    char op[16]; int q[3]={-1,-1,-1};
    int n=sscanf(line,"%15s q%d q%d q%d",op,&q[0],&q[1],&q[2]);
    int o=0;
    if(!strcmp(op,"CX"))o=OCX; else if(!strcmp(op,"CCX"))o=OCCX; else if(!strcmp(op,"CCZ"))o=OCCZ;
    else if(!strcmp(op,"CSWAP"))o=OCSWAP; else if(!strcmp(op,"X"))o=OX; else if(!strcmp(op,"SWAP"))o=OSWAP;
    else if(!strcmp(op,"CZ"))o=OCZ; else if(!strcmp(op,"Z"))o=OZ;
    if(!o){ flush(); continue; }                  // HMR, R, NEG, ... boundary
    (void)n;
    int tf=(o==OCCX||o==OCCZ||o==OCSWAP);
    int newc=0; for(int k=0;k<nar[o];k++){ int w=q[k]; if(slot[w]<0){ int dup=0; for(int j=0;j<k;j++) if(q[j]==w) dup=1; if(!dup) newc++; } }
    if(nw+newc>MAXW || ntof+tf>MAXT || ng>=MAXG) flush();
    if(ng==0) start=ln;
    for(int k=0;k<nar[o];k++){ int w=q[k]; if(slot[w]<0){ slot[w]=nw; wl[nw++]=w; } }
    g[ng].op=o; for(int k=0;k<3;k++) g[ng].q[k]=q[k]; ng++; ntof+=tf; last=ln;
  }
  flush();
  return 0;
}
