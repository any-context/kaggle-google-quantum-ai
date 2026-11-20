// cover.c: EXACT minimal number K of products (rank-2 alternating forms = planes) whose span contains the
// D-dim space S of a window's output quadratic forms (depth-1 quadratic programs; restricted to the r
// essential variables). Decides K <= D+e by enumerating e-tuples of planes h (any element of a minimal
// spanning set outside S can be taken as a plane): feasible iff S+<h> is spanned by its rank-2 elements.
// input (stdin): r D e then D forms as hex bitmasks over pairs (i<j) index p(i,j).
// output: "FEAS e' " for the smallest e' <= e that works, or "INFEAS e" (=> K >= D+e+1).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef unsigned __int128 u128;
static int r, D, E, NPair; static int pidx[16][16];
static u128 S[16]; static int ns;
static u128 *planes; static int NP;
static int rank2(u128 f){ // rank of alternating matrix == 2 ?
  // build rows
  uint32_t row[16]; for(int i=0;i<r;i++) row[i]=0;
  for(int i=0;i<r;i++) for(int j=i+1;j<r;j++) if((f>>pidx[i][j])&1){ row[i]|=1u<<j; row[j]|=1u<<i; }
  int rk=0; for(int c=0;c<r;c++){ int p=-1; for(int i=rk;i<r;i++) if((row[i]>>c)&1){p=i;break;} if(p<0) continue;
    uint32_t t=row[p]; row[p]=row[rk]; row[rk]=t; for(int i=0;i<r;i++) if(i!=rk && ((row[i]>>c)&1)) row[i]^=row[rk]; rk++; if(rk>2) return 0; }
  return rk==2;
}
// rank-2 membership via hash set of planes
#define HS (1<<24)
static u128 *hk; static char *hu;
static uint64_t hh(u128 x){ uint64_t a=(uint64_t)x, b=(uint64_t)(x>>64); a^=b*0x9E3779B97F4A7C15ULL; a^=a>>29; a*=0xBF58476D1CE4E5B9ULL; a^=a>>32; return a; }
static void hins(u128 x){ uint64_t s=hh(x)&(HS-1); while(hu[s]){ if(hk[s]==x) return; s=(s+1)&(HS-1);} hu[s]=1; hk[s]=x; }
static int hhas(u128 x){ uint64_t s=hh(x)&(HS-1); while(hu[s]){ if(hk[s]==x) return 1; s=(s+1)&(HS-1);} return 0; }
static int lead(u128 x){ uint64_t hi=(uint64_t)(x>>64); if(hi) return 64+63-__builtin_clzll(hi); return 63-__builtin_clzll((uint64_t)x); }
static int gauss_rank(u128*v,int n){ u128 b[128]; char has[128]; memset(has,0,128); int nb=0;
  for(int i=0;i<n;i++){ u128 x=v[i]; while(x){ int l=lead(x); if(!has[l]){ has[l]=1; b[l]=x; nb++; break; } x^=b[l]; } }
  return nb; }
// check: space spanned by gens (n vectors, assumed independent) is spanned by its rank-2 elements
static int spanned_by_rank2(u128*g,int n){
  int tot=1<<n; u128 r2[64]; int nr=0; static u128 el[1<<12];
  el[0]=0; for(int m=1;m<tot;m++){ int lb=__builtin_ctz(m); el[m]=el[m&(m-1)]^g[lb]; if(hhas(el[m])) { if(nr<64) r2[nr++]=el[m]; } }
  if(nr<n) return 0;
  return gauss_rank(r2,nr)==n;
}
static int found=0;
static void rec(int start,int depth,int e,u128*g,int n){
  if(found) return;
  if(depth==e){ if(gauss_rank(g,n)==n && spanned_by_rank2(g,n)) found=1; return; }
  for(int p=start;p<NP && !found;p++){ g[n]=planes[p]; rec(p+1,depth+1,e,g,n+1); }
}
int main(){
  if(scanf("%d %d %d",&r,&D,&E)!=3) return 1;
  int p=0; for(int i=0;i<r;i++) for(int j=i+1;j<r;j++) pidx[i][j]=p++; NPair=p;
  if(NPair>128){ printf("TOOBIG\n"); return 0; }
  for(int k=0;k<D;k++){ char buf[64]; scanf("%63s",buf); u128 x=0; for(char*c=buf;*c;c++){ int d=(*c<='9')?*c-'0':(*c|32)-'a'+10; x=(x<<4)|d; } S[k]=x; }
  hk=malloc(sizeof(u128)*HS); hu=calloc(HS,1);
  // enumerate planes: pairs of vectors u<v in GF(2)^r, dedupe forms
  long cap=1L<<22; planes=malloc(sizeof(u128)*cap); NP=0;
  for(uint32_t u=1;u<(1u<<r);u++) for(uint32_t v=u+1;v<(1u<<r);v++){
    if((u^v)<v) continue; // canonical: v smallest representative? keep (u,v) with u<v<u^v
    if((u^v)<u) continue;
    u128 f=0; for(int i=0;i<r;i++) for(int j=i+1;j<r;j++) if((((u>>i)&(v>>j))^((u>>j)&(v>>i)))&1) f|=(u128)1<<pidx[i][j];
    if(!hhas(f)){ hins(f); if(NP<cap) planes[NP++]=f; } }
  fprintf(stderr,"r=%d D=%d planes=%d\n",r,D,NP);
  u128 g[64]; for(int k=0;k<D;k++) g[k]=S[k];
  if(gauss_rank(g,D)!=D){ printf("DEPENDENT\n"); return 0; }
  for(int e=0;e<=E;e++){ found=0; rec(0,0,e,g,D); if(found){ printf("FEAS %d K=%d\n",e,D+e); return 0; } fprintf(stderr,"e=%d infeasible\n",e); }
  printf("INFEAS %d Kmin>=%d\n",E,D+E+1); return 0;
}
