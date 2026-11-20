// span.c: exact GF(2) span membership over packed full-domain vectors.
// input file: header int32 nw, nb, nt; then nb basis vectors (nw uint64 each), nt target vectors.
// output: for each target, 1 if in span else 0; plus rank. Also, for targets in span, nothing else.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"rb"); int32_t h[3]; fread(h,4,3,f); int nw=h[0],nb=h[1],nt=h[2];
  uint64_t*B=malloc((size_t)nw*8*(nb)); int*pw=malloc(4*nb); uint64_t*pm=malloc(8*nb); int r=0;
  uint64_t*v=malloc(8*(size_t)nw);
  for(int i=0;i<nb+nt;i++){
    fread(v,8,nw,f);
    for(int j=0;j<r;j++) if(v[pw[j]]&pm[j]){uint64_t*b=B+(size_t)j*nw; for(int k=0;k<nw;k++) v[k]^=b[k];}
    int w=-1; for(int k=0;k<nw;k++) if(v[k]){w=k;break;}
    if(i<nb){ if(w>=0){ memcpy(B+(size_t)r*nw,v,8*nw); pw[r]=w; pm[r]=v[w]&(-v[w]); r++; } }
    else printf("%d\n", w<0);
  }
  fprintf(stderr,"rank %d\n",r); return 0;
}
