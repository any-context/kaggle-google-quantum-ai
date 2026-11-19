# swap-collapse (goodpjw2008, Apache-2.0) re-implemented: find the two 72-line CSWAP pairs by exact content in our kmx, replace each by one CSWAP.
import sys
src,dst=sys.argv[1],sys.argv[2]; order=[int(x) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else list(range(12))
def cswap(flag,a,b): return [f'CX q{a+i} q{b+i}' for i in range(12)]  # placeholder (not used)
def pair(flag,r1,r2,B=852):
    L=[]
    for r in (r1,r2):
        for k in range(12): L+=[f'CX q{r+k} q{B+k}',f'CCX q{flag} q{B+k} q{r+k}',f'CX q{r+k} q{B+k}']
    return L
def one(flag,a,c,order):
    L=[]
    for k in order: L+=[f'CX q{a+k} q{c+k}',f'CCX q{flag} q{c+k} q{a+k}',f'CX q{a+k} q{c+k}']
    return L
SITES=[(pair(864,816,828),one(864,816,828,order)),(pair(872,828,816),one(872,828,816,order))]
lines=open(src).read().split('\n')
print('lines',len(lines))
first=[s[0][0] for s in SITES]
hits=[]
for i,l in enumerate(lines):
    for j,(pat,rep) in enumerate(SITES):
        if l==pat[0] and lines[i:i+72]==pat: hits.append((i,j))
print('hits',hits)
assert sorted(j for i,j in hits)==[0,1]
for i,j in sorted(hits,reverse=True):
    lines[i:i+72]=SITES[j][1]
open(dst,'w').write('\n'.join(lines)); print('wrote',dst,len(lines))
