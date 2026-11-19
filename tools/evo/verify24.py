# Exhaustive check over all 2^(2n) pairs: bilinear map of program P == bilinear map of reference R.
# usage: verify24.py prog.txt ref.txt n      (lines a b c; b may be shifted by n)
import sys, numpy as np
n=int(sys.argv[3])
def load(f):
    T=[tuple(map(int,l.split())) for l in open(f)]
    return [(a,b>>n if b>=(1<<n) else b,c) for a,b,c in T]
X=np.arange(1<<n,dtype=np.uint32)
def par(v):
    v=v.copy()
    for s in (16,8,4,2,1): v^=v>>s
    return (v&1).astype(bool)
def evalmap(T):
    out=np.zeros((1<<n,1<<n),dtype=np.uint32)
    for a,b,c in T:
        px=par(X&a); py=par(X&b)
        out[np.ix_(px,py)]^=np.uint32(c)
    return out
P=load(sys.argv[1]); R=load(sys.argv[2])
eq=np.array_equal(evalmap(P),evalmap(R))
print(sys.argv[1],'K=',len(P),'pairs=',1<<(2*n),'EQUAL' if eq else 'DIFFERENT')
