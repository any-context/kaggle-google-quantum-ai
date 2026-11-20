# Exact SAT: does a quadratic program with K products exist for the target alternating forms of ref file?
# Model: span{P_1..P_K} >= W (dim m). WLOG (output basis change mu + product permutation) the coefficient
# matrix is systematic H = [I_m | A]:  sum_k H_rk P_k = sum_i mu_ri W_i  (mu invertible, unknown; A unknown).
# Planes P_k = a_k ^ b_k in RREF (a = higher pivot, b zero at/above it): unique rep. Code clauses: rows of A
# weight >= wmin-1, pairwise distinct if wmin >= 3 (min distance of the row code; argument via form ranks).
# Optional MU0=1: mu row 0 = e_0 (valid only if the symmetry group of W is transitive on nonzero outputs).
# usage: qsys.py ref.txt N K [wmin] [solver] [timeout_info]
import sys, time, os, itertools
from pysat.formula import IDPool, CNF
from pysat.solvers import Solver
ref=sys.argv[1]; N=int(sys.argv[2]); K=int(sys.argv[3]); wmin=int(sys.argv[4]) if len(sys.argv)>4 else 1
sname=sys.argv[5] if len(sys.argv)>5 else 'cadical195'
P=[tuple(map(int,l.split())) for l in open(ref)]
# alternating forms per output bit, as sets of (i,j)
nb=max(w.bit_length() for _,_,w in P)
def form_of_bit(o):
    s=set()
    for u,v,w in P:
        if not (w>>o)&1: continue
        for i in range(N):
            for j in range(i+1,N):
                if ((u>>i&1)&(v>>j&1))^((u>>j&1)&(v>>i&1)): s^={(i,j)}
    return s
pairs=[(i,j) for i in range(N) for j in range(i+1,N)]
def vec(s): return sum(1<<pairs.index(p) for p in s)
basis=[]; Wf=[]
for o in range(nb):
    v=vec(form_of_bit(o)); r=v
    for b in basis: r=min(r,r^b)
    if r: basis.append(r); Wf.append(v)
m=len(Wf); print('N',N,'K',K,'m',m,'wmin',wmin,flush=True)
assert K>=m
pool=IDPool(); cnf=CNF()
a=[[pool.id(('a',k,j)) for j in range(N)] for k in range(K)]
b=[[pool.id(('b',k,j)) for j in range(N)] for k in range(K)]
mu=[[pool.id(('m',r,i)) for i in range(m)] for r in range(m)]
A=[[pool.id(('A',r,t)) for t in range(K-m)] for r in range(m)]
AFIX=os.environ.get('AFIX')   # rows of A as ints (bit t = column t), comma separated
TRUE_=pool.id('T'); cnf.append([TRUE_])
if AFIX:
    rowsA=[int(x) for x in AFIX.split(',')]
    for r in range(m):
        for t in range(K-m): cnf.append([A[r][t]] if rowsA[r]>>t&1 else [-A[r][t]])
def AND(x,y):
    v=pool.id(); cnf.extend([[-v,x],[-v,y],[v,-x,-y]]); return v
def XOR2(x,y):
    v=pool.id(); cnf.extend([[-v,x,y],[-v,-x,-y],[v,-x,y],[v,x,-y]]); return v
def xorall(l):
    acc=l[0]
    for x in l[1:]: acc=XOR2(acc,x)
    return acc
for k in range(K):
    cnf.append(a[k]); cnf.append(b[k])
    for j in range(N):
        hi=[a[k][t] for t in range(j+1,N)]
        for t in range(j,N): cnf.append([-a[k][j]]+hi+[-b[k][t]])
# mu invertible: every nonzero row combination nonzero
for s in range(1,1<<m):
    rows=[r for r in range(m) if s>>r&1]
    cnf.append([xorall([mu[r][i] for r in rows]) for i in range(m)])
if os.environ.get('MU0'):
    for i in range(m): cnf.append([mu[0][i]] if i==0 else [-mu[0][i]])
# code clauses (systematic generator [I|A], min distance >= wmin): weight(lambda) = |lambda| + wt(lambda A) >= wmin
from pysat.card import CardEnc, EncType
if K>m and wmin>=2:
    for s_ in range(1,1<<m):
        rows=[r for r in range(m) if s_>>r&1]
        need=wmin-len(rows)
        if need<=0: continue
        d=[xorall([A[r][t] for r in rows]) for t in range(K-m)]
        if need>K-m: cnf.append([]); continue
        enc=CardEnc.atleast(lits=d,bound=need,vpool=pool,encoding=EncType.seqcounter)
        cnf.extend(enc.clauses)
# plane entries
Pe=[[XOR2(AND(a[k][i],b[k][j]),AND(a[k][j],b[k][i])) for (i,j) in pairs] for k in range(K)]
for r in range(m):
    for e in range(len(pairs)):
        terms=[Pe[r][e]]+[AND(A[r][t],Pe[m+t][e]) for t in range(K-m)]
        lhs=xorall(terms)
        tg=[mu[r][i] for i in range(m) if (Wf[i]>>e)&1]
        if tg:
            rhs=xorall(tg); cnf.extend([[-lhs,rhs],[lhs,-rhs]])
        else: cnf.append([-lhs])
# symmetry: SB=1 -> A columns lex nondecreasing (non-systematic products interchangeable) and mu rows 1..m-1
# lex increasing (simultaneous permutation of systematic rows/columns/mu rows; row 0 kept for MU0)
def lexle(u,v):
    prev=[]
    for j in range(len(u)-1,-1,-1):
        cnf.append([-x for x in prev]+[-u[j],v[j]])
        q=pool.id(); cnf.extend([[-q,-u[j],v[j]],[-q,u[j],-v[j]],[q,u[j],v[j]],[q,-u[j],-v[j]]])
        prev=prev+[q]
if os.environ.get('SB'):
    for t in range(K-m-1): lexle([A[r][t] for r in range(m)],[A[r][t+1] for r in range(m)])
    for r in range(1,m-1): lexle(mu[r],mu[r+1])
print('vars',pool.top,'clauses',len(cnf.clauses),flush=True)
t=time.time()
with Solver(name=sname,bootstrap_with=cnf.clauses) as s:
    r=s.solve(); print(f'{ref} N={N} K={K} -> {"SAT" if r else "UNSAT"} {time.time()-t:.1f}s',flush=True)
    if r:
        md=set(x for x in s.get_model() if x>0)
        out=os.environ.get('OUT')
        L=[]
        for k in range(K):
            u=sum(1<<j for j in range(N) if a[k][j] in md); v=sum(1<<j for j in range(N) if b[k][j] in md); L.append((u,v))
        print('planes',L)
