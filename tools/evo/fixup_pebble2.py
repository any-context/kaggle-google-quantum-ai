r"""Nested-conditioning pebble game for a ripple carry chain c0..c_{n-1}, w ancillas.
Measure c_i: free if c_{i-1} alive (CZ fixup) or i==0 (data phase poly). Else deferred (pending).
Clearing a pending set P at alive state A (all carries recomputable from data):
  F(A,P) = min over j in P, Q subset of P\{j}:  0.5*(G_j(A,Q) + F(A, P\{j}\Q)) + 0.5*F(A, P\{j})
  G_j(A,Q): in the branch m_j=1, recompute c_{p+1}..c_d (p = max alive < j-1, d >= j-2, d-p <= free ancillas),
           cost d-p (+1 CCZ if d == j-2); pending i in Q with i-1 <= d are free; the rest cost F(A+{p+1..d}, rest).
Top-level: Dijkstra over (alive, next, fin, pending)."""
import sys,heapq,functools,itertools
n,w=int(sys.argv[1]),int(sys.argv[2]);TF=int(sys.argv[3]) if len(sys.argv)>3 else 0
sys.setrecursionlimit(10000)
def floor(A,j):
    p=-1
    for k in range(j-1):
        if A>>k&1: p=k
    return p
@functools.lru_cache(None)
def F(A,P,wq=None):
    if P==0: return 0.0
    best=1e9
    Pl=[i for i in range(n) if P>>i&1]
    for j in Pl:
        if j==0 or A>>(j-1)&1:  # free
            return F(A,P&~(1<<j),wq)
    for j in Pl:
        rest=P&~(1<<j)
        rl=[i for i in range(n) if rest>>i&1]
        for r in range(len(rl)+1):
            for Qt in itertools.combinations(rl,r):
                Q=sum(1<<i for i in Qt)
                g=G(A,j,Q,wq)
                if g>=1e9: continue
                c=0.5*(g+F(A,rest&~Q,wq))+0.5*F(A,rest,wq)
                if c<best: best=c
    return best
@functools.lru_cache(None)
def G(A,j,Q,wq=None):
    p=floor(A,j); free=(w if wq is None else wq)-bin(A).count('1'); best=1e9
    for d in range(j-2,n-1):
        if d-p>free: break
        cost=(d-p)+(1 if d==j-2 else 0)
        A2=A
        for k in range(p+1,d+1): A2|=1<<k
        deep=0
        for i in range(n):
            if Q>>i&1 and not (i==0 or A2>>(i-1)&1): deep|=1<<i
        c=cost+F(A2,deep,wq)
        if c<best: best=c
    return best
start=(0,0,False,0)
best={start:0.0};pq=[(0.0,start)];prev={}
while pq:
    c,s=heapq.heappop(pq)
    if best.get(s,1e9)<c: continue
    A,nxt,fin,P=s
    if fin and A==0 and P==0:
        print(f'n={n} w={w} tailfree={TF}: nested-model optimum {c}')
        path=[];t=s
        while t in prev: path.append((t,prev[t][1])); t=prev[t][0]
        for st,lab in reversed(path): print('  ',lab,'alive',[i for i in range(n) if st[0]>>i&1],'pending',[i for i in range(n) if st[3]>>i&1])
        break
    moves=[]
    weff=w-TF if fin else w
    if nxt<n and bin(A).count('1')<w and (nxt==0 or A>>(nxt-1)&1):
        moves.append((0.0,(A|1<<nxt,nxt+1,fin,P),f'compute c{nxt}'))
    if not fin and nxt==n and A>>(n-1)&1 and w-bin(A).count('1')>=TF: moves.append((0.0,(A,nxt,True,P),'final AND'))
    for i in range(n):
        if not A>>i&1: continue
        if i==n-1 and not fin: continue
        if nxt==i+1 and nxt<n: continue
        if i==0 or A>>(i-1)&1: moves.append((0.0,(A&~(1<<i),nxt,fin,P),f'measure c{i} free'))
        else: moves.append((0.0,(A&~(1<<i),nxt,fin,P|1<<i),f'measure c{i} deferred'))
    if P:
        Pl=[i for i in range(n) if P>>i&1]
        for r in range(1,len(Pl)+1):
            for St in itertools.combinations(Pl,r):
                S=sum(1<<i for i in St)
                f=F(A,S,weff)
                if f<1e9: moves.append((f,(A,nxt,fin,P&~S),f'clear {list(St)} cost {f}'))
    for dc,t,lab in moves:
        if c+dc<best.get(t,1e9): best[t]=c+dc;prev[t]=(s,lab);heapq.heappush(pq,(c+dc,t))
