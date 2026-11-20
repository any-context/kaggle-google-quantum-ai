"""Measurement-uncompute pebble game for a ripple carry chain c0..c_{n-1} with w ancillas.
compute c_i: needs c_{i-1} alive (or i=0) and a free ancilla. The final AND needs c_{n-1} alive.
measure c_i: free if c_{i-1} alive (or i=0, phase polynomial on data); otherwise deferred:
cost 0.5 * (number of carries between the nearest alive carry below i-1 and c_{i-1}) [recompute under
the measured bit, uncompute of the recomputed chain is free]. Minimise expected cost."""
import sys,heapq
n,w=int(sys.argv[1]),int(sys.argv[2])
start=(0,0,False)  # alive mask, next index to compute, final done
best={start:0.0};pq=[(0.0,start)]
while pq:
    c,s=heapq.heappop(pq)
    if best.get(s,1e9)<c: continue
    alive,nxt,fin=s
    if fin and alive==0: print(f'n={n} w={w}: min expected deferred cost {c}');break
    moves=[]
    if nxt<n and bin(alive).count('1')<w and (nxt==0 or alive>>(nxt-1)&1):
        moves.append((0.0,(alive|1<<nxt,nxt+1,fin)))
    if not fin and nxt==n and alive>>(n-1)&1: moves.append((0.0,(alive,nxt,True)))
    for i in range(n):
        if not alive>>i&1: continue
        if i==n-1 and not fin: continue
        if nxt==i+1 and nxt<n: continue  # needed to compute next
        if i==0 or alive>>(i-1)&1: cost=0.0
        else:
            p=max([j for j in range(i-1) if alive>>j&1],default=-1)
            cost=0.5*(i-1-p)
        moves.append((cost,(alive&~(1<<i),nxt,fin)))
    for dc,t in moves:
        if c+dc<best.get(t,1e9): best[t]=c+dc;heapq.heappush(pq,(c+dc,t))
