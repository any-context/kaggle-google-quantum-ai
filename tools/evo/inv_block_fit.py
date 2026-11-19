"""Exact block fitness for invsqrt kmx.
usage: fit.py base.kmx A B cand.kmx [nbatch]
Replaces base lines [A,B) (1-indexed, A inclusive) by cand; runs prefix on inputs,
then orig block vs cand block from identical state; compares all qubits,
bits live after B, and exact shot phase. Prints mismatch counts and expected Toffoli."""
import sys,io,re,numpy as np,kickmix as km
base,A,B,cand=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
NB=int(sys.argv[5]) if len(sys.argv)>5 else 8
L=open(base).read().split('\n')
pre=[l for l in L[:A-1] if l.strip()]
ob=[l for l in L[A-1:B-1] if l.strip()]
cb=[l for l in open(cand).read().split('\n') if l.strip()]
rest=[l for l in L[B-1:] if l.strip()]
# live bits after B
rd=set();wr=set()
for l in rest:
    t=l.split()
    if t[0]=='HMR' or t[0]=='BIT_STORE0' or t[0]=='M' :
        bs=[x for x in t[1:] if x.startswith('b') and x not in rd]; 
    for x in t[1:]:
        if x.startswith('b'):
            if t[0] in('HMR','BIT_STORE0','MR') and x==t[-1] and x not in rd: wr.add(x)
            elif x not in wr: rd.add(x)
live=sorted(rd,key=lambda s:int(s[1:]))
mk=lambda ls:km.Circuit.from_file(io.StringIO('\n'.join(ls)+'\n'),format='kmx')
import os
if os.environ.get('FULL'): ob=ob+rest; cb=cb+rest; live=[]
P,O,C=mk(pre),mk(ob),mk(cb)
nq=max(P.num_qubits,O.num_qubits,C.num_qubits)
allq=km.array([km.q(i) for i in range(nq)])
lb=km.array([km.b(int(s[1:])) for s in live]) if live else None
xr=km.array(list(P.register_data['x']))
Bt=4096;MAXX=3*1022**2
bad_q=bad_b=bad_p=0;tof_o=tof_c=0;n=0
rng=np.random.default_rng(5)
for it in range(NB):
    xb=rng.integers(1,MAXX+1,Bt).astype(np.uint64)
    if it==0: xb[:8]=[1,2,3,4,MAXX,MAXX-1,1022**2,4]
    S=[]
    for k in range(2):
        s=km.Simulator(batch_size=Bt,seed=1000+it,counting_operations=True,debug_print=False)
        s.write_across_shots(xr,((xb[None,:]>>np.arange(len(xr),dtype=np.uint64)[:,None])&1)==1)
        s.do(P); s.clear_operation_statistics(); S.append(s)
    S[0].do(O);S[1].do(C)
    a=[s.read_across_shots(allq) for s in S]
    bad_q+=int((a[0]!=a[1]).any(axis=0).sum())
    if lb is not None:
        bb=[s.read_across_shots(lb) for s in S]; bad_b+=int((bb[0]!=bb[1]).any(axis=0).sum())
    for i in range(Bt):
        if S[0].read_shot_phase(i)!=S[1].read_shot_phase(i): bad_p+=1
    tof_o+=S[0].operation_statistics().num_toffoli_like; tof_c+=S[1].operation_statistics().num_toffoli_like; n+=Bt
print(f'shots {n} bad_qubit {bad_q} bad_livebit {bad_b} bad_phase {bad_p} | Tof orig {tof_o/n:.4f} cand {tof_c/n:.4f} delta {(tof_c-tof_o)/n:+.4f} | live {live[:12]}{"..." if len(live)>12 else ""}')
