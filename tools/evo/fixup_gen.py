"""Schedule-driven generator for a measurement-uncomputed ripple-carry block.
Chain step i: c_i = MAJ(a_i, b_i, c_{i-1}) into a free ancilla; b_i qubit is left holding the sum s_i.
Ops: ('c',i,anc) compute; ('mf',i,bit) measure free (pred alive); ('md',i,bit) measure deferred (pending);
     ('clear',i,bit,ancs) apply pending fixup i under bit: recompute c_{p+1}..c_{i-2} into ancs from floor p
       (p = highest alive carry < i-1, or data for c0), CCZ fixup, apply other pending whose pred is now alive,
       uncompute recomputed carries free (HMR into scratch bit); ('raw',[lines]) passthrough."""
class Gen:
    def __init__(s,a,b,zbits,c0prep,scratch='b1'):
        s.a,s.b,s.zbits=a,b,zbits  # per carry: a qubit, b qubit (holds sum after), pending Z bit or None
        s.c0prep=c0prep            # function(anc)->lines computing c0 into anc (data-only carry-in)
        s.loc={}                   # carry -> ancilla
        s.pending={}               # carry -> bit
        s.scratch=scratch; s.out=[]
    def emit(s,*ls): s.out+=ls
    def step(s,i,anc,zbit=True):
        a,b=s.a[i],s.b[i]
        if i==0:
            s.emit(*s.c0prep(anc))
        else:
            c=s.loc[i-1]
            s.emit(f'CX q{c} q{a}',f'CX q{c} q{b}',f'CCX q{a} q{b} q{anc}',f'CX q{c} q{anc}')
        if zbit and s.zbits[i]: s.emit(f'PUSH_CONDITION if {s.zbits[i]}',f'Z q{anc}','POP_CONDITION')
        if i>0: s.emit(f'CX q{c} q{a}',f'CX q{a} q{b}')
        s.loc[i]=anc
    def restep(s,i,anc):
        """recompute c_i when b_i qubit holds the sum s_i: (a^c)(s^1^c) == (a^c)(b^c)"""
        a,b=s.a[i],s.b[i]
        if i==0: s.emit(*s.c0prep(anc)); s.loc[i]=anc; return
        c=s.loc[i-1]
        s.emit(f'X q{b}',f'CX q{c} q{a}',f'CX q{c} q{b}',f'CCX q{a} q{b} q{anc}',f'CX q{c} q{anc}',f'CX q{c} q{a}',f'CX q{c} q{b}',f'X q{b}')
        s.loc[i]=anc
    def free_fix(s,i):
        """phase c_i in terms of a_i, s_i, c_{i-1} (alive)"""
        a,b=s.a[i],s.b[i]
        if i==0: return s.c0fix()
        c=s.loc[i-1]
        return [f'Z q{a}',f'Z q{c}',f'CZ q{a} q{b}',f'CZ q{a} q{c}',f'CZ q{b} q{c}']
    def mfree(s,i,bit):
        anc=s.loc.pop(i)
        s.emit(f'HMR q{anc} {bit}',f'PUSH_CONDITION if {bit}',*s.free_fix(i),'POP_CONDITION')
    def mdef(s,i,bit):
        anc=s.loc.pop(i); s.pending[i]=bit; s.emit(f'HMR q{anc} {bit}')
    def ccz_fix(s,i):
        """phase c_i with c_{i-1} dead, c_{i-2} alive (or i-2==-1: data)"""
        a,b=s.a[i],s.b[i]; a1,b1=s.a[i-1],s.b[i-1]
        pre=[f'CX q{a} q{b}',f'X q{b}',f'Z q{a}',f'CZ q{a} q{b}']
        if i-2>=0:
            c=s.loc[i-2]
            pre+=[f'CZ q{c} q{b}',f'CX q{c} q{a1}',f'X q{b1}',f'CX q{c} q{b1}']
            core=[f'CCZ q{a1} q{b1} q{b}']
            post=[f'CX q{c} q{b1}',f'X q{b1}',f'CX q{c} q{a1}',f'X q{b}',f'CX q{a} q{b}']
        else:
            raise NotImplementedError('c1 via data CCZ')
        return pre+core+post
    def clear(s,i,ancs,recompute_to=None):
        bit=s.pending.pop(i)
        alive=[k for k in s.loc if k<i-1]; p=max(alive) if alive else -1
        d=i-2 if recompute_to is None else recompute_to
        s.emit(f'PUSH_CONDITION if {bit}')
        rec=list(range(p+1,d+1)); assert len(rec)<=len(ancs)
        for k,anc in zip(rec,ancs): s.restep(k,anc)
        # fixup for i
        if i-1 in s.loc: s.emit(*s.free_fix(i))
        else: s.emit(*s.ccz_fix(i))
        # other pending now free
        for j in sorted([j for j in s.pending if j-1 in s.loc or j==0]):
            s.emit(f'PUSH_CONDITION if {s.pending[j]}',*s.free_fix(j),'POP_CONDITION'); s.pending.pop(j)
        for k in reversed(rec): s.mfree(k,s.scratch)
        s.emit('POP_CONDITION')
    def run(s,ops):
        for op in ops:
            if op[0]=='c': s.step(op[1],op[2])
            elif op[0]=='mf': s.mfree(op[1],op[2])
            elif op[0]=='md': s.mdef(op[1],op[2])
            elif op[0]=='clear': s.clear(op[1],op[2],*op[3:])
            elif op[0]=='raw': s.emit(*op[1])
            else: raise ValueError(op)
        return s.out
