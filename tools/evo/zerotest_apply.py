import json, sys
P=json.load(open(sys.argv[4] if len(sys.argv)>4 else __import__('os').path.join(__import__('os').path.dirname(__file__),'zerotest_plans.json'))); sel=set(int(x) for x in sys.argv[3].split(',')) if len(sys.argv)>3 and sys.argv[3]!='all' else None
dele=set(); ins={}
for p in P:
    if sel is not None and p['site'] not in sel: continue
    T=p['triple']; xs=[f'X {q}' for q,v in zip(T,p['v0']) if v==0]
    if p['kind']=='flag':
        t=p['tmp']; body=xs+[f'R {t}',f'CCX {T[0]} {T[1]} {t}',f'CCX {t} {T[2]} q889',f'HMR {t} b49782',f'CZ {T[0]} {T[1]} if b49782']+xs
    else:
        bk=p['keep'][0].split()[2]; body=xs+[f'CCZ {T[0]} {T[1]} {T[2]} if {bk}']+xs
    for ln in range(p['x0'],p['x1']+1): dele.add(ln)
    ins[p['ins_after']]=body
    p['_keepR']=True
nd=ni=0; tof=0
with open(sys.argv[1]) as fi, open(sys.argv[2],'w') as fo:
    for ln,l in enumerate(fi,1):
        if ln in dele:
            op=l.split()[0]
            if op=='R' or (op=='HMR' and 'b49782' not in l): fo.write(l)
            else:
                nd+=1; tof-= op in ('CCX','CCZ')
        else: fo.write(l)
        if ln in ins:
            for x in ins[ln]: fo.write(x+'\n'); ni+=1; tof+= x.split()[0] in ('CCX','CCZ')
print('deleted',nd,'inserted',ni,'toffoli delta',tof)
