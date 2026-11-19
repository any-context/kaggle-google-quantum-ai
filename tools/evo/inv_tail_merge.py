# merges our evo24 final-tail port (P24 vs d0227f3c) onto ecf908fe (both kmx text); inputs are our own text conversions
import sys
new=open(__import__('os').environ.get('TAIL_NEW','build/evo24/inv-fixups-port/new.kmx')).read().split('\n')
p24=open(sys.argv[1]).read().split('\n'); ecf=open(sys.argv[2]).read().split('\n')
# find common prefix/suffix between new and p24
a=0
while new[a]==p24[a]: a+=1
b=0
while new[-1-b]==p24[-1-b]: b+=1
print('p24 vs d0227f3c: region new[%d:%d] -> p24[%d:%d]'%(a,len(new)-b,a,len(p24)-b))
off=len(ecf)-len(new)
ra,rb=a+off,len(new)-b+off
print('offset',off,'ecf region identical to d0227f3c region:', ecf[ra:rb]==new[a:len(new)-b], 'suffix identical:', ecf[rb:]==new[len(new)-b:])
# check ecf differs from new only before a
c=0
while ecf[-1-c]==new[-1-c]: c+=1
print('ecf/new common suffix lines', c, 'needed >=', len(new)-a)
out=ecf[:ra]+p24[a:len(p24)-b]+ecf[rb:]
open(sys.argv[3],'w').write('\n'.join(out)); print('wrote', len(out))
