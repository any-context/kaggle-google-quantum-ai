import sys
# locate the goodpjw2008 swap-collapse sites in p24.kmx (op idx 0-based after REGISTER/APPEND lines), dump the 72-line blocks
E1=[(21597368,21597439,'CX q816 q852','CX q839 q863'),(45343176,45343247,'CX q828 q852','CX q827 q863')]
want={}
for a,b,_,_ in E1:
    for i in range(a-20,b+21): want[i]=None
op=-1; nhead=0
with open(sys.argv[1]) as f:
    for line in f:
        if line.startswith(('APPEND_TO_REGISTER','REGISTER')): nhead+=1; continue
        op+=1
        if op in want: want[op]=line.rstrip()
        if op>45343300: break
print('header lines', nhead)
for a,b,fl,ll in E1:
    print('site',a,b, want[a]==fl, want[b]==ll)
    for i in range(a-20,b+21): print(i, want[i])
