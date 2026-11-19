#!/usr/bin/env python3
"""hashparts.py <dir>...: sha256 (12 hex) of every circuit-like file under dir, compared with P22 parts. Pure hashing, no execution."""
import hashlib, os, sys, zipfile
P22 = {"4471b4933c18": "dqi public 4471b493 (=P24 re-emit, 366,198)", "d538b4822698": "dqi P26 BASE (366,054)", "faa46dec0ef1": "invsqrt P26 BASE (74378.222)", "cb678e48cc2a": "dfthcsos P26 dir (base loaders+6ef06081)", "6ef06081cb9c": "chem npz manvender 6ef06081 (P26)", "ecf908fec987": "invsqrt maoxin ecf908fe (74383.70)", "e39b1396": "dqi boristown e39b1396 (3.452555e11)", "f7841eb4": "invsqrt manvender f7841eb4 (74405.66)", "f28fcb6d": "dfthcsos mwc dir (+6ef0, same cost)", "090009609ee6": "invsqrt asterios (75170)", "5ea23cc0": "chem npz marculera (worse)", "b40ac6c6": "dqi alexahern v57", "4560ac0c": "invsqrt ahoirg K6 46Q", "f56b04c71389": "dqi goodpjw2008 swap-collapse f56b04c7 (4471b493 -24)", "acc7b9c86b4f": "invsqrt maoxin acc7b9c8 (74361.67)", "8d1d39d300ae": "dqi P24 BASE (366,198)", "8a1bda64": "dqi atakan 8a1bda64 (3.46400e11)", "703843d3": "chem npz atakan refit (worse)", "a73b25d2": "chem npz maoxin (294,643,137 worse)", "0b90a18a": "dfthcsos dir mwc (== base cost)", "58cc7c27": "dfthcsos atakan dir", "6d7f380b": "dfthcsos balram dir", "ff3a6edb": "chem npz alexahern resave (== base)", "695e3c7f1ac3": "invsqrt P23 (own tail port on d0227f3c, 74400.25)", "f3c3f281ee72": "dqi P23 (ozertuu e208d350 + our 16 products)", "d0227f3c548a": "invsqrt maoxin d0227f3c (74405.67)", "e208d3507475": "dqi ozertuu e208d350 (3.45253e11)", "35fa5ef9a2bf": "dqi ratnachand 35fa5ef9 (3.46305e11)", "4d63be3d5c26": "chem npz Leo Tang (== base)", "7aa286acc9e9": "dfthcsos dir Leo Tang 15 loaders (== base)", "ccc2ab84": "dqi P13 maoxin v27 stack (old)", "f2cdab0b": "invsqrt P13 44Q (old)", "f6e12f02": "chem P13 f6e12f02 (old)", "15a4b740": "dqi ozertuu 15a4b740 (70.78633, static 366216)", "40294f00": "dqi balram 40294f00 (3.46041e11)", "f05297b4": "chem balram Asterios refit (worse)", "52078347c0f7": "invsqrt P22 (own 10ffe4ee, 74469.05)", "5f901c556caf": "dqi P22 (boristown)", "58f566e27265": "dfthcsos P22 (Leo Tang)",
       "864f81cd2048": "invsqrt P20 (maoxin 74490.95)", "fd7d6925": "invsqrt P21", "3dd4e998": "dqi P19", "66b4f18b": "dqi balram P14",
       "575b043f": "dqi Grant (worse)", "957d6733": "dqi manwithacat P18", "0af21cb8": "invsqrt maoxin v27 (74797)", "563d0583": "invsqrt kawh (74560.9)", "485da015": "invsqrt aditya (74490.968)"}
def h(p):
    s = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): s.update(c)
    return s.hexdigest()
def hdir(d, names):
    s = hashlib.sha256()
    for n in sorted(names):
        s.update(n.encode()); s.update(h(os.path.join(d, n)).encode())
    return s.hexdigest()
def tag(x):
    for k, v in P22.items():
        if x.startswith(k): return v
    return "NEW"
for root in sys.argv[1:]:
    for d, dirs, files in os.walk(root):
        ang = [f for f in files if f.startswith('angle_k_') and f.endswith('.kmb')]
        if ang:
            x = hdir(d, files); print(f"{x[:12]} {tag(x):36s} dfthcsos[{len(ang)}+{len(files)-len(ang)}] {d}")
        for f in files:
            p = os.path.join(d, f); sz = os.path.getsize(p)
            if f.endswith(('.kmb', '.kmx', '.npz', '.kmb.xz', '.kmx.gz')) and not f.startswith('angle_k_'):
                x = h(p); print(f"{x[:12]} {tag(x):36s} {sz:11d} {p}")
            elif f.endswith('.zip'):
                try:
                    with zipfile.ZipFile(p) as z: names = [i.filename for i in z.infolist()]
                    print(f"ZIP {p}: {len(names)} members: {[n for n in names if n.endswith(('.kmb','.kmx','.npz'))][:12]}")
                except Exception as e: print("ZIP?", p, e)
