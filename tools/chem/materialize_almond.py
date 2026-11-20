"""Materialize almondlabs chem dfthcsos dir from TB base + notebook-embedded patches.
Parses the notebook with json+ast (literal_eval only); never executes notebook code.
usage: python -I materialize_almond.py NOTEBOOK BASE_DFTHCSOS OUT_DFTHCSOS"""
import ast, base64, hashlib, json, os, shutil, struct, sys, zipfile, zlib

nb_path, base, out = sys.argv[1:4]
nb = json.load(open(nb_path))
want = {"CHEM_W_B85", "CHEM_H2I_B85", "CHEM_WORD_PATCHES", "CHEM_REPLACED_LOADERS_B85", "CARRIED", "UPSTREAM_CARRIED"}
V = {}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    try:
        tree = ast.parse("".join(c["source"]))
    except SyntaxError:
        continue
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            n = node.targets[0].id
            if n in want:
                V[n] = ast.literal_eval(node.value)
assert set(V) == want, set(V) ^ want
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
for rel, h in V["UPSTREAM_CARRIED"].items():
    if rel.startswith("dfthcsos/"):
        assert sha(os.path.join(base, rel[9:])) == h, rel
os.makedirs(out, exist_ok=True)
for f in os.listdir(base):
    shutil.copyfile(os.path.join(base, f), os.path.join(out, f))
for k, b in V["CHEM_REPLACED_LOADERS_B85"].items():
    open(os.path.join(out, f"angle_k_{int(k)}.kmb"), "wb").write(zlib.decompress(base64.b85decode(b)))
w_raw = zlib.decompress(base64.b85decode(V["CHEM_W_B85"]))
h_raw = zlib.decompress(base64.b85decode(V["CHEM_H2I_B85"]))
src = os.path.join(base, "submission.npz"); dst = os.path.join(out, "submission.npz")
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst + ".tmp", "w") as zout:
    for name in sorted(zin.namelist()):
        data = bytearray(zin.read(name))
        assert data[:6] == b"\x93NUMPY"
        vmaj = data[6]
        hlen = struct.unpack_from("<H", data, 8)[0] if vmaj == 1 else struct.unpack_from("<I", data, 8)[0]
        off = (10 if vmaj == 1 else 12) + hlen
        if name == "W.npy":
            assert len(data) - off == len(w_raw); data[off:] = w_raw
        elif name == "H2_I.npy":
            assert len(data) - off == len(h_raw); data[off:] = h_raw
        elif name == "angle_words.npy":
            isz = (len(data) - off) // (1219 * 75)
            assert (len(data) - off) == isz * 1219 * 75
            for r, c, val in V["CHEM_WORD_PATCHES"]:
                struct.pack_into("<i" if isz == 4 else "<q", data, off + (r * 75 + c) * isz, int(val))
        zi = zipfile.ZipInfo(filename=name, date_time=(1980, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_STORED
        zi.external_attr = 0o600 << 16
        zout.writestr(zi, bytes(data))
os.replace(dst + ".tmp", dst)
bad = [rel for rel, h in V["CARRIED"].items() if rel.startswith("dfthcsos/") and sha(os.path.join(out, rel[9:])) != h]
print("patches:", len(V["CHEM_WORD_PATCHES"]), "loaders:", sorted(V["CHEM_REPLACED_LOADERS_B85"]))
print("CARRIED mismatches:", bad)
sys.exit(1 if bad else 0)
