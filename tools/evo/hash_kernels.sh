#!/bin/bash
# extracts every zip in dl/k_*/out into out/x_<zipbase>/ (once) and hashes all parts; prints per kernel
D=${SWEEP_DIR:?set SWEEP_DIR=build/evoN/public-sweep}
PY=/home/koki/Documents/kaggle-google-quantum-ai/.venv/bin/python
for k in "$@"; do
  echo "##### $k"
  for z in $D/dl/$k/out/*.zip; do [ -f "$z" ] || continue; x=$D/dl/$k/out/x_$(basename $z .zip); [ -d $x ] || { mkdir -p $x; unzip -q -o "$z" -d $x 2>&1 | tail -1; }; done
  $PY -I $(dirname $0)/hashparts.py $D/dl/$k/out 2>&1 | grep -v "^/home" | sed "s|$D/dl/||"
  ls $D/dl/$k/out | head -20 | tr '\n' ' '; echo
done
