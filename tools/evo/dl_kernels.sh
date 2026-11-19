#!/bin/bash
# downloads kernel outputs + sources into dl/k_<owner>_<slug>/ (untrusted, never executed)
D=${SWEEP_DIR:?set SWEEP_DIR=build/evoN/public-sweep}/dl
for ref in "$@"; do
  n=k_$(echo $ref | tr '/' '_'); mkdir -p $D/$n/out $D/$n/src
  echo "=== $ref $(date -u +%H:%M:%S)"
  kaggle kernels output $ref -p $D/$n/out -q 2>&1 | tail -3
  kaggle kernels pull $ref -p $D/$n/src -m 2>&1 | tail -2
  du -sh $D/$n/out | tail -1
done
echo DONE $(date -u +%H:%M:%S)
