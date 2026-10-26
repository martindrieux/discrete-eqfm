#!/bin/bash
# Kept checkpoints of a ported-FMLM+ run under their posterior-refinement sampler, one file per rounds x flow steps.
#   bash jobs/eval_fp_kept.sh NAME STEP   outputs runs/NAME/fp_<step>_<RxN>.json
cd ~/discrete-eqfm && source jobs/env.sh
n=$1; s=$2; ck=$DEQ_ROOT/runs/$n/step_$(printf %07d $s).pt
for g in 4x8 2x4 32x1 8x1; do o=runs/$n/fp_${s}_$g
  [ -f $o.json ] || $PY -u scripts/eval_fmlmplus.py $ck out=$o.tmp.json grid=$g threshold=0.999 > $o.log 2>&1 && mv $o.tmp.json $o.json
done
