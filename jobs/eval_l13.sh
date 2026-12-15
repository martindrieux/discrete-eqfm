#!/bin/bash
# Evaluation of the long map-B run at its kept checkpoints (50k, 100k, 150k, 200k): plain jumps and FMLM stochastic jumps
# (churn 0.8) at K = 1, 2, 4, 8; 1024 samples, same seed as every earlier table. Files runs/<name>/l13_<step>_*.json.
cd "$(dirname "$0")/.." && source jobs/${ENV:-env.sh}
n=${NAME:-L13_B_semigroup_long}; missing=0
for st in 50000 100000 150000 200000; do
  ck=$DEQ_ROOT/runs/$n/step_$(printf %07d $st).pt
  [ -f $ck ] || { missing=1; continue; }
  for s in jumps churn; do o=runs/$n/l13_${st}_$s; [ -f $o.json ] && continue
    a=""; [ $s = churn ] && a="churn=0.8"
    $PY -u scripts/eval_lm.py $ck out=$o.tmp.json $a 'eval.steps=[1,2,4,8]' > $o.log 2>&1 && mv $o.tmp.json $o.json || missing=1
  done
done
exit $missing
