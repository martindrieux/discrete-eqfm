#!/bin/bash
# Extra samplers for the flow maps of jobs/tasks_l12.tsv (the worker already writes eval.json: plain jumps 1, 2, 4, 8; eval_refine.json;
# eval_churn0.8.json). 1024 samples, same seed. Files runs/<name>/l12_*.json. Exit 0 when every output exists.
#   l12_jumps16   : plain jumps, K = 16
#   l12_map_b16p2 : one duration per position, psi = 1 + 16 g^2 (sample_speed_map), K = 4, 8, 16
#   l12_map_b2p1  : the same with psi = 1 + 2 g
cd "$(dirname "$0")/.." && source jobs/${ENV:-env.sh}
NAMES=${NAMES:-"$(for s in "" _s1; do for a in A B; do for o in semigroup lagrangian; do echo -n "L12_${a}_${o}$s "; done; done; done)"}
missing=0
run() { local n=$1 o=runs/$1/$2; shift 2; [ -f $o.json ] && return
  $PY -u scripts/eval_lm.py $DEQ_ROOT/runs/$n/last.pt out=$o.tmp.json "$@" > $o.log 2>&1 && mv $o.tmp.json $o.json || missing=1; }
for n in $NAMES; do
  [ -f runs/$n/DONE ] || { missing=1; continue; }
  run $n l12_jumps 'eval.steps=[1,2,4,8,16]'
  run $n l12_refine sampler=refine threshold=0.9 'eval.steps=[1,2,4,8]'
  run $n l12_map_b16p2 sampler=speedmap beta=16 power=2 'eval.steps=[4,8,16]'
  run $n l12_map_b2p1 sampler=speedmap beta=2 power=1 'eval.steps=[4,8,16]'
done
exit $missing
