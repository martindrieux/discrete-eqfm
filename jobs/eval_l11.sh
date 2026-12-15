#!/bin/bash
# Evaluation of the frozen-speed study (jobs/tasks_l11.tsv) at 5k, 10k and 20k steps: 1024 samples, same seed, files
# runs/<name>/l11_<step>_*.json. At 20k (last.pt) also the full sweep of jobs/eval_l10.sh (files l10_*.json).
#   uniform        : Euler on the decoding-clock grid, K = 32, 128
#   speed2/speed16 : psi = 1 + 2g and psi = 1 + 16 g^2, g from the field itself (off the training policy once it drifts)
#   frozen16       : psi = 1 + 16 g^2, g from the FROZEN start checkpoint (the speed law used in training: on-policy)
#   commit         : g > 0.3 -> one-hot and frozen
cd "$(dirname "$0")/.." && source jobs/${ENV:-env.sh}
NAMES=${NAMES:-"L11_context_cont L11_context_cont_s1 L11_frozen_speed L11_frozen_speed_s1 L11_online_speed L11_online_speed_s1 L11_ema_speed L11_ema_speed_s1"}
FROZEN=$DEQ_ROOT/runs/L1_denoiser_context/last.pt
K2='eval.steps=[32,128]'
missing=0
run() {   # run CKPT OUT ARGS...
  local ck=$1 o=$2; shift 2; [ -f $o.json ] && return
  [ -f $ck ] || { missing=1; return; }
  $PY -u scripts/eval_lm.py $ck out=$o.tmp.json "$@" > $o.log 2>&1 && mv $o.tmp.json $o.json || missing=1
}
for n in $NAMES; do
  for st in 5000 10000 20000; do
    ck=$DEQ_ROOT/runs/$n/step_$(printf %07d $st).pt
    [ $st = 20000 ] && { [ -f runs/$n/DONE ] || { missing=1; continue; }; ck=$DEQ_ROOT/runs/$n/last.pt; }
    o=runs/$n/l11_${st}
    run $ck ${o}_uniform $K2
    run $ck ${o}_speed2 sampler=speed base=1 beta=2 power=1 $K2
    run $ck ${o}_speed16 sampler=speed base=1 beta=16 power=2 $K2
    run $ck ${o}_frozen16 sampler=speed base=1 beta=16 power=2 score=$FROZEN $K2
    run $ck ${o}_commit sampler=adaptive threshold=0.3 when=post flow_map=false $K2
  done
done
NAMES="$NAMES" bash jobs/eval_l10.sh || missing=1
exit $missing
