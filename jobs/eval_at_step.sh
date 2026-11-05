#!/bin/bash
# Waits until last.pt of a run in training is at exactly step M, copies it, and evaluates the copy under the two fixed
# samplers of eval_kept.sh (runs compared at the same step).   bash jobs/eval_at_step.sh NAME M
cd ~/discrete-eqfm && source jobs/env.sh
n=$1; M=$2; ck=$DEQ_ROOT/runs/$n/last.pt; snap=$DEQ_ROOT/runs/$n/snap_$M.pt; seen=0
while true; do
  t=$(stat -c %Y $ck 2>/dev/null || echo 0)
  if [ $t != $seen ]; then seen=$t; sleep 20; cp $ck $snap
    s=$($PY -c "import torch; print(torch.load('$snap', map_location='cpu', weights_only=False)['step'])")
    [ "$s" = "$M" ] && break
    [ "$s" -gt "$M" ] && { echo "missed: last.pt at $s > $M"; rm -f $snap; exit 1; }
  fi; sleep 60; done
o=runs/$n/at_${M}
$PY -u scripts/eval_lm.py $snap out=${o}_rounds_c0.5.json 'eval.steps=[8,32]' sampler=refine threshold=0.999 noise_scale=0.5 > ${o}_rounds_c0.5.log 2>&1
$PY -u scripts/eval_lm.py $snap out=${o}_keep0.75_c1.0.json 'eval.steps=[8,32]' sampler=remask threshold=0.999 noise_scale=1.0 keep=0.75 > ${o}_keep0.75_c1.0.log 2>&1
rm -f $snap
