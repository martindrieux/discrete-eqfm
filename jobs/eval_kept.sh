#!/bin/bash
# Kept checkpoints (step_*.pt) of a run under two fixed samplers, so that runs are compared at the same training step.
#   bash jobs/eval_kept.sh NAME...   outputs runs/NAME/kept_<step>_<sampler>.json
cd ~/discrete-eqfm && source jobs/env.sh
for n in "$@"; do for ck in $DEQ_ROOT/runs/$n/step_*.pt; do [ -f $ck ] || continue
  s=$(basename $ck .pt | sed 's/step_0*//'); o=runs/$n/kept_${s}
  [ -f ${o}_rounds_c0.5.json ] || $PY -u scripts/eval_lm.py $ck out=${o}_rounds_c0.5.tmp.json 'eval.steps=[8,32]' sampler=refine threshold=0.999 noise_scale=0.5 > ${o}_rounds_c0.5.log 2>&1 && mv ${o}_rounds_c0.5.tmp.json ${o}_rounds_c0.5.json
  [ -f ${o}_keep0.75_c1.0.json ] || $PY -u scripts/eval_lm.py $ck out=${o}_keep0.75_c1.0.tmp.json 'eval.steps=[8,32]' sampler=remask threshold=0.999 noise_scale=1.0 keep=0.75 > ${o}_keep0.75_c1.0.log 2>&1 && mv ${o}_keep0.75_c1.0.tmp.json ${o}_keep0.75_c1.0.json
done; ls $DEQ_ROOT/runs/$n/; done
