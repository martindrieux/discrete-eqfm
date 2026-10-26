#!/bin/bash
# Final checkpoint (last.pt of a DONE run) under the two fixed samplers of eval_kept.sh / eval_at_step.sh.
#   bash jobs/eval_final.sh NAME...   outputs runs/NAME/at_<train_step>_<sampler>.json
cd ~/discrete-eqfm && source jobs/env.sh
for n in "$@"; do ck=$DEQ_ROOT/runs/$n/last.pt; [ -f runs/$n/DONE ] || continue
  s=$(tail -1 runs/$n/log.jsonl | grep -oE '"step": [0-9]+' | grep -oE '[0-9]+$'); o=runs/$n/at_${s}
  [ -f ${o}_rounds_c0.5.json ] || $PY -u scripts/eval_lm.py $ck out=${o}_rounds_c0.5.tmp.json 'eval.steps=[8,32]' sampler=refine threshold=0.999 noise_scale=0.5 > ${o}_rounds_c0.5.log 2>&1 && mv ${o}_rounds_c0.5.tmp.json ${o}_rounds_c0.5.json
  [ -f ${o}_keep0.75_c1.0.json ] || $PY -u scripts/eval_lm.py $ck out=${o}_keep0.75_c1.0.tmp.json 'eval.steps=[8,32]' sampler=remask threshold=0.999 noise_scale=1.0 keep=0.75 > ${o}_keep0.75_c1.0.log 2>&1 && mv ${o}_keep0.75_c1.0.tmp.json ${o}_keep0.75_c1.0.json
done
