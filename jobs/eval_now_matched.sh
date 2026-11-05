#!/bin/bash
# The current EMA weights (last.pt) of a run in training, under the two fixed samplers of eval_kept.sh; the training
# step is in the output (train_step).   bash jobs/eval_now_matched.sh NAME...   outputs runs/NAME/at_<step>_*.json
cd ~/discrete-eqfm && source jobs/env.sh
for n in "$@"; do ck=$DEQ_ROOT/runs/$n/snap.pt; cp $DEQ_ROOT/runs/$n/last.pt $ck
  s=$($PY -c "import torch; print(torch.load('$ck', map_location='cpu', weights_only=False)['step'])"); o=runs/$n/at_${s}
  $PY -u scripts/eval_lm.py $ck out=${o}_rounds_c0.5.json 'eval.steps=[8,32]' sampler=refine threshold=0.999 noise_scale=0.5 > ${o}_rounds_c0.5.log 2>&1
  $PY -u scripts/eval_lm.py $ck out=${o}_keep0.75_c1.0.json 'eval.steps=[8,32]' sampler=remask threshold=0.999 noise_scale=1.0 keep=0.75 > ${o}_keep0.75_c1.0.log 2>&1
  rm -f $ck; done
