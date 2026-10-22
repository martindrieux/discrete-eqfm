#!/bin/bash
# Eval only: adaptive-speed sampler with the told time lagging the grid, tau^{-1}(max(0, k/K - lag)), on told-time toy runs.
cd /u/mdrieux/discrete-eqfm && source jobs/env_delta.sh
for r in "$@"; do
  $PY scripts/eval_conf_rate.py runs/$r/last.pt out=runs/$r/eval_lag.json K=8,16,32,256 beta= lam=4 s_max=4 speed_beta=0,1,4,16 lag=0.05,0.1,0.2 > runs/$r/eval_lag.log 2>&1 && echo "$r ok" &
done; wait
