#!/bin/bash
# Matched sampler sweep of the per-position-time study (jobs/tasks_l10.tsv): the same samplers, budgets K, 1024 samples and
# sampling seed for every field, all written now (files runs/<name>/l10_*.json), so that no row mixes code versions.
# A field whose run is not DONE is skipped; outputs that exist are kept. Exit 0 when every output exists, 1 otherwise.
#   l10_uniform     : Euler on the decoding-clock grid (sample_grid, flow_map false) = speed law with beta 0, K = 8, 32, 128, 1024
#   l10_speed_*     : per position du^l/ds = psi(g^l), g^l = max_v D(x)^l_v, psi = base + beta g^power (sample_speed_clock)
#   l10_commit_h*   : binary law: g^l > h -> one-hot, frozen; the others follow the grid (sample_adaptive, flow_map false)
cd "$(dirname "$0")/.." && source jobs/${ENV:-env.sh}
NAMES=${NAMES:-"F_field_timefree L1_denoiser_control L1_denoiser_control_s1 L1_denoiser_context L1_denoiser_context_s1 L10_denoiser_indep L10_denoiser_indep_s1"}
LAWS=("1 1 1" "1 2 1" "1 4 1" "1 8 1" "1 16 2" "0.75 4 1" "0.75 1024 16")
K3='eval.steps=[8,32,128]'
missing=0
run() {   # run NAME OUT ARGS...
  local n=$1 o=runs/$1/$2; shift 2; [ -f $o.json ] && return
  $PY -u scripts/eval_lm.py $DEQ_ROOT/runs/$n/last.pt out=$o.tmp.json "$@" > $o.log 2>&1 && mv $o.tmp.json $o.json || missing=1
}
for n in $NAMES; do
  [ -f runs/$n/DONE ] || { missing=1; continue; }
  run $n l10_uniform 'eval.steps=[8,32,128,1024]'
  for law in "${LAWS[@]}"; do set -- $law; run $n l10_speed_b$1_beta$2_p$3 sampler=speed base=$1 beta=$2 power=$3 $K3; done
  for h in 0.3 0.5 0.7; do run $n l10_commit_h$h sampler=adaptive threshold=$h when=post flow_map=false $K3; done
done
exit $missing
