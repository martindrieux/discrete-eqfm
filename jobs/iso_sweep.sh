#!/bin/bash
# Iso-entropy sweep of one network (jobs/iso_sweep.sbatch): every sampler at every knob value, 4096 samples, sampling seed 1
# (the same initial noise for every network), per-sample judge NLL and entropy. Files runs/<name>/iso/<sampler>_<knob>.json;
# existing files are kept. Knob: logit temperature T (probabilities ∝ p^(1/T) at every network call) for K >= 2; for
# K = 1 of a flow map T cannot move the argmax of one whole jump, so the knob is the initial noise scale c (x ~ N(0, c^2 I)).
#   bash jobs/iso_sweep.sh NAME CKPT field|map
cd "$(dirname "$0")/.." && source jobs/${ENV:-env.sh}
n=$1; ck=$2; kind=$3; o=runs/$n/iso; mkdir -p $o; missing=0
TS="0.8 0.85 0.9 0.95 1.0 1.05 1.1 1.15 1.2"; CS="0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2"
run() { local f=$o/$1.json; shift; [ -f $f ] && return
  $PY -u scripts/eval_lm.py $ck out=${f%.json}.tmp.json eval.num=4096 per_sample=true "$@" > ${f%.json}.log 2>&1 && mv ${f%.json}.tmp.json $f || missing=1; }
if [ $kind = field ]; then
  for T in $TS; do
    run uniform_T$T logit_temp=$T 'eval.steps=[32,128]'
    run speed16_T$T logit_temp=$T sampler=speed base=1 beta=16 power=2 'eval.steps=[32,128]'
    run commit_T$T logit_temp=$T sampler=adaptive threshold=0.3 when=post flow_map=false 'eval.steps=[32,128]'
  done
else
  for T in $TS; do
    run jumps_T$T logit_temp=$T 'eval.steps=[2,4,8]'
    run churn_T$T logit_temp=$T churn=0.8 'eval.steps=[2,4,8]'
  done
  for c in $CS; do run jumps1_c$c noise_scale=$c 'eval.steps=[1]'; done
fi
exit $missing
