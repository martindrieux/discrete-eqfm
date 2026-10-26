#!/bin/bash
# Smoke tests of the FMLM+ port (fmlmplus/), one GPU:  sbatch -J fp_smoke jobs/gpu.sbatch "bash jobs/smoke_fmlmplus.sh"
# 1 unit tests; 2 tiny model, 25 steps, then resumed to 50 (loss must drop); 3 full recipe size for 60 steps (time per
# step, global batch 512 = 64 x 8 accumulation); 4 evaluation script on that checkpoint (128 samples).
set -x
cd /home/mdrieux/discrete-eqfm && source jobs/env.sh
O=runs/_smoke_fp; C=$DEQ_ROOT/runs/_smoke_fp; rm -rf $O $C ${O}_full ${C}_full
$PY -m pytest tests/test_fmlmplus.py -q || exit 1
T="model.dim=128 model.depth=2 model.heads=4 train.batch_size=16 train.grad_accum=2 train.lr=1e-3 train.warmup=5 train.log_every=5 train.save_every=25 train.keep_every=40 train.num_workers=2"
$PY -u scripts/train_fmlmplus.py $T train.steps=25 out_dir=$O ckpt_dir=$C || exit 1
$PY -u scripts/train_fmlmplus.py $T train.steps=50 out_dir=$O ckpt_dir=$C || exit 1
ls -la $C; cat $O/log.jsonl
$PY - <<PY
import json; r=[json.loads(l) for l in open("$O/log.jsonl")]
print("first", r[0]["loss"], "last", r[-1]["loss"], "steps", [x["step"] for x in r])
assert r[-1]["loss"] < r[0]["loss"], "loss did not decrease"
PY
DEQ_REPORT_MEM=1 $PY -u scripts/train_fmlmplus.py train.steps=60 train.log_every=20 train.save_every=60 out_dir=${O}_full ckpt_dir=${C}_full || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -u scripts/eval_fmlmplus.py ${C}_full/last.pt out=${O}_full/eval.json num=128 batch=64 grid=4x8,1x1,2x1 || exit 1
$PY -u scripts/eval_fmlmplus.py ${C}_full/last.pt out=${O}_full/eval_block.json num=128 batch=64 sampler=block steps=8 || exit 1
