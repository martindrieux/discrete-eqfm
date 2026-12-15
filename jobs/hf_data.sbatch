#!/bin/bash
#SBATCH -p preempt --qos=preempt_qos --gres=gpu:1 -c 4 --mem=16G --time=3:00:00 --requeue
#SBATCH -J hfdata -o logs/%x-%j.out
# Upload data files of $DEQ_ROOT/data to the private repo mdrieux/discrete-eqfm-checkpoints under data/ (for other clusters).
#   sbatch jobs/hf_data.sbatch lm1b_train.bin lm1b_train.bin.json
cd ~/discrete-eqfm && source jobs/env.sh
export HF_TOKEN=$(cat ~/.cache/huggingface/token) HF_HUB_DISABLE_XET=0
for try in 1 2 3 4 5; do
  $PY - "$@" <<'PY' && exit 0
import os, sys
from huggingface_hub import HfApi
api = HfApi()
for f in sys.argv[1:]:
    p = os.path.join(os.environ["DEQ_ROOT"], "data", f)
    print(f, os.path.getsize(p), flush=True)
    api.upload_file(path_or_fileobj=p, path_in_repo=f"data/{f}", repo_id="mdrieux/discrete-eqfm-checkpoints",
                    repo_type="model", commit_message=f"data/{f}")
print("uploaded")
PY
  echo "attempt $try failed"; sleep 120
done
exit 1
