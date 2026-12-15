# Sourced by every job. Picks the cluster from DEQ_CLUSTER if set, else from the host name (orchard-* = Orchard).
if [ -z "${DEQ_CLUSTER:-}" ]; then
  case "$(hostname)" in
    orchard-*) DEQ_CLUSTER=orchard ;;
    *) DEQ_CLUSTER=babel ;;
  esac
fi
if [ "$DEQ_CLUSTER" = orchard ]; then
  # Orchard (CMU GPU cloud): everything lives in home; venv ~/venvs/eqfm; compute-node internet not assumed,
  # so Hugging Face reads the cache filled from the login node (Xet off: the legacy id gpt2-large fails with Xet).
  source $HOME/venvs/eqfm/bin/activate
  export DEQ_ROOT=$HOME/deqfm
  export HF_HOME=$HOME/.cache/huggingface HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
  export PY=$HOME/venvs/eqfm/bin/python
  export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
else
# Babel. Big files live on /data/user_data (compute nodes only); the repo and small logs live in home.
export DEQ_ROOT=/data/user_data/mdrieux/deqfm
export HF_HOME=$DEQ_ROOT/hf
export PY=/home/mdrieux/discrete-eqfm/.venv/bin/python
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
fi
