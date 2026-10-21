# DeltaAI (GH200, aarch64): big files on /work/nvme; runs/, data/, logs/ in the repo are links to $DEQ_ROOT.
export DEQ_ROOT=/work/nvme/biqs/mdrieux/deqfm
export HF_HOME=/work/nvme/biqs/mdrieux/hf-cache HF_HUB_OFFLINE=1
export PY=/u/mdrieux/venvs/eqfm/bin/python
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
