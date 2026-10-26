"""FMLM+ recipe of Posterior Refinement (arXiv 2606.24773) on TinyStories, ported in fmlmplus/ (see fmlmplus/train.py).

    python scripts/train_fmlmplus.py out_dir=runs/NAME [key=value ...]           (one GPU: grad_accum 8)
    accelerate launch --multi_gpu --num_processes 4 scripts/train_fmlmplus.py train.grad_accum=2 ...
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fmlmplus.train import main

if __name__ == "__main__":
    main()
