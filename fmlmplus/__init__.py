"""Port of FMLM+ ("Posterior Refinement", arXiv 2606.24773, github.com/MananAg007/posterior-refinement, Apache-2.0)
for TinyStories: their DiT (model.py), their training loss and loop (train.py), their samplers (sample.py).
Self-contained: nothing here imports deqfm except the evaluator in scripts/eval_fmlmplus.py."""
try:
    import nb  # noqa: F401  experiment tracker; optional
except Exception:  # noqa: BLE001
    class nb:  # stand-in with the one decorator used here
        core = staticmethod(lambda f: f)
        start = None
