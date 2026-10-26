"""Generative perplexity and entropy of FMLM+ samples (fmlmplus/), scored by OUR evaluator (deqfm/evaluation.py), in the
output format of scripts/eval_lm.py.

    python scripts/eval_fmlmplus.py CKPT out=results.json [grid=4x8] [threshold=0.999] [fresh=true] [top_k=uniform_budget]
                                    [sampler=refine|block] [steps=128] [num=1024] [batch=128] [seed=1] [ema=true]

sampler=refine (default): their sample_refinement with R rounds x N flow steps for each RxN of `grid` (comma separated,
e.g. grid=1x1,2x1,4x1,4x8); the result is keyed by the number of network evaluations R*N.
sampler=block: their block-diffusion sampler with one block of the whole sequence and `steps` jumps (comma separated).
As their sample_eval: EMA weights, `num` samples drawn as num/batch batches of `batch`, global seed `seed` set once.
Sampled [PAD] tokens (id 50257, absent from GPT-2) are written as <|endoftext|> (50256) before decoding, which is what
the padding of our rows is; `pad_frac` reports how many there were.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from deqfm.evaluation import text_metrics
from fmlmplus.sample import sample_block_diffusion, sample_refinement
from fmlmplus.train import EOS, PAD, load_ema_model


def main():
    src = sys.argv[1]
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    num, batch, seed = int(opts.get("num", 1024)), int(opts.get("batch", 128)), int(opts.get("seed", 1))
    sampler = opts.get("sampler", "refine")
    threshold = float(opts.get("threshold", 0.999))
    fresh = opts.get("fresh", "true") == "true"
    top_k = opts.get("top_k", "uniform_budget")
    top_k = top_k if top_k == "uniform_budget" else int(top_k)
    model, ckpt = load_ema_model(src, device) if opts.get("ema", "true") == "true" else (None, None)
    if model is None:                       # raw weights instead of the EMA
        from fmlmplus.model import build_model
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        model = build_model(ckpt["cfg"]["model"], ckpt["vocab_size"], ckpt["seq_len"])
        model.load_state_dict(ckpt["model"])
        model = model.to(device).eval().requires_grad_(False)
    V, L = ckpt["vocab_size"], ckpt["seq_len"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    if sampler == "refine":
        settings = [tuple(int(v) for v in g.split("x")) for g in opts.get("grid", "4x8").split(",")]
    else:
        settings = [(1, int(v)) for v in opts.get("steps", "128").split(",")]
    nfes = [r * n for r, n in settings]
    assert len(set(nfes)) == len(nfes), "two settings with the same number of evaluations: run them separately"
    result = {"source": src, "sampler": sampler, "opts": opts, "train_step": ckpt["step"], "fmlm_plus": True,
              "steps": {}}
    for (rounds, flow_steps), nfe in zip(settings, nfes):
        torch.manual_seed(seed)             # each setting sees the same random stream, as a separate run of theirs
        tic = time.time()
        out = []
        for i in range(0, num, batch):
            b = min(batch, num - i)
            if sampler == "refine":
                x = sample_refinement(model, b, L, V, rounds=rounds, flow_steps=flow_steps, threshold=threshold,
                                      top_k=top_k, fresh_noise=fresh, device=device)
            else:
                x = sample_block_diffusion(model, b, L, V, block_length=L, steps_per_block=flow_steps, device=device)
            out.append(x.cpu())
        tokens = torch.cat(out)
        pad_frac = (tokens == PAD).float().mean().item()
        tokens = torch.where(tokens == PAD, torch.full_like(tokens, EOS), tokens)
        m, texts = text_metrics(tokens, tok, "gpt2-large", device)
        m.update(seconds=time.time() - tic, rounds=rounds, flow_steps=flow_steps, pad_frac=pad_frac,
                 threshold=threshold if sampler == "refine" else None)
        result["steps"][str(nfe)] = m
        result.setdefault("samples", {})[str(nfe)] = texts[:4]
        print(f"{rounds} x {flow_steps} = {nfe:>4d} evaluations | gen ppl {m['gen_ppl']:.2f} | "
              f"entropy {m['entropy']:.3f} | pad {pad_frac:.4f} | {m['seconds']:.0f} s", flush=True)
        if "out" in opts:
            os.makedirs(os.path.dirname(os.path.abspath(opts["out"])), exist_ok=True)
            with open(opts["out"], "w") as f:
                json.dump(result, f, indent=1)
    print(json.dumps(result["steps"], indent=1))


if __name__ == "__main__":
    main()
