"""Perplexity at fixed entropy, from logit-temperature sweeps (scripts/eval_lm.py logit_temp=T per_sample=true).

    python scripts/iso_entropy.py OUT.md 'runs/*/iso_*.json' [--targets 4.10,4.13,4.20,4.31] [--boot 1000] [--plot OUT.png]

Every json file is one (network, sampler, K, knob) point (knob: logit_temp T, or noise_scale c for one-jump maps): it must hold `steps[K]` with per-sample `each_nll`,
`each_ntok`, `each_entropy` and opts.logit_temp. Files are grouped by (source checkpoint, sampler options except
logit_temp and out, K). Within a group, the points sorted by entropy H_T define a curve; the perplexity at a target
entropy H* is the linear interpolation of log perplexity in H between the two measured points that bracket H*
(never extrapolated: "n.r." when H* is outside the measured range).
Standard error: paired bootstrap over samples. Sample i has the same initial noise at every T (same seed, same
batches), so one resampled index set is applied to every T of the group, and the whole interpolation is redone.
"""
import argparse, glob, json, math, os, random
from collections import defaultdict


def group_key(d):
    o = {k: v for k, v in d["opts"].items() if k not in ("logit_temp", "noise_scale", "out", "per_sample")}
    return d["source"], json.dumps(o, sort_keys=True)


def point(nll, ntok, ent, idx):
    H = sum(ent[i] for i in idx) / len(idx)
    ppl = math.exp(sum(nll[i] for i in idx) / sum(ntok[i] for i in idx))
    return H, ppl


def interp(pts, h):
    """pts: [(H, ppl)] sorted by H. log-linear interpolation of ppl at H = h, None outside the range."""
    for (h0, p0), (h1, p1) in zip(pts[:-1], pts[1:]):
        if h0 <= h <= h1 and h1 > h0:
            w = (h - h0) / (h1 - h0)
            return math.exp((1 - w) * math.log(p0) + w * math.log(p1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--targets", default="4.10,4.13,4.20,4.31")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    targets = [float(x) for x in a.targets.split(",")]
    groups = defaultdict(lambda: defaultdict(dict))      # (src, opts) -> K -> T -> arrays
    for pat in a.patterns:
        for f in glob.glob(pat):
            if f.endswith(".tmp.json"):
                continue
            d = json.load(open(f))
            T = float(d["opts"].get("logit_temp", d["opts"].get("noise_scale", 1.0)))   # the knob of the sweep
            for K, s in d["steps"].items():
                if isinstance(s, dict) and "each_nll" in s:
                    groups[group_key(d)][K][T] = (s["each_nll"], s["each_ntok"], s["each_entropy"], s["gen_ppl"], s["entropy"])
    rng = random.Random(0)
    rows, curves = [], []
    for (src, opts), byK in sorted(groups.items()):
        for K, byT in sorted(byK.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
            Ts = sorted(byT)
            n = min(len(byT[T][0]) for T in Ts)
            full = list(range(n))
            pts = sorted(point(*byT[T][:3], full) + (T,) for T in Ts)
            curves.append((src, opts, K, pts))
            est = {h: interp([(p[0], p[1]) for p in pts], h) for h in targets}
            boots = {h: [] for h in targets}
            for _ in range(a.boot):
                idx = [rng.randrange(n) for _ in range(n)]
                bp = sorted(point(*byT[T][:3], idx) for T in Ts)
                for h in targets:
                    v = interp(bp, h)
                    if v is not None:
                        boots[h].append(v)
            cells = []
            for h in targets:
                if est[h] is None:
                    cells.append("n.r.")
                else:
                    b = boots[h]
                    m = sum(b) / len(b)
                    se = math.sqrt(sum((x - m) ** 2 for x in b) / max(1, len(b) - 1))
                    cells.append(f"{est[h]:.1f} ± {se:.1f}")
            rng_txt = f"{pts[0][0]:.2f}–{pts[-1][0]:.2f}"
            rows.append((src, opts, K, n, Ts, rng_txt, cells))
    with open(a.out, "w") as f:
        f.write("| network | sampler options | K | samples | T values | entropy range | " +
                " | ".join(f"ppl at H={h:.2f}" for h in targets) + " |\n")
        f.write("|" + "---|" * (6 + len(targets)) + "\n")
        for src, opts, K, n, Ts, r, cells in rows:
            f.write(f"| {src} | {opts} | {K} | {n} | {','.join(f'{t:g}' for t in Ts)} | {r} | " + " | ".join(cells) + " |\n")
    json.dump([{"source": s, "opts": o, "K": K, "points": [{"H": p[0], "ppl": p[1], "T": p[2]} for p in pts]}
               for s, o, K, pts in curves], open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(open(a.out).read())
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 6))
        for s, o, K, pts in curves:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3,
                    label=f"{os.path.basename(os.path.dirname(s))} {json.loads(o).get('sampler', 'jumps')} K={K}")
        for h in targets:
            ax.axvline(h, color="gray", lw=0.5)
        ax.set_xlabel("unigram entropy (nats)"); ax.set_ylabel("GPT-2 Large perplexity"); ax.set_yscale("log")
        ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(a.plot, dpi=150)


if __name__ == "__main__":
    main()
