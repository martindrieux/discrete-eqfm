"""Record the runs of jobs/tasks_conf.tsv (diffusion forcing and confidence-rate denoisers, toy and WikiText-2) in the
nb tracker, once each.

    python scripts/nb_record_conf.py runs/TDF_scalar_s0 runs/WAD_b4_s1 ...

Reads {run}/config.json, {run}/log.jsonl and {run}/eval_conf.json (scripts/eval_conf_rate.py). Metrics, for K network
evaluations and sampler parameter b: *_K_conf{b} = confidence-rate sampler a = 1 + b exp(-r / lambda) (b = 0: constant
rate), *_K_speed{b} = adaptive speed psi = 1 + b g in the decoding-error clock (b = 0: tied clocks), *_K_conf_matched = conf with b = loss.conf_beta of the run. Toy: valid, tv
(pair total variation); WikiText-2: gen_ppl (GPT-2 Large), entropy. Runs that differ only by the seed get the same
title, formula and settings, so the site shows them as one row.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nb

import deqfm.losses, deqfm.reparam, deqfm.sampling  # noqa: E401,F401

SUBS = {"TDF": "toy-diffusion-forcing", "TAD": "toy-adaptive-denoiser",
        "WDF": "wt2-diffusion-forcing", "WAD": "wt2-adaptive-denoiser"}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        out.update(flat(v, key) if isinstance(v, dict) else {key: v})
    return out


def describe(cfg):
    L = "loss."
    if cfg[L + "conf_paths"]:
        if cfg[L + "conf_beta"] == 0:
            return ("Denoiser on constant-rate paths",
                    r"$\frac{d}{ds} I_s^l = x_1^l - I_s^l$ ($a = 1$: $\beta$ = \cfg{loss.conf_beta}), $s \sim \mathrm{Exp}(\rho)$, $\rho$ = \cfg{loss.conf_s_rate}")
        return ("Denoiser on confidence-rate paths",
                r"$\frac{d}{ds} I_s^l = a(I_s^l)(x_1^l - I_s^l)$, $a(z) = 1 + \beta e^{-r(z)/\lambda}$, $\beta$ = \cfg{loss.conf_beta}, $\lambda$ = \cfg{loss.conf_lambda}, $s \sim \mathrm{Exp}(\rho)$, $\rho$ = \cfg{loss.conf_s_rate}")
    told = cfg["model.cond"] == "time"
    if cfg.get(L + "random_speed", 0) > 0:
        clock = cfg.get(L + "random_speed_clock", False)
        title = "Denoiser with times ahead of a shared clock" + (" on a share of the sequences" if cfg[L + "context_frac"] < 1 else "")
        f = (r"$u^l = \min(1, \tau(t)(1 + \beta g^l))$, $t^l = \tau^{-1}(u^l)$" if clock else r"$t^l = \min(1, t(1 + \beta g^l))$") + \
            r", $g^l \sim \mathcal{U}[0,1]$, $\beta \sim \mathcal{U}[0, \cfg{loss.random_speed}]$ on a share \cfg{loss.context_frac} of the sequences"
        return (title + (", told the shared time" if told else ""), f + (r"; network input $\tau(t)$" if told else ""))
    if cfg[L + "independent_times"]:
        mix = cfg.get(L + "independent_frac", 1.0) < 1
        spread = cfg.get(L + "clock_spread", 0) > 0
        title = ("Denoiser with times spread around a shared clock" if spread else "Denoiser with one time per position") + \
            (" on a share of the sequences" if mix else "" if spread else " (diffusion forcing)")
        f = ((r"$t^l = \tau^{-1}(\tau(t) + \nu \epsilon^l)$, $\epsilon^l \sim \mathcal{U}[-1, 1]$, $\nu$ = \cfg{loss.clock_spread}" if spread else
              r"$t^l$ drawn independently for every position $l$ by \cfg{loss.diag_time}") +
             (r" with probability $f$ = \cfg{loss.independent_frac} per sequence, else $t^l = t$ for all $l$" if mix else "") +
             r", $x^l = I_{t^l}^l$")
        return (title + ((", told $t^l$" if spread else ", told each position's time") if told else ""), f + (r"; network input $\tau(t^l)$" if told else ""))
    return ("Denoiser with one time per sequence" + (", told the time" if told else ""),
            r"$t^l = t$ for all $l$, $t$ drawn by \cfg{loss.diag_time}, $x = I_t$" + (r"; network input $\tau(t)$" if told else ""))


def record(d):
    name = os.path.basename(d.rstrip("/"))
    sub = SUBS.get(name.split("_")[0])
    ev = f"{d}/eval_conf.json"
    if sub is None:
        return print(f"{name}: not a run of jobs/tasks_conf.tsv, skipped")
    if not os.path.exists(f"{d}/DONE") or not os.path.exists(ev):
        return print(f"{name}: not finished, skipped")
    if os.path.exists(f"{d}/NB_RECORDED"):
        return print(f"{name}: already recorded")
    cfg = flat(json.load(open(f"{d}/config.json")))
    for k in ("out_dir", "ckpt_dir", "train.resume", "train.max_minutes"):
        cfg.pop(k, None)
    r = json.load(open(ev))
    toy = "real" in r
    title, formula = describe(cfg)
    run = nb.start(subproject=sub, title=title, formula=formula, algo="denoiser", config=cfg)
    last = 0
    for line in open(f"{d}/log.jsonl"):
        x = json.loads(line)
        if "loss" in x and x["step"] > last:
            last = x["step"]
            run.log(step=x["step"], loss=x["loss"])
    metrics = {}
    for x in r["rows"]:
        tag = f"{x['K']}_{x['sampler']}{x['beta']:g}"
        if toy:
            metrics[f"valid_{tag}"], metrics[f"tv_{tag}"] = x["valid"], x["pair_tv"]
        else:
            metrics[f"gen_ppl_{tag}"], metrics[f"entropy_{tag}"] = x["gen_ppl"], x["entropy"]
        if cfg["loss.conf_paths"] and x["sampler"] == "conf" and x["beta"] == cfg["loss.conf_beta"]:
            for k in ("valid", "tv", "gen_ppl", "entropy"):      # sampler rate = training rate
                if f"{k}_{tag}" in metrics:
                    metrics[f"{k}_{x['K']}_conf_matched"] = metrics[f"{k}_{tag}"]
    run.log(step=max(last, r["train_step"]), **metrics)
    run.finish()
    open(f"{d}/NB_RECORDED", "w").close()
    print(f"{name}: recorded in {sub} as '{title}' (evaluated at step {r['train_step']})")


for d in sys.argv[1:]:
    try:
        record(d)
    except Exception as e:      # noqa: BLE001
        print(f"{d}: not recorded ({type(e).__name__}: {e})")
