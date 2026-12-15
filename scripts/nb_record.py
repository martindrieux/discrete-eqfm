"""Record finished runs in the nb experiment tracker: one experiment per run, written when the run is complete.

    python scripts/nb_record.py NAME [NAME ...]        (run names under runs/; `--all` for every finished run)
    python scripts/nb_record.py --stopped NAME [...]   (a run stopped before its last step, with its kept checkpoints)

A run is trained in several jobs (time limits, preemption) and nb.start cannot resume an experiment, so a run is
recorded once at the end: the training curves come from runs/NAME/log.jsonl and the sample metrics from
runs/NAME/eval*.json. Titles and subprojects are read from jobs/names.tsv (name, subproject, title).
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nb

import deqfm.losses, deqfm.reparam, deqfm.sampling  # noqa: E401,F401  the @nb.core functions must be imported before nb.start

COLLAPSE_ENTROPY = 2.0      # real LM1B text: 4.31; below 2 the samples are one or two repeated tokens

QUESTIONS = {
    "denoiser-training": "Does a denoiser without a time input train as well as a time-conditioned one, and which law of $t$ is best?",
    "flow-map-from-data": "Which off-diagonal loss, clock and sampling of jumps train a flow map from data alone?",
    "flow-map-distillation": "Which off-diagonal loss and which network inputs distil a denoiser into the best one-step flow map?",
    "released-flm-distillation": "Starting from the FLM checkpoint of its authors, does a time-free flow map match FMLM?",
    "wt2-fmlm": "On WikiText-2, how good are FLM and FMLM when trained to convergence with this code?",
    "wt2-beckmann": "On WikiText-2, how good is the Beckmann transport map, plain and with refinement in the loop?",
    "wt2-eqfm": "On WikiText-2, how does pure EqFM (network told the duration only) compare with FMLM and Beckmann?",
    "wt2-adaptive-flow-map": "On WikiText-2, can a flow map with one duration per position (continuous adaptive speed) be trained stably, and does it beat plain EqFM at 4 to 8 steps?",
    "lm1b-adaptive-flow-map": "On LM1B, does a flow map with one duration per position (continuous adaptive speed) beat plain EqFM trained from the same teacher, at 8 steps?",
    "wt2-refinement-eqfm": "On WikiText-2, does refinement in the loop (Beckmann) help the EqFM flow map distilled from a denoiser?",
    "wt2-position-times": "On WikiText-2, does a denoiser trained with one time per position sample better with continuous speed than one trained with clean positions, and does a network told nothing about time do better than one told the time?",
    "tinystories-fmlm-plus": "On TinyStories, the benchmark of FMLM+, does the same recipe on EqFM (clean positions in training, posterior refinement sampler, network told no time) match or beat FMLM+ (17.53 / 3.96 at 32 evaluations)?",
    "wt2-commit-states": "On WikiText-2, does training on states with clean (committed) positions, random or chosen by the model's confidence, improve few-step samples when the sampler commits confident positions?",
    "lm1b-self-conditioning": "On LM1B, does telling the time-free denoiser its own previous output (self-conditioning, ELF arXiv 2605.10938) improve samples at equal entropy?",
    "lm1b-adaptive-speed": "On LM1B, starting from the FLM denoiser of its authors, does the continuous adaptive-speed sampler (eq. 31-32 of the notes) improve samples once the denoiser has seen clean positions?",
    "endpoint-only": "Does learning only the whole jump $\\kappa = 1$ (as in Discrete Beckmann Transport Models) work in this framework?",
}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        out.update(flat(v, key) if isinstance(v, dict) else {key: v})
    return out


def formula(kind):
    if kind == "fmlm-plus":
        return (r"$\hat D_{s,t}$: diagonal share \cfg{fmlmplus.diagonal_fraction}, boundary share $(1 - \rho)/b$ with "
                r"$b$ = \cfg{fmlmplus.boundary_prob}, off-diagonal target \cfg{fmlmplus.distillation_method}, "
                r"times by \cfg{fmlmplus.time_sampling}, \cfg{train.steps} steps")
    if kind == "denoiser":
        return (r"$\hat D$ with inputs \cfg{model.cond}, $t$ by \cfg{loss.diag_time}, "
                r"\cfg{model.depth} blocks of width \cfg{model.dim}, \cfg{train.steps} steps")
    return (r"$\bar\delta$ by \cfg{loss.off_diagonal} (whole jump: \cfg{loss.whole_jump_target}), inputs \cfg{model.cond}, "
            r"jumps by \cfg{loss.jump_sampling}, boundary probability \cfg{loss.boundary_prob}, clock \cfg{clock}, "
            r"teacher \cfg{loss.teacher}, \cfg{train.steps} steps")


def record(name, names, stopped=False):
    d = f"runs/{name}"
    if not os.path.exists(f"{d}/DONE") and not stopped:
        return print(f"{name}: not finished, skipped (use --stopped NAME for a run that was stopped for good)")
    if os.path.exists(f"{d}/NB_RECORDED"):
        return print(f"{name}: already recorded")
    if name not in names:
        return print(f"{name}: add it to jobs/names.tsv first")
    sub, title = names[name]
    cfg = flat(json.load(open(f"{d}/config.json")))
    evals = {os.path.basename(p)[4:-5].strip("_"): json.load(open(p)) for p in sorted(glob.glob(f"{d}/eval*.json"))
             if ".tmp" not in p}
    kind = "flow-map" if any(e.get("flow_map") for e in evals.values()) or cfg.get("loss.off_diagonal") and "field" not in name else "denoiser"
    if name.startswith(("W2V_", "L5_")):
        kind = "sample-distillation"
    else:
      kind = "dbtm" if "dbtm" in name else ("denoiser" if "denoiser" in name or name.endswith("_flm") else kind)
    core = None
    if "fmlmplus.diagonal_fraction" in cfg:       # the port of FMLM+ (fmlmplus/): its own loss and samplers
        kind = "fmlm-plus"
        from fmlmplus.sample import sample_block_diffusion, sample_refinement
        from fmlmplus.train import fmlm_plus_loss, sample_st
        core = [sample_st, fmlm_plus_loss, sample_refinement, sample_block_diffusion]
    elif "fmlmplus.train" in sys.modules:         # recorded in the same call as an FMLM+ run: leave its functions out
        core = [f for f in nb._CORE if not f.__module__.startswith("fmlmplus")]
    for k in ("loss.teacher", "train.init", "data.path", "out_dir", "ckpt_dir"):      # keep paths short
        if isinstance(cfg.get(k), str):
            cfg[k] = cfg[k].replace("/data/user_data/mdrieux/deqfm/", "")
    # Collapse: samples that repeat one token have entropy near 0 and a perplexity near 1, which the results table
    # would print as the best value. Such a perplexity is void: it is not logged, and the title says so.
    last_step = max((x.get("train_step") or 0) for x in evals.values()) if evals else 0
    collapsed = sorted({int(k) for tag, e in evals.items() for k, m in e["steps"].items()      # flow-map sampler only
                        if k.isdigit() and m["entropy"] < COLLAPSE_ENTROPY and (e.get("train_step") or 0) == last_step
                        and not any(w in tag for w in ("churn", "refine", "keepnoise", "denoiser", "adaptive", "speedmap"))})
    if collapsed:
        title = (title + ": collapsed at " + ", ".join(str(k) for k in collapsed) + " step" + ("s" if collapsed != [1] else ""))[:100]
    titles = json.load(open("jobs/titles.json"))      # name -> [title, formula]
    run = nb.start(subproject=sub, title=title, formula=titles.get(name, [title, formula(kind)])[1], algo=kind, config=cfg,
                   question=QUESTIONS[sub], core_functions=core)
    last = 0
    for line in open(f"{d}/log.jsonl"):
        r = json.loads(line)
        if r["step"] <= last:      # a resumed job repeats a few steps
            continue
        last = r["step"]
        run.log(step=r["step"], **{k: v for k, v in r.items() if k in ("loss", "diag", "off")})
    for tag, e in sorted(evals.items(), key=lambda kv: kv[1].get("train_step") or last):   # kept checkpoints, then the end
        suffix = ("_speed" + tag.split("beta")[-1] if "speedmap" in tag            # adaptive-speed sampler 1 + beta g of a flow map
                  else "_churn" if "churn" in tag else "_refine_rep" if "refine_rep" in tag   # DBTM sampler with repetition exponent
                  else "_commit" + tag.split("_h")[-1] if "adaptive" in tag             # jumps with commits, threshold in the name
                  else "_refine" if "refine" in tag                                     # refine: DBTM sampler
                  else "_keepnoise" if "keepnoise" in tag                                 # same, noise kept between rounds
                  else "_denoiser" if "denoiser" in tag else "")                          # Euler steps of the denoiser alone
        metrics = {}
        if e.get("fmlm_plus"):      # scripts/eval_fmlmplus.py: keyed by evaluations; named by rounds x flow steps
            for k, m in e["steps"].items():
                tag_ = f"{m['rounds']}x{m['flow_steps']}" if e.get("sampler") == "refine" else f"{m['flow_steps']}_block"
                if m["entropy"] >= COLLAPSE_ENTROPY:
                    metrics[f"gen_ppl_{tag_}"] = m["gen_ppl"]
                metrics[f"entropy_{tag_}"] = m["entropy"]
            run.log(step=e.get("train_step") or last, **metrics)
            continue
        for k, m in e["steps"].items():
            if suffix and k == "1":     # one step has no churn: same number as the deterministic sampler
                continue
            if m["entropy"] >= COLLAPSE_ENTROPY:
                metrics[f"gen_ppl_{k}{suffix}"] = m["gen_ppl"]
            metrics[f"entropy_{k}{suffix}"] = m["entropy"]
        run.log(step=e.get("train_step") or last, **metrics)
    run.finish()
    open(f"{d}/NB_RECORDED", "w").close()
    print(f"{name}: recorded in {sub}")


def main():
    names = {}
    for line in open("jobs/names.tsv"):
        if line.strip() and not line.startswith("#"):
            n, sub, title = line.rstrip("\n").split("\t")
            names[n] = (sub, title)
    args = sys.argv[1:]
    stopped = args[:1] == ["--stopped"]      # runs stopped before their last step: recorded with their kept checkpoints
    args = args[1:] if stopped else args
    if args == ["--all"]:
        args = [n for n in names if os.path.exists(f"runs/{n}/DONE")]
    for n in args:
        try:
            record(n, names, stopped)
        except Exception as e:      # noqa: BLE001  the tracker must never break the job pool
            print(f"{n}: not recorded ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
