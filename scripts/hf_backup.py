"""Upload the final weights of chosen runs to a private Hugging Face repository, on demand.

    python scripts/hf_backup.py RUN [RUN ...] [--repo ID] [--dry] [--force]

RUN is a run name under $DEQ_ROOT/runs (e.g. TS_fmlmplus_port) or a glob (e.g. 'TS_*', 'L1_*'); at least one is
required, so nothing is uploaded in bulk by accident. --repo defaults to mdrieux/discrete-eqfm-checkpoints (the
EquilibriumMap organization is at its private-storage limit). Must run where /data is mounted (a Slurm job on Babel):
see jobs/hf_backup.sbatch.

For each run: the checkpoint the evaluations used (best.pt if it exists, else last.pt, else the latest step_*.pt),
reduced to the trainer's kept-snapshot format (averaged weights `ema`, step, cfg, kind, vocab_size, seq_len; no
optimizer state, no raw weights), is uploaded as runs/<run>/weights.pt, with the run's config.json and evaluation .json
files from ~/discrete-eqfm/runs/<run> and a backup_meta.json. Loadable by deqfm.trainer.load_model, or by
fmlmplus.train.load_ema_model for runs of kind 'fmlm-plus'.

Resumable: runs listed in runs/_hf_backup/<repo>.state.jsonl are skipped (unless --force); each batch is one commit.
manifest.tsv in the repository lists every run uploaded to it.
"""
import argparse, fnmatch, glob, json, os, shutil, time
import torch
from huggingface_hub import HfApi

DEFAULT_REPO = "mdrieux/discrete-eqfm-checkpoints"
ROOT = os.environ.get("DEQ_ROOT", "/data/user_data/mdrieux/deqfm")
HOME_RUNS = os.path.expanduser("~/discrete-eqfm/runs")
STAGE = os.path.join(os.environ.get("STAGE_DIR", "/tmp"), f"hf_backup_{os.environ.get('SLURM_JOB_ID', os.getpid())}")
BATCH_BYTES, BATCH_RUNS = 6e9, 25


def nbytes(v):
    if torch.is_tensor(v):
        return v.numel() * v.element_size()
    if isinstance(v, dict):
        return sum(nbytes(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return sum(nbytes(x) for x in v)
    return 0


def slim(ck):
    keep = "ema" if "ema" in ck else "model"
    out = {k: v for k, v in ck.items() if k == keep or nbytes(v) < 1e6}
    return out, keep, sorted(k for k in ck if k not in out)


def pick(d):
    for name in ("best.pt", "last.pt"):
        if os.path.exists(os.path.join(d, name)):
            return name
    steps = sorted(glob.glob(os.path.join(d, "step_*.pt")))
    return os.path.basename(steps[-1]) if steps else None


def all_runs():
    dirs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(ROOT, "runs", "**", "*.pt"), recursive=True)})
    runs = [os.path.relpath(d, os.path.join(ROOT, "runs")) for d in dirs]
    return [r for r in runs if not r.split("/")[0].startswith("_")]


def select(patterns, runs):
    chosen, missing = [], []
    for p in patterns:
        hits = [r for r in runs if fnmatch.fnmatchcase(r, p)]
        if not hits:
            missing.append(p)
        chosen += [r for r in hits if r not in chosen]
    return chosen, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run names or globs under $DEQ_ROOT/runs")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--dry", action="store_true", help="list what would be uploaded, upload nothing")
    ap.add_argument("--force", action="store_true", help="upload again runs already recorded as uploaded")
    a = ap.parse_args()

    api = HfApi()
    state = os.path.join(HOME_RUNS, "_hf_backup", a.repo.replace("/", "__") + ".state.jsonl")
    os.makedirs(os.path.dirname(state), exist_ok=True)
    done = set()
    if os.path.exists(state):
        done = {json.loads(l)["run"] for l in open(state) if l.strip()}
    runs, missing = select(a.runs, all_runs())
    if missing:
        print(f"no run with a checkpoint matches: {' '.join(missing)}", flush=True)
        raise SystemExit(2)   # permanent: jobs/hf_backup.sbatch does not retry exit code 2
    todo = [r for r in runs if a.force or r not in done]
    print(f"repo {a.repo}: {len(runs)} runs selected, {len(runs) - len(todo)} already uploaded, {len(todo)} to do",
          flush=True)
    if not a.dry:
        api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)
    batch, size = [], 0

    def flush():
        nonlocal batch, size
        if not batch:
            return
        for attempt in range(5):
            try:
                api.upload_folder(folder_path=STAGE, repo_id=a.repo, repo_type="model",
                                  commit_message=f"Weights of {len(batch)} runs: {batch[0]['run']} .. {batch[-1]['run']}")
                break
            except Exception as e:
                print(f"upload failed ({attempt + 1}/5): {e!r}", flush=True)
                if "storage limit" in str(e).lower():
                    raise SystemExit(2)   # permanent: no retry
                if attempt == 4:
                    raise
                time.sleep(60 * (attempt + 1))
        with open(state, "a") as f:
            for m in batch:
                f.write(json.dumps(m) + "\n")
        print(f"uploaded {len(batch)} runs, {size / 1e9:.1f} GB", flush=True)
        shutil.rmtree(STAGE, ignore_errors=True)
        batch, size = [], 0

    shutil.rmtree(STAGE, ignore_errors=True)
    for r in todo:
        d = os.path.join(ROOT, "runs", r)
        name = pick(d)
        src = os.path.join(d, name)
        ck = torch.load(src, map_location="cpu", weights_only=False)
        out, kept, dropped = slim(ck)
        meta = {"run": r, "source_file": name, "weights": kept, "step": ck.get("step"), "kind": ck.get("kind"),
                "finished": os.path.exists(os.path.join(HOME_RUNS, r, "DONE")), "dropped": dropped,
                "bytes": nbytes(out[kept]), "source_mtime": time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(src)))}
        print(json.dumps(meta), flush=True)
        if a.dry:
            continue
        dst = os.path.join(STAGE, "runs", r)
        os.makedirs(dst, exist_ok=True)
        torch.save(out, os.path.join(dst, "weights.pt"))
        for j in glob.glob(os.path.join(HOME_RUNS, r, "*.json")):
            if not j.endswith(".tmp.json"):
                shutil.copy(j, dst)
        with open(os.path.join(dst, "backup_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        del ck, out
        batch.append(meta)
        size += meta["bytes"]
        if size >= BATCH_BYTES or len(batch) >= BATCH_RUNS:
            flush()
    flush()
    if a.dry or not todo:
        return
    # manifest of everything uploaded to this repository, with the plain titles of jobs/names.tsv
    titles = {}
    for line in open(os.path.expanduser("~/discrete-eqfm/jobs/names.tsv")):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3 and not line.startswith("#"):
            titles[p[0]] = (p[1], p[2])
    rows = {}
    for l in open(state):
        if l.strip():
            m = json.loads(l)
            rows[m["run"]] = m   # the latest upload of a run wins (--force)
    os.makedirs(STAGE, exist_ok=True)
    with open(os.path.join(STAGE, "manifest.tsv"), "w") as f:
        f.write("run\tsubproject\ttitle\tkind\ttraining step\tfinished\tsource file\tsize (MB)\tcheckpoint date\n")
        for m in sorted(rows.values(), key=lambda m: m["run"]):
            sub, title = titles.get(m["run"].split("/")[-1], ("", ""))
            f.write(f"{m['run']}\t{sub}\t{title}\t{m['kind']}\t{m['step']}\t{'yes' if m['finished'] else 'no'}\t"
                    f"{m['source_file']}\t{m['bytes'] / 1e6:.0f}\t{m['source_mtime']}\n")
    api.upload_folder(folder_path=STAGE, repo_id=a.repo, repo_type="model", commit_message=f"Manifest of {len(rows)} runs")
    shutil.rmtree(STAGE, ignore_errors=True)
    print(f"DONE: {len(todo)} runs uploaded now, {len(rows)} in {a.repo}", flush=True)


if __name__ == "__main__":
    main()
