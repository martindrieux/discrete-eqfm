"""Back up the final weights of every run to the private Hugging Face repository EquilibriumMap/discrete-eqfm-checkpoints.

For each run directory under $DEQ_ROOT/runs: the checkpoint that the evaluations used (best.pt if it exists, else
last.pt, else the latest step_*.pt), reduced to the format of the trainer's kept snapshots (averaged weights `ema`,
step, cfg, kind, vocab_size, seq_len; no optimizer state, no raw weights), is uploaded as runs/<run>/weights.pt with
the run's config.json and evaluation .json files from ~/discrete-eqfm/runs/<run>. Loadable by deqfm.trainer.load_model.
Resumable: runs listed in runs/_hf_backup/state.jsonl are skipped.   python scripts/hf_backup.py [--dry]
"""
import glob, json, os, shutil, sys, time
import torch
from huggingface_hub import HfApi

REPO = "EquilibriumMap/discrete-eqfm-checkpoints"
ROOT = os.environ.get("DEQ_ROOT", "/data/user_data/mdrieux/deqfm")
HOME_RUNS = os.path.expanduser("~/discrete-eqfm/runs")
STATE = os.path.join(HOME_RUNS, "_hf_backup", "state.jsonl")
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


def main():
    dry = "--dry" in sys.argv
    api = HfApi()
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    done = set()
    if os.path.exists(STATE):
        done = {json.loads(l)["run"] for l in open(STATE) if l.strip()}
    dirs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(ROOT, "runs", "**", "*.pt"), recursive=True)})
    runs = [os.path.relpath(d, os.path.join(ROOT, "runs")) for d in dirs]
    runs = [r for r in runs if not r.split("/")[0].startswith("_") and r not in done]
    print(f"{len(dirs)} run directories, {len(done)} already uploaded, {len(runs)} to do", flush=True)
    batch, size = [], 0

    def flush():
        nonlocal batch, size
        if not batch:
            return
        for attempt in range(5):
            try:
                api.upload_folder(folder_path=STAGE, repo_id=REPO, repo_type="model",
                                  commit_message=f"Weights of {len(batch)} runs: {batch[0]['run']} .. {batch[-1]['run']}")
                break
            except Exception as e:
                print(f"upload failed ({attempt + 1}/5): {e!r}", flush=True)
                if attempt == 4:
                    raise
                time.sleep(60 * (attempt + 1))
        with open(STATE, "a") as f:
            for m in batch:
                f.write(json.dumps(m) + "\n")
        print(f"uploaded {len(batch)} runs, {size / 1e9:.1f} GB", flush=True)
        shutil.rmtree(STAGE, ignore_errors=True)
        batch, size = [], 0

    shutil.rmtree(STAGE, ignore_errors=True)
    for r in runs:
        d = os.path.join(ROOT, "runs", r)
        name = pick(d)
        src = os.path.join(d, name)
        ck = torch.load(src, map_location="cpu", weights_only=False)
        out, kept, dropped = slim(ck)
        meta = {"run": r, "source_file": name, "weights": kept, "step": ck.get("step"), "kind": ck.get("kind"),
                "finished": os.path.exists(os.path.join(HOME_RUNS, r, "DONE")), "dropped": dropped,
                "bytes": nbytes(out[kept]), "source_mtime": time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(src)))}
        print(json.dumps(meta), flush=True)
        if dry:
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
    if dry:
        return
    # manifest of everything uploaded, with the plain titles of jobs/names.tsv
    titles = {}
    for line in open(os.path.expanduser("~/discrete-eqfm/jobs/names.tsv")):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3 and not line.startswith("#"):
            titles[p[0]] = (p[1], p[2])
    rows = [json.loads(l) for l in open(STATE) if l.strip()]
    os.makedirs(STAGE, exist_ok=True)
    with open(os.path.join(STAGE, "manifest.tsv"), "w") as f:
        f.write("run\tsubproject\ttitle\tkind\ttraining step\tfinished\tsource file\tsize (MB)\tcheckpoint date\n")
        for m in sorted(rows, key=lambda m: m["run"]):
            sub, title = titles.get(m["run"].split("/")[-1], ("", ""))
            f.write(f"{m['run']}\t{sub}\t{title}\t{m['kind']}\t{m['step']}\t{'yes' if m['finished'] else 'no'}\t"
                    f"{m['source_file']}\t{m['bytes'] / 1e6:.0f}\t{m['source_mtime']}\n")
    api.upload_folder(folder_path=STAGE, repo_id=REPO, repo_type="model", commit_message=f"Manifest of {len(rows)} runs")
    shutil.rmtree(STAGE, ignore_errors=True)
    print(f"ALL DONE: {len(rows)} runs, {sum(m['bytes'] for m in rows) / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
