"""Send a SmolVLA fine-tuning run to Hugging Face GPUs (HF Jobs), under the team org.

One job does: install LeRobot 0.6.0 -> validate the dataset -> train from
lerobot/smolvla_base -> push the checkpoint -> offline check, uploaded next to it.
See finetune/README.md.

    # dry run on the public dataset (~300 steps, ~15 min, about $0.25 on a10g-small)
    # "full" = HF's recipe: a100-large, batch 64, 20k steps, ~4 h, about $10
    uv run finetune/submit.py --namespace <org> --follow

    # real run on our data
    uv run finetune/submit.py --namespace <org> --preset full \
        --dataset <org>/apple_pick_v1 --expect-task "Pick the apple and place it in the box"

    uv run finetune/submit.py --namespace <org> --logs <job_id>     # re-attach to logs
    uv run finetune/submit.py --namespace <org> --cancel <job_id>

Why not `lerobot-train --job.target=...` (LeRobot's own HF Jobs launcher)? It
submits under your personal account (ours gets 403), and it runs the
lerobot-gpu:latest image, which is newer than the kit's LeRobot 0.6.0.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import re
import sys
import tarfile
from pathlib import Path

from huggingface_hub import cancel_job, fetch_job_logs, get_token, inspect_job, run_job, whoami

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate  # noqa: E402

POD_FILES = ["run_job.sh", "validate.py", "prepare_base.py", "offline_check.py"]
IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm"
DEFAULT_DATASET = "jonathanb582/set_clean_20261203_131039"

PRESETS = {
    # Proves the chain: install, data loading, training, push, reload, offline check.
    "dryrun": {"flavor": "a10g-small", "steps": 300, "batch": 16, "workers": 3,
               "save_freq": 300, "timeout": "1h", "ckpt_to_hub": False},
    # HF's SmolVLA fine-tune recipe: batch 64, 20k steps, ~4 h on one A100 (docs/lerobot/smolvla).
    # a100-large has 12 vCPUs; 8 workers keep video decoding ahead of the GPU.
    # Checkpoints are pushed every 2k steps, so a crash or timeout still leaves something to try.
    "full": {"flavor": "a100-large", "steps": 20000, "batch": 64, "workers": 8,
             "save_freq": 2000, "timeout": "8h", "ckpt_to_hub": True},
}


def bundle() -> str:
    """The job's scripts as a base64 tar.gz, passed in an env var (no extra repo needed)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in POD_FILES:
            tar.add(HERE / name, arcname=f"finetune/{name}")
    return base64.b64encode(buf.getvalue()).decode()


def follow(job_id: str, namespace: str) -> None:
    print(f"--- logs of {job_id} (Ctrl-C detaches; the job keeps running) ---", flush=True)
    try:
        for line in fetch_job_logs(job_id=job_id, namespace=namespace, follow=True):
            print(line.rstrip("\n"), flush=True)
    except KeyboardInterrupt:
        print("\nDetached.")
        return
    info = inspect_job(job_id=job_id, namespace=namespace)
    stage = getattr(info.status.stage, "value", info.status.stage)
    print(f"--- job {job_id}: {stage} {info.status.message or ''}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--namespace", required=True, help="HF org that pays for the GPU and owns the model repo")
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--preset", choices=PRESETS, default="dryrun")
    p.add_argument("--model-repo", help="default: <namespace>/smolvla_<dataset>_<preset>_<UTC time>")
    p.add_argument("--flavor", help="HF Jobs hardware (default: the preset's), e.g. a10g-large, l4x1, a100-large")
    p.add_argument("--num-workers", type=int, help="dataloader workers (default: the preset's; about vCPUs - 2)")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--timeout")
    p.add_argument("--expect-task", help="the task sentence every episode should carry (warns otherwise)")
    p.add_argument("--check-episodes", type=int, nargs="*", help="held-out episodes for the offline check")
    p.add_argument("--skip-validate", action="store_true", help="don't validate locally before submitting")
    p.add_argument("--print-only", action="store_true", help="show what would be submitted, submit nothing")
    p.add_argument("--follow", action="store_true", help="stream the job's logs after submitting")
    p.add_argument("--logs", metavar="JOB_ID", help="only stream the logs of an existing job")
    p.add_argument("--cancel", metavar="JOB_ID", help="only cancel an existing job")
    args = p.parse_args()

    if args.logs:
        follow(args.logs, args.namespace)
        return 0
    if args.cancel:
        cancel_job(job_id=args.cancel, namespace=args.namespace)
        print(f"cancelled {args.cancel}")
        return 0

    preset = dict(PRESETS[args.preset])
    steps = args.steps or preset["steps"]
    batch = args.batch_size or preset["batch"]
    save_freq = min(preset["save_freq"], steps)
    timeout = args.timeout or preset["timeout"]
    args.flavor = args.flavor or preset["flavor"]
    workers = args.num_workers if args.num_workers is not None else preset["workers"]

    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", args.dataset.split("/")[-1])[:40]
    model_repo = args.model_repo or f"{args.namespace}/smolvla_{slug}_{args.preset}_{stamp}"

    token = get_token()
    if not token:
        print("Not logged in: run `hf auth login` with a token that can write to the org.", file=sys.stderr)
        return 2
    me = whoami(token=token)
    orgs = [o["name"] for o in me.get("orgs", [])]
    if args.namespace != me["name"] and args.namespace not in orgs:
        print(f"WARN: token user {me['name']} is not listed in org {args.namespace!r} (orgs: {orgs}). "
              "If the token is fine-grained, it may just not expose org membership; HF will refuse if not allowed.")

    if not args.skip_validate:
        rc = validate.main([args.dataset, *(["--expect-task", args.expect_task] if args.expect_task else [])])
        if rc:
            print("Validation failed: not submitting (use --skip-validate to override).", file=sys.stderr)
            return rc

    env = {
        "DATASET": args.dataset,
        "MODEL_REPO": model_repo,
        "STEPS": str(steps),
        "BATCH": str(batch),
        "NUM_WORKERS": str(workers),
        "SAVE_FREQ": str(save_freq),
        "CKPT_TO_HUB": "true" if preset["ckpt_to_hub"] else "false",
        "JOB_NAME": f"smolvla_{slug}",
        "EXPECT_TASK": args.expect_task or "",
        "CHECK_EPISODES": " ".join(map(str, args.check_episodes or [])),
        "PYTHONUNBUFFERED": "1",
    }
    command = [
        "bash", "-c",
        'set -e; mkdir -p /work && cd /work && echo "$POD_BUNDLE" | base64 -d | tar xz && bash finetune/run_job.sh',
    ]

    print(f"\nHF Job: {args.flavor} in {args.namespace}, timeout {timeout}, image {IMAGE}")
    for k in ("DATASET", "MODEL_REPO", "STEPS", "BATCH", "NUM_WORKERS", "SAVE_FREQ", "CKPT_TO_HUB"):
        print(f"  {k:<11} {env[k]}")
    if args.print_only:
        print("--print-only: nothing submitted.")
        return 0

    env["POD_BUNDLE"] = bundle()
    job = run_job(
        image=IMAGE,
        command=command,
        env=env,
        secrets={"HF_TOKEN": token},
        flavor=args.flavor,
        timeout=timeout,
        namespace=args.namespace,
        labels={"project": "apple-pick", "preset": args.preset},
    )
    print(f"\nSubmitted job {job.id}")
    if getattr(job, "url", None):
        print(f"  Job page:   {job.url}")
    print(f"  Model repo: https://huggingface.co/{model_repo}")
    print(f"  Logs:       uv run finetune/submit.py --namespace {args.namespace} --logs {job.id}")
    print(f"  Cancel:     uv run finetune/submit.py --namespace {args.namespace} --cancel {job.id}")
    if args.follow:
        follow(job.id, args.namespace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
