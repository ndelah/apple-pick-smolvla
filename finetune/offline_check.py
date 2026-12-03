"""Replay recorded episodes through a checkpoint and compare predicted with recorded actions.

This is the check that catches a broken checkpoint before anyone stands at the
robot. It loads the policy the way LeRobot's rollout does (same processors, and
an empty rename map like LeLab passes), so if it runs here it will load there.

For each sampled frame t it feeds the camera image, the 7-value state and the
task text, gets SmolVLA's 50-action chunk, and compares it with the recorded
actions t..t+49. It also scores a "hold still" baseline (repeat the current
state): a trained model should beat it clearly, at least on its training data.

Usage (needs lerobot==0.6.0; runs in the GPU job or in the lelab-cpu container):
    python offline_check.py --policy /work/out/checkpoints/last/pretrained_model \
        --dataset jonathanb582/set_clean_20261203_131039 --out /work/offline_check
    python offline_check.py --policy <org>/smolvla_apple_v1 --dataset <org>/apple_pick_v1 --episodes 48 49

Writes report.json, predictions.npz and (if matplotlib is installed) chunks.png.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies import get_policy_class, make_pre_post_processors

JOINTS = [f"joint{i}" for i in range(1, 7)]


def load_policy(path: str, device: str):
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.pretrained_path = path
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=path,
        preprocessor_overrides={
            "device_processor": {"device": device},
            # LeLab's rollout passes no rename map; reproduce that so a checkpoint
            # that depends on a rename fails here, not on the robot.
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    return policy, pre, post


def sample_frames(ds: LeRobotDataset, stride: int, max_samples: int) -> list[int]:
    """Indices into ds: every `stride` frames per episode, thinned evenly to at most max_samples."""
    ep_col = np.asarray(ds.hf_dataset["episode_index"])
    fi_col = np.asarray(ds.hf_dataset["frame_index"])
    picks = [i for i in range(len(ds)) if fi_col[i] % stride == 0]
    if len(picks) > max_samples:
        picks = [picks[j] for j in np.linspace(0, len(picks) - 1, max_samples).round().astype(int)]
    print(f"[offline_check] {len(picks)} samples from episodes {sorted(set(ep_col[picks].tolist()))}")
    return picks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", required=True, help="checkpoint dir (…/pretrained_model) or Hub model repo")
    p.add_argument("--dataset", required=True)
    p.add_argument("--episodes", type=int, nargs="*", help="default: all (use held-out ones once you have them)")
    p.add_argument("--stride", type=int, default=50, help="frames between samples; 50 = one chunk")
    p.add_argument("--max-samples", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--video-backend", default=None)
    p.add_argument("--out", type=Path, default=Path("offline_check"))
    p.add_argument("--push-to", help="model repo to upload the results to, under offline_check/")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    t0 = time.time()
    policy, pre, post = load_policy(args.policy, args.device)
    chunk = policy.config.chunk_size
    in_keys = list(policy.config.input_features)
    print(f"[offline_check] policy {policy.config.type} on {args.device}, inputs {in_keys}, chunk {chunk} "
          f"(loaded in {time.time() - t0:.0f} s)")

    kw = {"video_backend": args.video_backend} if args.video_backend else {}
    fps = LeRobotDatasetMetadata(args.dataset).fps
    ds = LeRobotDataset(
        args.dataset,
        episodes=args.episodes,
        delta_timestamps={"action": [i / fps for i in range(chunk)]},
        **kw,
    )
    missing = [k for k in in_keys if k not in ds.features]
    if missing:
        raise SystemExit(f"checkpoint expects {missing}, dataset has {list(ds.features)}")

    preds, recs, pads, states, starts, eps = [], [], [], [], [], []
    t_inf = []
    for i in sample_frames(ds, args.stride, args.max_samples):
        item = ds[i]
        obs = {k: item[k].unsqueeze(0) for k in in_keys}
        obs["task"] = [item["task"]]
        policy.reset()
        t1 = time.time()
        with torch.inference_mode():
            act = policy.predict_action_chunk(pre(obs))
            act = post(act)
        t_inf.append(time.time() - t1)
        act = act.detach().float().cpu().numpy()[0]  # (n, 7)
        n = min(len(act), chunk)
        preds.append(act[:n])
        recs.append(item["action"][:n].numpy())
        pads.append(item["action_is_pad"][:n].numpy())
        states.append(item["observation.state"].numpy())
        starts.append(int(item["frame_index"]))
        eps.append(int(item["episode_index"]))

    pred, rec, pad, st = np.stack(preds), np.stack(recs), np.stack(pads), np.stack(states)
    valid = ~pad  # (S, n)
    hold = np.repeat(st[:, None, :], pred.shape[1], axis=1)

    def joint_mae(x):  # mean |x - rec| over valid steps, per joint (deg)
        err = np.abs(x[..., :6] - rec[..., :6])
        return (err * valid[..., None]).sum((0, 1)) / valid.sum()

    def pump_acc(x):
        agree = (x[..., 6] > 0.5) == (rec[..., 6] > 0.5)
        return float((agree * valid).sum() / valid.sum())

    m_model, m_hold = joint_mae(pred), joint_mae(hold)
    first = np.abs(pred[:, 0, :6] - rec[:, 0, :6]).mean(0)
    report = {
        "policy": args.policy,
        "dataset": args.dataset,
        "episodes": sorted(set(eps)),
        "samples": len(eps),
        "chunk_steps": int(pred.shape[1]),
        "device": args.device,
        "inference_s_mean": round(float(np.mean(t_inf)), 3),
        "joint_mae_deg": dict(zip(JOINTS, np.round(m_model, 2).tolist())),
        "joint_mae_deg_mean": round(float(m_model.mean()), 2),
        "first_action_mae_deg_mean": round(float(first.mean()), 2),
        "hold_baseline_mae_deg_mean": round(float(m_hold.mean()), 2),
        "pump_agreement": round(pump_acc(pred), 3),
        "pump_agreement_hold": round(pump_acc(hold), 3),
        "beats_hold_baseline": bool(m_model.mean() < m_hold.mean()),
        "pred_range": [np.round(pred.min((0, 1)), 1).tolist(), np.round(pred.max((0, 1)), 1).tolist()],
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(args.out / "predictions.npz", pred=pred, rec=rec, pad=pad, state=st,
                        start=np.array(starts), episode=np.array(eps))

    print("\n[offline_check] chunk MAE per joint (deg), model vs hold-still baseline:")
    for j, a, b in zip(JOINTS, m_model, m_hold):
        print(f"  {j}: {a:7.2f}   hold {b:7.2f}")
    print(f"  mean  : {m_model.mean():7.2f}   hold {m_hold.mean():7.2f}   first action {first.mean():.2f}")
    print(f"  pump agreement {report['pump_agreement']:.1%} (hold {report['pump_agreement_hold']:.1%}),"
          f" {report['inference_s_mean']} s per chunk on {args.device}")
    print(f"  verdict: {'beats' if report['beats_hold_baseline'] else 'does NOT beat'} the hold-still baseline")

    try:
        plot(args.out / "chunks.png", pred, rec, pad, np.array(starts), np.array(eps), ds)
    except ImportError:
        print("[offline_check] matplotlib not installed: no plot")

    if args.push_to:
        from huggingface_hub import upload_folder

        upload_folder(repo_id=args.push_to, folder_path=str(args.out), path_in_repo="offline_check",
                      commit_message="offline check")
        print(f"[offline_check] uploaded to https://huggingface.co/{args.push_to}/tree/main/offline_check")


def plot(path, pred, rec, pad, starts, eps, ds) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = eps[0]
    sel = eps == ep
    # Recorded action stream of that episode, from the dataset itself.
    ep_col = np.asarray(ds.hf_dataset["episode_index"])
    act_all = np.stack(ds.hf_dataset.with_format("numpy")["action"])[ep_col == ep]
    fig, axes = plt.subplots(7, 1, figsize=(12, 13), sharex=True)
    names = JOINTS + ["pump"]
    for d, ax in enumerate(axes):
        ax.plot(act_all[:, d], color="0.3", lw=1, label="recorded")
        for k in np.flatnonzero(sel):
            n = (~pad[k]).sum()
            ax.plot(starts[k] + np.arange(n), pred[k, :n, d], color="tab:orange", lw=1.2,
                    label="predicted chunk" if k == np.flatnonzero(sel)[0] else None)
        ax.set_ylabel(names[d])
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel(f"frame (episode {ep})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"[offline_check] plot -> {path}")


if __name__ == "__main__":
    main()
