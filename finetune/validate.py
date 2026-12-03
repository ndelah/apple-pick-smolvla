"""Check a LeRobot dataset on the Hub before it costs GPU time.

Usage:
    python finetune/validate.py jonathanb582/set_clean_20261203_131039
    python finetune/validate.py <org>/apple_pick_v1 --expect-task "Pick the apple and place it in the box" --min-episodes 50

Exit code 1 if any check FAILs (the training job would crash or train on the
wrong thing). WARNs are things a person should look at but that don't block a run.

Reads only meta/ and data/ (a few MB); videos are checked by name, not downloaded.
Runs in the project venv (pandas, pyarrow, huggingface_hub) and inside the GPU job.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, snapshot_download

# What the IMEC kit's MechArm adapter records and what its rollout accepts.
EXPECTED_NAMES = [f"joint{i}.pos" for i in range(1, 7)] + ["pump"]
CAMERA_KEY = "observation.images.standing_cam"
EXPECTED_HW = (480, 640)
EXPECTED_FPS = 30
CHUNK_SIZE = 50  # SmolVLA predicts 50 actions; shorter episodes are padding only.

SPIKE_DEG_PER_FRAME = 10.0  # faster than a hand can move the arm in 1/30 s
WRAP_DEG = 180.0  # a jump this big in one frame is the angle wrapping between +180 and -180
IDLE_TOL_DEG = 0.5
IDLE_WARN_S = 3.0
TARGET_EPISODES = 50


@dataclass
class Report:
    rows: list[tuple[str, str, str]] = field(default_factory=list)

    def add(self, level: str, check: str, msg: str) -> None:
        self.rows.append((level, check, msg))

    def ok(self, check: str, msg: str = "") -> None:
        self.add("OK", check, msg)

    def warn(self, check: str, msg: str) -> None:
        self.add("WARN", check, msg)

    def fail(self, check: str, msg: str) -> None:
        self.add("FAIL", check, msg)

    @property
    def failed(self) -> bool:
        return any(level == "FAIL" for level, _, _ in self.rows)

    def print(self) -> None:
        width = max(len(c) for _, c, _ in self.rows)
        for level, check, msg in self.rows:
            print(f"  {level:<4}  {check:<{width}}  {msg}")


def _idle_run(state: np.ndarray, from_end: bool) -> int:
    """Frames at the start (or end) where no joint moves more than IDLE_TOL_DEG and the pump holds."""
    seq = state[::-1] if from_end else state
    ref = seq[0]
    moved = (np.abs(seq[:, :6] - ref[:6]).max(axis=1) > IDLE_TOL_DEG) | (seq[:, 6] != ref[6])
    idx = np.flatnonzero(moved)
    return int(idx[0]) if len(idx) else len(seq)


def episode_table(df: pd.DataFrame, fps: int) -> pd.DataFrame:
    rows = []
    for ep, g in df.groupby("episode_index", sort=True):
        g = g.sort_values("frame_index")
        s = np.stack(g["observation.state"].to_numpy())
        a = np.stack(g["action"].to_numpy())
        jumps = np.abs(np.diff(s[:, :6], axis=0)) if len(s) > 1 else np.zeros((1, 6))
        pump = a[:, 6] > 0.5
        rows.append(
            {
                "episode": int(ep),
                "frames": len(g),
                "seconds": round(len(g) / fps, 1),
                "pump_on_events": int(np.sum(np.diff(pump.astype(int)) == 1) + int(pump[0])),
                "spike_frames": int(np.sum(jumps.max(axis=1) > SPIKE_DEG_PER_FRAME)),
                "wrap_frames": int(np.sum(jumps.max(axis=1) > WRAP_DEG)),
                "max_jump_deg": round(float(jumps.max()), 1),
                "idle_head_s": round(_idle_run(s, from_end=False) / fps, 1),
                "idle_tail_s": round(_idle_run(s, from_end=True) / fps, 1),
                "action_eq_state": round(float((np.abs(a - s).max(axis=1) < 1e-4).mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def validate(
    repo_id: str,
    revision: str | None = None,
    expect_task: str | None = None,
    min_episodes: int = 1,
) -> tuple[Report, pd.DataFrame | None, dict]:
    rep = Report()
    api = HfApi()

    try:
        files = set(api.list_repo_files(repo_id, repo_type="dataset", revision=revision))
    except Exception as exc:  # noqa: BLE001 - report any Hub error as a failed check
        rep.fail("hub access", f"{type(exc).__name__}: {exc}")
        return rep, None, {}
    rep.ok("hub access", f"{len(files)} files")

    root = Path(
        snapshot_download(
            repo_id, repo_type="dataset", revision=revision, allow_patterns=["meta/*", "meta/**", "data/**"]
        )
    )
    info = json.loads((root / "meta/info.json").read_text())
    feats = info.get("features", {})

    # --- format -----------------------------------------------------------------
    ver = info.get("codebase_version")
    (rep.ok if ver == "v3.0" else rep.fail)("codebase_version", f"{ver} (LeRobot 0.6.0 reads v3.0)")
    fps = info.get("fps")
    (rep.ok if fps == EXPECTED_FPS else rep.fail)("fps", f"{fps} (expected {EXPECTED_FPS})")
    rt = info.get("robot_type")
    (rep.ok if rt == "mecharm270" else rep.warn)("robot_type", str(rt))

    for key in ("observation.state", "action"):
        f = feats.get(key)
        if f is None:
            rep.fail(key, "missing")
            continue
        shape, names = f.get("shape"), f.get("names")
        if shape != [7]:
            rep.fail(key, f"shape {shape}, the kit's rollout needs [7] (6 joints + pump)")
        elif names != EXPECTED_NAMES:
            rep.fail(key, f"names {names}, expected {EXPECTED_NAMES}")
        else:
            rep.ok(key, "7 values: joint1..6.pos (deg) + pump")

    cams = [k for k, v in feats.items() if v.get("dtype") in ("video", "image")]
    cam = feats.get(CAMERA_KEY)
    if cam is None:
        rep.fail("camera", f"{CAMERA_KEY} missing; image features present: {cams}")
    else:
        h, w = cam["shape"][:2]
        if (h, w) != EXPECTED_HW:
            rep.fail("camera", f"{CAMERA_KEY} is {w}x{h}, expected {EXPECTED_HW[1]}x{EXPECTED_HW[0]}")
        else:
            rep.ok("camera", f"{CAMERA_KEY} {w}x{h}, {cam['dtype']}")
    if len(cams) > 1:
        rep.warn("extra cameras", f"{cams}: the policy will be trained on all of them, the robot must supply all")

    stats_ok = (root / "meta/stats.json").is_file()
    (rep.ok if stats_ok else rep.fail)("stats.json", "present" if stats_ok else "missing: normalization needs it")

    # --- tasks ------------------------------------------------------------------
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    task_list = list(tasks.index) if "task" not in tasks.columns else list(tasks["task"])
    if expect_task is None:
        rep.ok("task text", f"{task_list} (pass --expect-task to enforce one)")
    elif task_list == [expect_task]:
        rep.ok("task text", repr(expect_task))
    else:
        rep.warn("task text", f"{task_list} != [{expect_task!r}]; SmolVLA is conditioned on this text")

    # --- episodes and frames ----------------------------------------------------
    ep_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    eps = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True)
    data_files = sorted((root / "data").rglob("*.parquet"))
    df = pd.concat(
        [pd.read_parquet(p, columns=["observation.state", "action", "timestamp", "frame_index", "episode_index", "index"]) for p in data_files],
        ignore_index=True,
    )

    n_eps = len(eps)
    if n_eps < min_episodes:
        rep.fail("episodes", f"{n_eps} < --min-episodes {min_episodes}")
    elif n_eps < TARGET_EPISODES:
        rep.warn("episodes", f"{n_eps} (fine for a pipeline test; target is {TARGET_EPISODES}+ for a real run)")
    else:
        rep.ok("episodes", str(n_eps))

    tot = info.get("total_frames")
    (rep.ok if len(df) == tot else rep.fail)("frame count", f"{len(df)} rows, info.json says {tot}")

    short = eps[eps["length"] < CHUNK_SIZE]
    if len(short):
        rep.fail("episode length", f"episodes {short['episode_index'].tolist()} shorter than {CHUNK_SIZE} frames")
    else:
        rep.ok("episode length", f"{eps['length'].min()}..{eps['length'].max()} frames")

    s = np.stack(df["observation.state"].to_numpy())
    a = np.stack(df["action"].to_numpy())
    if not (np.isfinite(s).all() and np.isfinite(a).all()):
        rep.fail("finite values", "NaN or inf in state/action")
    else:
        rep.ok("finite values")
    pump_vals = np.unique(np.concatenate([s[:, 6], a[:, 6]]))
    if pump_vals.min() < 0 or pump_vals.max() > 1:
        rep.fail("pump range", f"values outside [0, 1]: {pump_vals[:10]}")
    else:
        rep.ok("pump range", f"values {pump_vals[:6].tolist()}")

    bad_ts = []
    for ep, g in df.groupby("episode_index"):
        g = g.sort_values("frame_index")
        fi = g["frame_index"].to_numpy()
        if not np.array_equal(fi, np.arange(len(g))):
            bad_ts.append(f"ep{ep}: frame_index gaps")
        elif np.abs(g["timestamp"].to_numpy() - fi / fps).max() > 1e-3:
            bad_ts.append(f"ep{ep}: timestamps drift from frame_index/fps")
    (rep.fail if bad_ts else rep.ok)("timestamps", "; ".join(bad_ts[:5]) or f"continuous at 1/{fps} s")

    # --- videos (by name only) --------------------------------------------------
    if cam is not None:
        ck, fk = f"videos/{CAMERA_KEY}/chunk_index", f"videos/{CAMERA_KEY}/file_index"
        missing = []
        for _, e in eps.iterrows():
            path = info["video_path"].format(video_key=CAMERA_KEY, chunk_index=int(e[ck]), file_index=int(e[fk]))
            if path not in files:
                missing.append(path)
        (rep.fail if missing else rep.ok)("video files", f"missing {sorted(set(missing))[:3]}" if missing else "all referenced mp4 present")

    # --- content (what a person should look at) ---------------------------------
    table = episode_table(df, fps)
    spikes = table[table["spike_frames"] > 0]
    if len(spikes):
        rep.warn(
            "joint spikes",
            f"{int(spikes['spike_frames'].sum())} frames jump > {SPIKE_DEG_PER_FRAME:.0f} deg in 1/{fps} s "
            f"(max {table['max_jump_deg'].max()} deg): likely read glitches; the model will imitate them",
        )
    else:
        rep.ok("joint spikes", "none")
    wraps = table[table["wrap_frames"] > 0]
    if len(wraps):
        rep.warn(
            "angle wrap",
            f"episodes {wraps['episode'].tolist()} jump ~360 deg in one frame: a joint (usually joint6) crosses "
            "+-180 and its reading flips sign. The model sees a full turn and may command one on the robot: "
            "keep that joint away from +-180 when recording",
        )
    else:
        rep.ok("angle wrap", "no joint crosses +-180")
    multi = table[table["pump_on_events"] != 1]
    if len(multi):
        rep.warn("pump events", f"episodes with != 1 pump-on: {dict(zip(multi['episode'], multi['pump_on_events']))} (v1 = one pick per episode)")
    else:
        rep.ok("pump events", "one pump-on per episode")
    idle = table[(table["idle_tail_s"] > IDLE_WARN_S) | (table["idle_head_s"] > IDLE_WARN_S)]
    if len(idle):
        rep.warn("idle time", f"{len(idle)} episodes sit still > {IDLE_WARN_S:.0f} s at start or end: trim, or the model learns to wait")
    else:
        rep.ok("idle time", f"< {IDLE_WARN_S:.0f} s at both ends")
    eq = float(table["action_eq_state"].mean())
    if eq > 0.9:
        rep.warn("action source", f"action == state in {eq:.0%} of frames: actions are measured positions, not commands")

    summary = {
        "repo_id": repo_id,
        "episodes": n_eps,
        "frames": int(len(df)),
        "fps": fps,
        "tasks": task_list,
        "failed": rep.failed,
        "checks": [dict(zip(("level", "check", "message"), r)) for r in rep.rows],
        "per_episode": table.to_dict(orient="records"),
    }
    return rep, table, summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("repo_id")
    p.add_argument("--revision")
    p.add_argument("--expect-task", help="the one task sentence every episode should carry")
    p.add_argument("--min-episodes", type=int, default=1)
    p.add_argument("--json", type=Path, help="also write the report as JSON here")
    args = p.parse_args(argv)

    rep, table, summary = validate(args.repo_id, args.revision, args.expect_task, args.min_episodes)
    print(f"\nDataset {args.repo_id}")
    rep.print()
    if table is not None:
        print("\nPer episode:")
        with pd.option_context("display.width", 200, "display.max_rows", 40):
            print(table.to_string(index=False))
    print(f"\n{'FAIL: fix the dataset before training' if rep.failed else 'PASS: ready to train'}\n")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2, default=str))
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
