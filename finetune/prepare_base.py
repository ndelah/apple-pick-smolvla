"""Make a copy of lerobot/smolvla_base whose config names OUR camera and OUR state/action sizes.

Why: smolvla_base's config declares cameras observation.images.camera1..3 and a
6-value state/action. Our data has observation.images.standing_cam and 7 values.
LeRobot's usual fix is `--rename_map` at training time, but the rename is stored
in the checkpoint's preprocessor and the kit's rollout (LeLab) overrides it with
an empty map, so the robot would feed `standing_cam` to a model that only knows
`camera1` and stop with "All image features are missing".

The weights don't depend on camera names or on the 6-vs-7 sizes (state and
action are padded to 32 inside the model), so rewriting the config is enough:
the fine-tuned checkpoint then takes exactly what the MechArm adapter sends.

Usage (inside the job; needs huggingface_hub only):
    python prepare_base.py --base lerobot/smolvla_base --dataset <repo> --out /work/base
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


def dataset_features(repo_id: str) -> tuple[dict, dict]:
    info = json.loads(Path(hf_hub_download(repo_id, "meta/info.json", repo_type="dataset")).read_text())
    inputs, outputs = {}, {}
    for key, f in info["features"].items():
        if key == "action":
            outputs[key] = {"type": "ACTION", "shape": list(f["shape"])}
        elif key == "observation.state":
            inputs[key] = {"type": "STATE", "shape": list(f["shape"])}
        elif key.startswith("observation.images.") and f["dtype"] in ("video", "image"):
            h, w, c = f["shape"]
            inputs[key] = {"type": "VISUAL", "shape": [c, h, w]}
    if "action" not in outputs or not any(v["type"] == "VISUAL" for v in inputs.values()):
        raise SystemExit(f"{repo_id}: need an action and at least one camera, got {list(info['features'])}")
    return inputs, outputs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="lerobot/smolvla_base")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    snapshot_download(args.base, local_dir=args.out)
    cfg_path = args.out / "config.json"
    cfg = json.loads(cfg_path.read_text())
    before = {k: v["shape"] for k, v in {**cfg["input_features"], **cfg["output_features"]}.items()}

    inputs, outputs = dataset_features(args.dataset)
    for key, f in {**inputs, **outputs}.items():
        limit = cfg.get("max_state_dim" if f["type"] == "STATE" else "max_action_dim")
        if f["type"] in ("STATE", "ACTION") and limit and f["shape"][0] > limit:
            raise SystemExit(f"{key} has {f['shape'][0]} values, the model pads to at most {limit}")
    cfg["input_features"], cfg["output_features"] = inputs, outputs
    cfg_path.write_text(json.dumps(cfg, indent=4))

    after = {k: v["shape"] for k, v in {**inputs, **outputs}.items()}
    print(f"[prepare_base] {args.base} -> {args.out}")
    print(f"  features before: {before}")
    print(f"  features after:  {after}")


if __name__ == "__main__":
    main()
