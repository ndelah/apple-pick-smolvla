# apple-pick-smolvla

This repo fine-tunes [SmolVLA](https://huggingface.co/lerobot/smolvla_base) on Hugging Face GPUs
(HF Jobs) for an Elephant Robotics **MechArm 270** with a suction pump. The task is to pick an apple
off a tree and drop it in a box. It was built at the Benelux Robotics Hackathon (Eindhoven, Dec 2026)
for the IMEC & WUR Apple Picking challenge. Data comes from the challenge's LeLab kit (LeRobot 0.6.0).

> **Status (3 Dec 2026):** the CPU smoke test passes end to end (install, validate, base patch, 2 training steps, checkpoint reload as LeLab does it, offline check). The first GPU dry run hasn't run yet.

One HF Job runs the whole chain:

```
validate dataset → patch smolvla_base config → lerobot-train → push checkpoint → offline check → upload report
```

The task definition, model choice and pipeline are described in [docs/finetune-plan.html](docs/finetune-plan.html).

| Piece | Status |
|---|---|
| `lerobot-train`, SmolVLA, `lerobot/smolvla_base`, HF Jobs | already exists (LeRobot 0.6.0) |
| [`finetune/validate.py`](finetune/validate.py) | checks a dataset before it costs GPU time |
| [`finetune/prepare_base.py`](finetune/prepare_base.py) | writes our camera name and 7-value sizes into a copy of smolvla_base's config |
| [`finetune/offline_check.py`](finetune/offline_check.py) | replays recorded episodes through a checkpoint, compares with a hold-still baseline |
| [`finetune/run_job.sh`](finetune/run_job.sh) | what runs inside the GPU container |
| [`finetune/submit.py`](finetune/submit.py) | sends the job to HF under an org |
| [`finetune/smoke_cpu.sh`](finetune/smoke_cpu.sh) | the same job on CPU in Docker, 2 steps, nothing pushed |

## Data the scripts expect

The dataset is in LeRobot v3.0 format at 30 fps, as recorded by the kit's MechArm adapter:

- `observation.images.standing_cam`: 640×480 video
- `observation.state` and `action`: 7 values, `joint1.pos … joint6.pos` (degrees) and `pump` (0/1)

## Dry run on a public dataset

[`jonathanb582/set_clean_20261203_131039`](https://huggingface.co/datasets/jonathanb582/set_clean_20261203_131039)
has exactly this schema. It had 10 episodes (28–53 s each) as of 13:40 CET on 3 Dec 2026 and is still growing.

```bash
uv run finetune/validate.py jonathanb582/set_clean_20261203_131039
```

```bash
uv run finetune/submit.py --namespace <hf-org> --follow
```

The `dryrun` preset runs 300 steps at batch 16 on `a10g-small`, with a 1 h timeout. It takes about
15 min (about 5 of them installing) and costs about $0.25. The model goes to a **private** repo
`<hf-org>/smolvla_<dataset>_dryrun_<time>`. Next to the weights, `offline_check/` holds
report.json, chunks.png, predictions.npz and validate.json.

You need `hf auth login` with a token that can write to the org and run Jobs there. HF Jobs bills
the namespace you pass, and a personal account without Jobs access gets 403.

The dry run has passed when:

1. The job log ends with `done` and a model URL.
2. `offline_check/report.json` has `"beats_hold_baseline": true`. With one episode the check runs on
   training data, so this proves the checkpoint loads and produces sensible actions. It does not
   show how well the model generalizes.
3. Optionally, LeLab's "Run on robot" page loads the model.

## Real run

```bash
uv run finetune/submit.py --namespace <hf-org> --preset full \
    --dataset <hf-org>/apple_pick_v1 \
    --expect-task "Pick the apple and place it in the box" \
    --check-episodes 48 49
```

The `full` preset follows Hugging Face's SmolVLA recipe: batch 64 and 20k steps on `a100-large`
(80 GB, 12 vCPU, $2.50/h), with 8 dataloader workers. HF reports about 4 h on one A100, so expect
about $10. It pushes a checkpoint every 2k steps and has an 8 h timeout. `--flavor`, `--steps`,
`--batch-size`, `--num-workers` and `--timeout` override any preset value. Keep the workers at
about the GPU machine's vCPU count minus 2, because decoding the camera video is the usual bottleneck.

## CPU smoke test (before spending GPU time)

```bash
finetune/smoke_cpu.sh
```

This runs `run_job.sh` in Docker on CPU: validate, base, 2 training steps, and an offline check on 2
samples. Nothing is pushed. It covers everything except CUDA.

## Why the base config is patched instead of using `--rename_map`

`smolvla_base` expects cameras `camera1..3` and a 6-value state. LeRobot's usual fix is
`--rename_map`, but the rename is stored in the checkpoint's preprocessor. LeLab's rollout overrides
it with an empty map, so on the robot the model would get `standing_cam`, which it doesn't know, and
fail with "All image features are missing".

`prepare_base.py` instead writes our feature names into a copy of the base config. The weights stay
the same: they don't depend on camera names, and state and action are padded to 32 inside the model.
`offline_check.py` loads processors with an empty rename map, like LeLab does, to prove this.

## Why not `lerobot-train --job.target=…`

LeRobot 0.6.0 can submit to HF Jobs itself. However, it submits under the personal account, with no
org namespace, and it runs `huggingface/lerobot-gpu:latest`, which is newer than the kit's LeRobot
0.6.0. `submit.py` pins 0.6.0 and runs under an org.

## What the validator flags on the public dataset

None of these block a run, but they are worth fixing in your own recordings:

- **Joint 6 wraps at ±180°** (episodes 2, 4, 5): the reading flips from +179.9° to −179.9°, which looks like a 360° jump. The model may learn to command a full wrist spin. Keep the wrist away from ±180° when recording.
- **10 episodes**: enough for a pipeline test, but a real run needs 50 or more.
- **Task text `apple. pick 1`**: SmolVLA is conditioned on this text, so use one fixed sentence everywhere.
- **The pump turns on 5–8 times per episode**: keep to one pick per episode.
- **About 95 frames jump more than 10° in 1/30 s (up to 60°, not counting wraps)**: these look like read glitches, and the model will imitate them.
- **4 episodes sit still for 6–12 s at the start or end**: trim this, or the model learns to wait.
- **`action == state` in 98% of frames**: the actions are measured positions (hand guiding), not commands.

## License

Apache-2.0
