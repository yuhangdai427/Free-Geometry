# Running Free Geometry

Prerequisites: the environment and `third_party/` from [Installation](INSTALL.md), weights
([Models](MODELS.md)) and data ([Datasets](DATASETS.md)) with `FG_DATA_ROOT` set.

## One scene

```bash
python scripts/run_scene.py --model vggt --method free_geometry --dataset eth3d --scene 0
```

This builds the consensus with the frozen model, adapts the normalization layers for 20 steps, evaluates the adapted
model on all 32 views, and restores the released weights. On one GPU this takes about two minutes per scene. VGGT needs
about 15 GB of memory; DA3-G on ScanNet++, the most expensive setting, needs 17.4 GB.

| Flag | Values |
|---|---|
| `--model` | `vggt`, `da3`, `vggt_omega`, `pi3`, `dvlt` |
| `--method` | `free_geometry`; `frozen` (the released model); `consensus` (the consensus target itself); `tco`, `test3r`, `self_geometry` (baselines, VGGT and DA3-G) |
| `--dataset` | `dtu`, `eth3d`, `7scenes`, `scannetpp` |
| `--scene` | scene index (default 0); `frozen` and `consensus` run the whole dataset in one process |
| `--eval-seed` | `0`, `1`, `2`: which of the three uniform 32-view grids is evaluated |
| `--set KEY=VALUE` | override a Free Geometry setting (below); repeatable |
| `--baseline-set KEY=VALUE` | override a baseline option |
| `--dry-run` | print the DVLT command and write the run's configuration without running it |
| `--data-root`, `--weights`, `--third-party`, `--out` | locations (defaults `data/`, `weights/`, `third_party/`, `outputs/`; env `FG_DATA_ROOT`, `FG_WEIGHTS`, `FG_THIRD_PARTY`) |

A quick functional check with two steps:

```bash
python scripts/run_scene.py --model vggt --method free_geometry --dataset eth3d --scene 0 --set optim.steps=2
```

## Outputs

Each run is named `<method>_<model>_<dataset>_seed<k>[_scene<i>]` and writes, under `outputs/`:

| File | Contents |
|---|---|
| `work/outputs/<run>/<time>/test_results/<dataset>/metrics.json` | DVLT's metrics, per sequence and aggregated |
| `configs/<run>.yaml` | the run's complete configuration |
| `logs/<run>.log` | the full output |
| `logs/<run>.jsonl` | Free Geometry's per-step trace (losses, gradient norms, skipped students, time, memory), or the baseline's log |
| `status.jsonl` | one line per finished or failed run |

## Settings

The defaults in `free_geometry/config.py` are the paper's protocol, the same for every model. The model config files
change only what is listed in [Models](MODELS.md#how-a-model-is-wired-in).

| Setting | Default | Meaning |
|---|---|---|
| `consensus.members` | `refs8;rand30:2;rand28:2;rand26:2;rand24:2` | the benchmark-order pass, 7 other reference orders and 8 random near-full subsets: 16 passes |
| `students.views`, `students.per_step` | `[16]`, `2` | two students of 16 views per step |
| `students.keep_reference_view` | `true` | every student contains view 0 (the evaluated reference) in the benchmark order |
| `students.skip_below_deg` | `0.5` | τ: a student within τ of the consensus (median rotation + translation-direction error) gives no gradient |
| `optim.steps`, `optim.lr` | `20`, `3e-4` | AdamW (β 0.9 / 0.999, weight decay 0.05), 20 % linear warm-up, cosine decay to 1e-3 of the peak |
| `optim.trainable` | `norm` | the weights and biases of all normalization layers |
| `loss.terms` | `[pose, relational, depth]` | each term's gradient is normalized to unit norm; the sum is clipped at 1 |
| `seed` | `0` | redraws the student subsets (the consensus subsets keep their own fixed seed) |
| `save_params` | none | save the adapted normalization parameters of a scene to a file |
| `load_params` | none | for `frozen` / `consensus` runs: start from saved adapted parameters |

Consensus member tokens: `refsK` (K reference orders, including the base pass), `randL:C` (C random subsets of L views),
`winL:S` (contiguous windows), `coverL:C` (subsets that together cover every view), `permC` (random orders of all views).
For example, a 64-pass consensus is `--set consensus.members="refs32;rand30:8;rand28:8;rand26:8;rand24:8"`.

## Ablations

Each ablation of the paper is an override of the same configuration:

| Ablation | Override |
|---|---|
| teacher of 16 or 24 views per pass | `--set consensus.members=rand16:16 --set consensus.include_base_pass=false` |
| single-pass target | `--set "consensus.members=''"` |
| student length M = 4 / 8 / 32 | `--set "students.views=[4]" --set students.per_step=8` (M = 8: `[8]` and 4; M = 32: `[32]` and 1) |
| without a loss term | `--set "loss.terms=[relational,depth]"` (here without the pose term) |
| all backbone weights | `--set optim.trainable=all --set optim.lr=1e-6` (VGGT also `--set memory.fp16_frozen_weights=false`) |
| method seed | `--set seed=1` |

One further option, not used in the paper: LoRA adapters on the backbone instead of the normalization layers
(`--set optim.trainable=lora --set optim.lora_rank=16 --set optim.lr=1e-3`; VGGT and DA3-G).

Training all backbone weights needs much more memory: about 41 GB for VGGT and 51 GB for DA3-G on ScanNet++.

A run with `--set` or `--baseline-set` gets a suffix made from its overrides, for example
`free_geometry_vggt_eth3d_seed0_scene0_set-1a2b3c4d`, so an ablation never replaces or skips a run of the paper's protocol.
`python scripts/summarize.py --tag _set-1a2b3c4d` writes the tables of one ablation (`summary_set-1a2b3c4d.md`), against
the frozen model.

## Baselines

```bash
python scripts/run_scene.py --model da3 --method tco --dataset eth3d --scene 0
```

The baselines run inside the same DVLT evaluation as Free Geometry, from the released weights, one scene per process:
- **TCO**: the official code with its per-dataset settings.
- **Test3R** and **Self-Geometry**: reimplemented following their papers.

Three learning rates are scaled by a factor chosen on a tuning split: one training sequence of each 7-Scenes room,
disjoint from the test sequences. The factors are Test3R on VGGT ×0.3, Test3R on DA3-G ×3 and TCO on DA3-G ×0.3
(`configs/baselines.yaml`). Test3R with DA3-G needs about 36 GB of memory.

## In your own code

The method is model-independent. The entry point is

```python
from free_geometry.method.adaptation import adapt_and_predict
prediction = adapt_and_predict(adapter, batch, accelerator, cfg)
```

The arguments are:
- `adapter`: one of the model adapters in `free_geometry/models/`, which wraps DVLT's model wrapper.
- `batch`: a DVLT batch of one scene (images, plus any fields the wrapper reads).
- `cfg`: a `FreeGeometryConfig`, for example `free_geometry.config.free_geometry_config('vggt')`.

The package is not pip-installed: put the repository root and DVLT on the path
(`export PYTHONPATH=$PWD:$PWD/third_party/dvlt/src`, plus the model repositories in `third_party/` that you use).
`free_geometry/benchmark/entry.py` shows how the benchmark builds the adapter and calls it from inside DVLT's
`predict`. The scripts run on DVLT test datasets. To adapt to your own image sequences, provide them as a DVLT test
dataset. The adaptation itself does not use ground truth: only the evaluation reads it.

## Notes

- Results in fp16 can differ slightly between GPU types.
- The GPU backward pass is not deterministic, so two runs of the same scene differ a little after the first step. The
  difference is larger for DA3-G, and larger still for TCO.
- `PYTHONPATH=.:third_party/dvlt/src python tests/test_cpu.py` checks the configuration, run planning and one toy
  adaptation on the CPU, without weights or data.
