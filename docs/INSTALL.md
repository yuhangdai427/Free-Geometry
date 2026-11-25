# Installation

Tested on Linux with Python 3.11, PyTorch 2.11.0 / torchvision 0.26.0 and CUDA 12.8, on NVIDIA RTX 6000 Ada and
RTX PRO 6000 GPUs.

## Requirements

| | Needed for |
|---|---|
| NVIDIA GPU, 24 GB | Free Geometry on every model (VGGT about 15 GB, DA3-G on ScanNet++ 17.4 GB) |
| NVIDIA GPU, 48 GB | the Test3R baseline with DA3-G (about 36 GB) and the all-weights ablation (41 GB VGGT, 51 GB DA3-G) |
| about 20 GB of disk | the weights of all five models ([Models](MODELS.md)) |
| `git`, `conda` | the steps below |
| CUDA toolkit (`nvcc`) | only the TCO baseline (gsplat compiles its kernels) and the ScanNet++ preprocessing (PyTorch3D) |

## 1. Code and Python environment

```bash
git clone https://github.com/yuhangdai427/Free-Geometry.git && cd Free-Geometry
conda create -n fg python=3.11 -y && conda activate fg
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

For another CUDA version, install the matching PyTorch build first (<https://pytorch.org/get-started/locally/>); the
other packages do not depend on it.

## 2. Third-party code

```bash
bash setup_third_party.sh            # -> third_party/
```

The script clones DVLT, VGGT, Depth Anything 3, VGGT-Ω, π³, TCO and LightGlue at the commits used for the paper and
applies the two patches in `patches/` (to DVLT and VGGT). It can be run again: finished steps are skipped. Nothing is
pip-installed; the scripts put `third_party/` on the Python path of every run. To keep the code elsewhere, pass a folder
(`bash setup_third_party.sh /path/to/third_party`) and set `FG_THIRD_PARTY` to it.

## 3. Check the installation

```bash
PYTHONPATH=.:third_party/dvlt/src python tests/test_cpu.py
```

This runs on the CPU without weights or data: it checks the configurations and the run planning, and adapts a toy model
for a few steps. It ends with `CPU self-test passed`.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 4. Weights and data

- Weights: `python scripts/fetch_weights.py --models vggt` (or all five), see [Models](MODELS.md).
- Data: prepare the DVLT test sets and set `FG_DATA_ROOT`, see [Datasets](DATASETS.md).

Then a first run of one scene:

```bash
python scripts/run_scene.py --model vggt --method free_geometry --dataset eth3d --scene 0
```

[Evaluation](EVALUATION.md#expected-numbers) gives the numbers this run should reach.

## Locations

Every location has a default inside the repository, an environment variable and a flag:

| What | Default | Environment variable | Flag |
|---|---|---|---|
| third-party code | `third_party/` | `FG_THIRD_PARTY` | `--third-party` |
| weights | `weights/` | `FG_WEIGHTS` | `--weights` |
| data (DVLT's `user.data_root`) | `data/` | `FG_DATA_ROOT` | `--data-root` |
| outputs | `outputs/` | | `--out` |

`third_party/`, `weights/`, `data/` and `outputs/` are listed in `.gitignore`.

## Troubleshooting

- **VGGT-Ω download fails with 401 / 403:** the repository is gated. Accept its licence on its Hugging Face page and run
  `hf auth login`.
- **TCO stops while compiling gsplat:** gsplat needs `nvcc` of the same CUDA version as PyTorch
  (`conda install -c nvidia cuda-toolkit=12.8`) and `ninja` (in `requirements.txt`). Only TCO needs it.
- **`patches/... does not apply`:** the folder in `third_party/` holds a different commit or local changes. Remove that
  folder and run `setup_third_party.sh` again.
- **Out of memory:** use one process per GPU; see the memory figures above and in [Running](RUNNING.md).
- **Small differences from the paper:** expected; fp16 results differ between GPU types and the backward pass is not
  deterministic ([Evaluation](EVALUATION.md#expected-numbers)).
