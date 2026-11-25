<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner_dark.png">
  <img src="assets/banner_light.png" width="760" alt="Free Geometry: Refining 3D Reconstruction from Stronger Versions of Itself">
</picture>

<p>
  <b>Yuhang Dai</b> &nbsp;·&nbsp; <sup>✉</sup><b>Xingyi Yang</b><br>
  <sub><a href="https://lglabpolyu.github.io/">Learning &amp; Generation Lab</a>, The Hong Kong Polytechnic University</sub><br>
  <sub><sup>✉</sup> Corresponding author</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2604.14048"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2604.14048-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white"></a>
  <a href="https://free-geometry.github.io/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-2f8f7a?style=for-the-badge&logo=googlechrome&logoColor=white"></a>
  <a href="./LICENSE"><img alt="License" src="https://img.shields.io/badge/License-CC_BY_4.0-1f2937?style=for-the-badge"></a>
</p>

<table>
  <tr>
    <td align="center" width="150"><b>No 3D labels</b><br><sub>images only</sub></td>
    <td align="center" width="150"><b>~2 min</b><br><sub>per scene, one GPU</sub></td>
    <td align="center" width="150"><b>0.29 M</b><br><sub>trainable parameters</sub></td>
    <td align="center" width="150"><b>5 models</b><br><sub>one recipe</sub></td>
  </tr>
</table>

<img src="assets/teaser.jpg" width="100%" alt="Frozen VGGT and DA3-G versus Free Geometry on a ScanNet++ scene, and the relative gain on five models">

<p>
  <a href="#-updates">Updates</a> &nbsp;·&nbsp;
  <a href="#-how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#-results">Results</a> &nbsp;·&nbsp;
  <a href="#-quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#-documentation">Docs</a> &nbsp;·&nbsp;
  <a href="#-citation">Citation</a>
</p>

</div>

> **TL;DR.** A feed-forward 3D reconstruction model becomes its own teacher at test time. Its consensus over many passes
> on the full scene supervises the same model on partial views, and only its normalization layers are updated. After
> about two minutes, the adapted model reconstructs the whole scene better, using nothing but that scene's images.

## 🔥 Updates

- **2026.11.24:** Paper v2 on [arXiv](https://arxiv.org/abs/2604.14048), with the new title *Refining 3D Reconstruction
    from Stronger Versions of Itself*; it describes the method in this code.
- **2026.11.22: Complete revamp, with a much stronger teacher. We strongly recommend this version.**
    - **Stronger teacher:** the target is now a consensus of 16 passes of the frozen model, on reorderings of the views and
    on near-full subsets, fused per frame. It replaces the single long-context pass.
    - **Smaller update:** only the normalization layers are trained (about 0.3 M parameters), for 20 steps.
    - **Five models with one recipe:** VGGT, Depth Anything 3-Giant, VGGT-Ω, π³ and DVLT, all with the same
    hyperparameters.
    - **Baselines:** TCO, Test3R and Self-Geometry for VGGT and DA3-G, run inside the same evaluation.
    - **Benchmark:** everything runs on the [DVLT](https://github.com/nv-tlabs/dvlt) benchmark (DTU, ETH3D, 7-Scenes,
    ScanNet++), averaged over three evaluation seeds.
- **2026.04.15:** The Free Geometry paper and code were released.

## 🧠 How it works

<p align="center"><img src="assets/pipeline.jpg" width="100%" alt="Free Geometry pipeline"></p>

1. **Teacher.** The frozen model reconstructs the scene from the longer observation *P* = 16 times (reordered views and
   near-full subsets). The passes are aligned and fused into one fixed consensus.
2. **Students.** At each step, two 16-view subsets (each keeping the reference view) are reconstructed by the model being
   adapted.
3. **Losses.** A relative pose loss, a relational loss and a depth loss tie each student to the consensus. Each term's
   gradient is normalized, and a student already within 0.5° of the consensus is skipped.
4. **Update.** Only the normalization layers change (orange above). After 20 steps the model predicts all views.
   The released weights are restored for the next scene.

## 📊 Results

All numbers are from the paper: DVLT benchmark, 32 views per scene, fp16, mean over three evaluation seeds.

**Five models, one recipe:** relative change against the frozen model (%), averaged over DTU, ETH3D, 7-Scenes and ScanNet++

| | VGGT | DA3-G | VGGT-Ω | π³ | DVLT |
|---|:-:|:-:|:-:|:-:|:-:|
| Pose AUC@3 ↑ | **+15.5** | **+14.9** | **+7.7** | **+1.4** | **+4.4** |
| Pose AUC@30 ↑ | +2.8 | +2.7 | +1.0 | +0.2 | +0.5 |
| Point map Rel. L2 ↓ | −10.8 | −13.0 | −4.6 | −2.6 | −2.3 |
| Point map IR ↑ | +9.6 | +5.6 | +2.2 | +1.0 | +1.3 |

**Camera pose, AUC@3 (↑)**

| Model | DTU | ETH3D | 7-Scenes | ScanNet++ | Mean change |
|---|:-:|:-:|:-:|:-:|:-:|
| VGGT | 95.6 | 35.3 | 11.5 | 16.0 | |
| **+ Free Geometry** | **96.8** | **41.3** | **12.3** | **21.7** | **+15.5 %** |
| Depth Anything 3-Giant | 85.9 | 58.8 | 13.6 | 21.9 | |
| **+ Free Geometry** | **91.1** | **63.1** | 13.6 | **31.8** | **+14.9 %** |

**Point map, inlier ratio IR (%, ↑)**

| Model | DTU | ETH3D | 7-Scenes | ScanNet++ | Mean change |
|---|:-:|:-:|:-:|:-:|:-:|
| VGGT | 95.5 | 57.6 | 70.3 | 62.8 | |
| **+ Free Geometry** | **95.6** | **67.7** | **71.6** | **74.6** | **+9.6 %** |
| Depth Anything 3-Giant | 96.8 | 63.2 | 70.8 | 58.4 | |
| **+ Free Geometry** | **97.1** | **67.1** | **72.0** | **66.8** | **+5.6 %** |

Mean change: the relative change against the frozen model, per dataset, averaged over the four datasets. With the same
settings, the best of the three baselines changes AUC@3 by +0.9 % (VGGT, Test3R) and +1.9 % (DA3-G, TCO). The full
tables, with AUC@30 and Rel. L2, are in the paper.

<details>
<summary><b>Other models, hard scenes and out-of-domain data</b></summary>

**Same recipe on three more models** (mean over the four datasets)

| Model | AUC@3 ↑ | AUC@30 ↑ | Rel. L2 ↓ | IR ↑ |
|---|:-:|:-:|:-:|:-:|
| VGGT-Ω | 52.1 → **55.7** | 91.0 → **91.9** | 0.0245 → **0.0234** | 83.8 → **85.6** |
| π³ | 49.6 → **50.2** | 90.1 → **90.3** | 0.0225 → **0.0219** | 83.9 → **84.6** |
| DVLT | 59.8 → **62.8** | 93.4 → **93.9** | 0.0221 → **0.0215** | 85.1 → **86.1** |

**Challenging scenes** (VGGT)

| Setting | AUC@3 ↑ | AUC@30 ↑ | Rel. L2 ↓ | IR ↑ |
|---|:-:|:-:|:-:|:-:|
| ETH3D, 30 % of the views occluded | 34.6 → **38.7** | 81.2 → **84.7** | 0.0750 → **0.0604** | 53.5 → **62.4** |
| Transparent objects (B-TOGE) | 65.4 → **78.8** | 96.5 → **98.3** | 0.1157 → **0.1142** | 34.8 → **34.9** |
| RealX3D (low light, smoke, defocus, …) | 84.9 → **85.8** | 98.8 → **98.9** | 0.0308 → **0.0304** | 83.9 → **84.3** |

**Out of domain** (OmniGeo, rendered game worlds, SelfEvo protocol)

| Model | Adapts on | AUC@5 ↑ | AUC@30 ↑ | Depth Abs Rel ↓ | δ<1.25 ↑ |
|---|---|:-:|:-:|:-:|:-:|
| VGGT | – | 45.2 | 72.7 | 0.180 | 0.760 |
| **+ Free Geometry** | the test scene | **52.7** | **80.0** | **0.156** | **0.811** |
| SelfEvo | videos of the domain | 58.3 | 87.3 | 0.124 | 0.867 |
| **+ Free Geometry** | both | **64.4** | **91.6** | **0.118** | **0.875** |

</details>

<p align="center"><img src="assets/qual_main.jpg" width="100%" alt="Point maps before and after Free Geometry"></p>

<details>
<summary><b>More qualitative results</b></summary>
<p align="center"><img src="assets/qual_models.jpg" width="100%" alt="Five models"></p>
<p align="center"><img src="assets/qual_hard.jpg" width="100%" alt="Hard scenes"></p>
<p align="center"><img src="assets/qual_ood.jpg" width="100%" alt="Out-of-domain scenes"></p>
</details>

## 🚀 Quick start

The commands below are the short version of [Installation](docs/INSTALL.md), [Models](docs/MODELS.md) and
[Datasets](docs/DATASETS.md).

```bash
git clone https://github.com/yuhangdai427/Free-Geometry.git && cd Free-Geometry
conda create -n fg python=3.11 -y && conda activate fg
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
bash setup_third_party.sh                    # DVLT, VGGT, DA3, VGGT-Ω, π³, TCO, LightGlue at fixed commits -> third_party/
PYTHONPATH=.:third_party/dvlt/src python tests/test_cpu.py   # CPU self-test, no GPU, weights or data needed
python scripts/fetch_weights.py --models vggt
# prepare at least ETH3D inside third_party/dvlt/datasets (docs/DATASETS.md, section 2), then:
export FG_DATA_ROOT=$PWD/third_party/dvlt/datasets

python scripts/run_scene.py --model vggt --method free_geometry --dataset eth3d --scene 0
```

Reproduce the paper's tables:

```bash
python scripts/run_benchmark.py --model vggt,da3 --method frozen,free_geometry,test3r,tco,self_geometry --eval-seeds 0,1,2
python scripts/run_benchmark.py --model vggt_omega,pi3,dvlt --method frozen,free_geometry --eval-seeds 0,1,2
python scripts/summarize.py --eval-seeds 0,1,2
```

## 📚 Documentation

| Guide | Contents |
|---|---|
| [Installation](docs/INSTALL.md) | requirements, the Python environment, third-party code, an installation check, locations and troubleshooting |
| [Datasets](docs/DATASETS.md) | download DTU, ETH3D, 7-Scenes and ScanNet++, and prepare them inside the DVLT checkout |
| [Models](docs/MODELS.md) | where each model's weights come from, how they are checked, and where they go |
| [Running Free Geometry](docs/RUNNING.md) | one scene, all methods, settings, ablations, and the Python entry point |
| [Evaluation](docs/EVALUATION.md) | the full benchmark, evaluation seeds, metrics, the summary tables, and expected numbers |

## 🗂️ Repository layout

```
free_geometry/
  config.py            typed configuration; the defaults are the paper's protocol
  method/              model-independent method: consensus, students, losses, trainable parameters, adaptation loop
  models/              one adapter per model with a shared interface: vggt, da3, vggt_omega, pi3, dvlt
  tta_baselines/       TCO, Test3R and Self-Geometry for VGGT and DA3-G
  benchmark/           DVLT entry classes, run planning, datasets, summary tables
configs/               per-model settings and baseline settings
scripts/               run_scene.py, run_benchmark.py, summarize.py, fetch_weights.py
patches/               our small changes to DVLT and VGGT (applied by setup_third_party.sh)
tests/test_cpu.py      CPU self-test (no GPU, weights or data; needs third_party/dvlt)
docs/                  the guides above
```

## 🙏 Acknowledgements

This work builds on [DVLT](https://github.com/nv-tlabs/dvlt), [VGGT](https://github.com/facebookresearch/vggt),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3),
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega), [π³](https://github.com/yyfz/Pi3),
[TCO](https://github.com/cvlab-stonybrook/TCO) and [LightGlue](https://github.com/cvg/LightGlue). We thank their authors
for releasing code and weights. Each of them keeps its own licence.

## 📝 Citation

```bibtex
@misc{dai2026freegeometryrefining3d,
  title={Free Geometry: Refining 3D Reconstruction from Stronger Versions of Itself},
  author={Yuhang Dai and Xingyi Yang},
  year={2026},
  eprint={2604.14048},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2604.14048}
}
```

## ⚖️ License

The code in `free_geometry/`, `scripts/` and `configs/` is released under the Creative Commons Attribution 4.0 International
licence (CC BY 4.0, see `LICENSE`). The files in `patches/` modify third-party repositories and are under the licence of the
repository each one modifies. The third-party code is cloned by `setup_third_party.sh` from its original repositories and is
not redistributed here; it and all model weights keep their own licences.

<br>
<p align="center">
  <a href="https://lglabpolyu.github.io/"><img src="assets/lg_lab_logo.png" height="40" alt="Learning &amp; Generation Lab, PolyU"></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://free-geometry.github.io/"><img src="assets/logo.svg" height="40" alt="Free Geometry"></a>
</p>
