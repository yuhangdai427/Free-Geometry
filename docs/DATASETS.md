# Datasets

Free Geometry is evaluated on the four test sets of the [DVLT](https://github.com/nv-tlabs/dvlt) benchmark. We use DVLT's
own data loaders and preprocessing unchanged, so the simplest setup prepares the data **inside the DVLT checkout** that
`setup_third_party.sh` creates (`third_party/dvlt`). DVLT's own default data root is `third_party/dvlt/datasets`.

| Dataset | Scenes | Our `--dataset` | Folder under the data root | Source |
|---|:-:|---|---|---|
| DTU | 22 | `dtu` | `test/dtu` | MVSNet-preprocessed DTU, as distributed by Spann3R |
| ETH3D | 13 | `eth3d` | `test/eth3d` | ETH3D high-resolution multi-view, DSLR training scenes |
| 7-Scenes | 18 | `7scenes` | `test/sevenscenes` | Microsoft 7-Scenes, with SimpleRecon's projected depth |
| ScanNet++ | 50 | `scannetpp` | `test/scannetpp` | ScanNet++ DSLR, split `nvs_sem_val` |

Each scene is evaluated on 32 views sampled uniformly. Only the `test/` part is needed.

## 0. Setup

```bash
bash setup_third_party.sh          # once: clones DVLT (and the models) into third_party/
cd third_party/dvlt
export PYTHONPATH=$PWD/src         # DVLT's modules, without installing it
mkdir -p datasets/test
```

Every command below runs from `third_party/dvlt`. Some preprocessing steps need extra packages that Free Geometry
itself does not need. Each step names them.

## 1. DTU

Download only; no preprocessing. Follow Spann3R's instructions for the MVSNet-preprocessed DTU test set:
<https://github.com/HengyiWang/spann3r/blob/main/docs/data_preprocess.md#dtu>. Place one folder per scan under
`datasets/test/dtu`:

```text
datasets/test/dtu/scanN/
  images/00000000.jpg ...
  cams/00000000_cam.txt ...       # MVSNet camera format (world-to-camera)
  depths/00000000.npy ...         # depth in millimetres
  binary_masks/00000000.png ...   # foreground masks
```

## 2. ETH3D

Source: <https://www.eth3d.net/datasets#high-res-multi-view>. DVLT's script downloads the undistorted DSLR images, both
calibrations and the ground-truth depth of the 13 scenes. Then it maps the depth onto the undistorted cameras. Needs
`wget` and `7z` (`conda install -c conda-forge p7zip`), and `pycolmap` plus OpenCV with OpenEXR for the second step.

```bash
bash src/dvlt/scripts/preprocess/eth3d/download.sh datasets/test/eth3d
python -m dvlt.scripts.preprocess.eth3d.undistort_depth --root datasets/test/eth3d
```

Details: `third_party/dvlt/src/dvlt/scripts/preprocess/preprocess_eth3d.md`.

## 3. 7-Scenes

Source: Microsoft 7-Scenes (chess, fire, heads, office, pumpkin, redkitchen, stairs). Download and preprocess the data
with SimpleRecon's script, which also writes the projected pseudo-ground-truth depth (`frame-*.depth.proj.png`):
<https://github.com/nianticlabs/simplerecon/blob/main/data_scripts/7scenes_preprocessing.py>. Then place the result under
`datasets/test/sevenscenes`:

```text
datasets/test/sevenscenes/<scene>/
  TrainSplit.txt  TestSplit.txt
  seq-XX/frame-000000.color.png  frame-000000.depth.proj.png  frame-000000.pose.txt ...
```

The 18 test scenes are the test sequences of the seven rooms (DVLT reads `TestSplit.txt`). Intrinsics are fixed (focal
length 525, principal point at the image centre).

Details: `third_party/dvlt/src/dvlt/scripts/preprocess/preprocess_7scenes.md`.

## 4. ScanNet++

Source: <https://kaldir.vc.in.tum.de/scannetpp/>. Register, accept the licence and fetch the DSLR data and the aligned
meshes with the official downloader. Only the validation split `nvs_sem_val` is needed. DVLT renders metric depth from
the mesh through the fisheye camera and rectifies images and depth to a pinhole model. This needs PyTorch3D, built
against your installed PyTorch:

```bash
conda install -c nvidia cuda-toolkit=12.8                   # nvcc matching your PyTorch's CUDA (cu128 here)
pip install ninja fvcore iopath
FORCE_CUDA=1 pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation

python -m dvlt.scripts.preprocess.scannetpp.preprocess \
    --data_root /path/to/scannetpp_raw --output_root datasets --splits nvs_sem_val \
    --bin_size 128 --max_faces_per_bin 200000                 # optional: faster rasterization
```

Output: `datasets/test/scannetpp/{nvs_sem_val.txt, scannetpp_undistort/<scene>/...}`.

Details: `third_party/dvlt/src/dvlt/scripts/preprocess/preprocess_scannetpp.md`.

## 5. Point Free Geometry to the data

```bash
cd ../..                                              # back to the repository root
export FG_DATA_ROOT=$PWD/third_party/dvlt/datasets    # or pass --data-root to every script
ls $FG_DATA_ROOT/test                                 # dtu  eth3d  scannetpp  sevenscenes
python scripts/run_scene.py --model vggt --method frozen --dataset eth3d --dry-run
```

`FG_DATA_ROOT` (or `--data-root`) is passed to DVLT as `user.data_root`. Any folder with this `test/` layout works,
for example a shared copy outside the checkout. Without the variable, the scripts look for `data/test` in the
repository root.

## Licences

Each dataset has its own terms of use (DTU, ETH3D, 7-Scenes and ScanNet++ licences, and the Spann3R and SimpleRecon
preprocessing code). Accept them at the source. This repository redistributes no data.
