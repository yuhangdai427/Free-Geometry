# Evaluation

All results use the evaluation of the [DVLT](https://github.com/nv-tlabs/dvlt) benchmark unchanged, apart from the two
small fixes in `patches/dvlt.patch` (below). The adaptation never reads ground truth; only this evaluation does.

## Protocol

- **Data:** DTU (22 scenes), ETH3D (13), 7-Scenes (18) and ScanNet++ (50), 32 views per scene, sampled uniformly.
- **Precision:** fp16 for every model, frozen and adapted.
- **Evaluation seeds:** each table value is the mean over three evaluation seeds. Seed 0 is DVLT's uniform grid; seeds 1
  and 2 shift the grid by 1/3 and 2/3 of a step (environment variable `EVAL_SEED`, added by our patch). Each seed is a
  different set of 32 views of the same scene, so the three runs of a scene are not repeats.
- **Metrics:**

  | Metric | Better | Meaning |
  |---|:-:|---|
  | AUC@3, AUC@30 | ↑ | area under the accuracy curve, up to 3° or 30°, of the relative pose error of every view pair (the larger of its rotation and translation-direction errors) |
  | Rel. L2 | ↓ | mean of ‖predicted − true point‖ / ‖true point‖ over the world points built from the predicted depth and cameras, after DVLT's alignment (`absrel_depth`) |
  | IR | ↑ | inlier ratio: the share of those points whose relative error is below 3 % (`inlier_depth@3%`) |

  `metrics.json` also contains DVLT's other pose and depth metrics, such as AUC@5, median rotation and translation error,
  and per-frame depth Abs Rel and δ<1.25.

What `patches/dvlt.patch` changes in the evaluation:
- The Umeyama alignment is computed in float64. In float32 the rotation was not always orthonormal on some GPUs.
- `EVAL_SEED` selects the evaluation seed, as above.

## Full benchmark

```bash
# main comparison: VGGT and DA3-G, with the three baselines
python scripts/run_benchmark.py --model vggt,da3 --method frozen,free_geometry,test3r,tco,self_geometry --eval-seeds 0,1,2
# the same recipe on VGGT-Omega, Pi3 and DVLT
python scripts/run_benchmark.py --model vggt_omega,pi3,dvlt --method frozen,free_geometry --eval-seeds 0,1,2
# the consensus target, evaluated directly
python scripts/run_benchmark.py --model all --method consensus --eval-seeds 0,1,2
# tables
python scripts/summarize.py --eval-seeds 0,1,2
```

How the runs are organized:
- Free Geometry and the baselines run one process per scene. The frozen model and the consensus run one process per
  dataset.
- Finished runs are skipped, so the same command resumes after an interruption. `--retries` re-runs failed runs.
- `--dataset eth3d,dtu` and `--scenes 0,1` restrict the set. `--dry-run` lists the commands only.
- To use several GPUs, or two processes on one GPU of 46 GB (enough for every method except the all-weights ablation and
  Test3R with DA3-G), start one `run_benchmark.py` per process on disjoint `--dataset` or `--scenes` lists, with the
  same `--out`. `CUDA_VISIBLE_DEVICES` selects the GPU. `frozen` and `consensus` are one run per dataset and ignore
  `--scenes`: give them to one process only.

Free Geometry on all five models and three seeds is about 1,500 scene runs, on the order of 50 GPU hours. The baselines
take extra time; TCO and Self-Geometry are the slowest.

## Summary tables

`summarize.py` writes `outputs/summary.md` and `outputs/summary.json`. For each model, method and dataset they report
AUC@3, AUC@30, Rel. L2 and IR:
- **Each value:** the mean over scenes, then the mean over the evaluation seeds, ± the standard deviation over the seeds.
- **Mean (abs.):** the mean over the four datasets.
- **Mean (rel. %):** the relative change against the frozen model, computed per dataset and seed, then averaged.

## Expected numbers

A re-run should match the numbers of the paper up to small differences:
- **GPU type:** fp16 results differ slightly between GPU types.
- **Non-deterministic backward pass:** two runs of the same scene differ a little after the first step. Single scenes
  can move by about ±2 AUC@3, and dataset means by much less. The differences are larger for DA3-G and TCO.

For a quick check of a new installation, run VGGT on ETH3D scene 0 with evaluation seed 0. On an RTX 6000 Ada we get
AUC@3 / IR / Rel. L2 = 55.5 / 85.3 / 0.0225 for Free Geometry:

```bash
python scripts/run_scene.py --model vggt --method free_geometry --dataset eth3d --scene 0
```
