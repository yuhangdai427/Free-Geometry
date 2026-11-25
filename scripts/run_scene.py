"""Run one method on one scene (or, for frozen / consensus, on one dataset) of the DVLT benchmark.

  python scripts/run_scene.py --model vggt --method free_geometry --dataset eth3d --scene 0

Ablations change the typed configuration (free_geometry/config.py), e.g. --set "students.views=[32]" --set students.per_step=1
(no masking), --set "loss.terms=[pose,depth]", --set "consensus.members=''" (the single benchmark-order pass as the target).
"""

import argparse

from _cli import parse_overrides
from free_geometry.benchmark import runner
from free_geometry.config import METHODS, MODELS
from free_geometry.benchmark.datasets import DATASETS


def main():
    """Parse the arguments, plan the run and execute it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, choices=MODELS)
    ap.add_argument('--method', required=True, choices=METHODS)
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--scene', type=int, default=None, help='scene index (Free Geometry and baselines; default 0)')
    ap.add_argument('--eval-seed', type=int, default=0, help='evaluation seed: 0, 1, 2 shift the uniform 32-view grid')
    ap.add_argument(
        '--set', action='append', default=[], metavar='KEY=VALUE', help='Free Geometry config override (ablations)'
    )
    ap.add_argument('--baseline-set', action='append', default=[], metavar='KEY=VALUE', help='baseline option override')
    runner.add_common_arguments(ap)
    a = ap.parse_args()
    paths = runner.paths_from(a, ap)
    n_scenes = DATASETS[a.dataset].n_scenes
    if a.scene is not None and not 0 <= a.scene < n_scenes:
        ap.error(f'--scene {a.scene}: {a.dataset} has scenes 0..{n_scenes-1}')
    scenes = [a.scene if a.scene is not None else 0] if a.method in runner.PER_SCENE_METHODS else None
    runs = runner.plan(
        [a.model],
        [a.method],
        [a.dataset],
        [a.eval_seed],
        scenes,
        parse_overrides(a.set),
        parse_overrides(a.baseline_set),
    )
    if not runs:
        ap.error(f'{a.method} is not defined for {a.model} (configs/baselines.yaml)')
    runner.execute_all(runs, paths, a.timeout, retries=0, dry_run=a.dry_run)


if __name__ == '__main__':
    main()
