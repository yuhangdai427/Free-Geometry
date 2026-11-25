"""Run methods on every scene of the benchmark: the cross product of --model, --method, --dataset and --eval-seeds.
Finished runs are skipped, so re-running resumes.

  # main comparison (VGGT, DA3-G), three evaluation seeds
  python scripts/run_benchmark.py --model vggt,da3 \
      --method frozen,free_geometry,test3r,tco,self_geometry --eval-seeds 0,1,2
  # generalization
  python scripts/run_benchmark.py --model vggt_omega,pi3,dvlt --method frozen,free_geometry --eval-seeds 0,1,2
"""

import argparse

from _cli import parse_overrides
from free_geometry.benchmark import runner
from free_geometry.benchmark.datasets import DATASETS
from free_geometry.config import METHODS, MODELS


def choices(value: str, allowed) -> list:
    """Comma list (or 'all') -> list of names, each checked against ``allowed``."""
    out = list(allowed) if value == 'all' else value.split(',')
    bad = [v for v in out if v not in allowed]
    if bad:
        raise SystemExit(f'unknown {bad}; choose from {list(allowed)} or all')
    return out


def main():
    """Parse the arguments, plan every run and execute the missing ones."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='all', help='comma list of ' + ','.join(MODELS) + ', or all')
    ap.add_argument('--method', default='free_geometry', help='comma list of ' + ','.join(METHODS) + ', or all')
    ap.add_argument('--dataset', default='all', help='comma list of ' + ','.join(DATASETS) + ', or all')
    ap.add_argument('--eval-seeds', default='0,1,2', help='evaluation seeds (default: the paper\'s 0,1,2)')
    ap.add_argument('--scenes', default='', help='comma list of scene indices (default: every scene)')
    ap.add_argument(
        '--set', action='append', default=[], metavar='KEY=VALUE', help='Free Geometry config override (ablations)'
    )
    ap.add_argument('--baseline-set', action='append', default=[], metavar='KEY=VALUE', help='baseline option override')
    ap.add_argument('--retries', type=int, default=1)
    runner.add_common_arguments(ap)
    a = ap.parse_args()
    paths = runner.paths_from(a, ap)
    runs = runner.plan(
        choices(a.model, MODELS),
        choices(a.method, METHODS),
        choices(a.dataset, DATASETS),
        [int(s) for s in a.eval_seeds.split(',')],
        [int(v) for v in a.scenes.split(',')] if a.scenes else None,
        parse_overrides(a.set),
        parse_overrides(a.baseline_set),
    )
    runner.execute_all(runs, paths, a.timeout, a.retries, a.dry_run)


if __name__ == '__main__':
    main()
