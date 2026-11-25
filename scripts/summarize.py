"""Tables from the result files of run_scene.py / run_benchmark.py (see free_geometry/benchmark/summary.py).

python scripts/summarize.py --eval-seeds 0,1,2      # -> outputs/summary.md, outputs/summary.json
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the package root
from free_geometry.benchmark.summary import summarize  # noqa: E402


def main():
    """Parse the arguments and write the summary tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        '--out',
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs'),
        help='output folder (default: outputs/)',
    )
    ap.add_argument('--eval-seeds', default='0,1,2')
    ap.add_argument(
        '--tag',
        default='',
        help="the runs of one --set / --baseline-set combination, e.g. _set-1a2b3c4d (see the run names)",
    )
    a = ap.parse_args()
    print(summarize(a.out, [int(s) for s in a.eval_seeds.split(',')], a.tag))


if __name__ == '__main__':
    main()
