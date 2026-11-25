"""Tables from DVLT's result files.

For every model, method and dataset: the mean over the dataset's scenes of
  AUC@3, AUC@30   pose AUC (x100) from DVLT's pose metrics (per_sequence Auc_3 / Auc_30)
  Rel. L2         DVLT's point-map relative error (per_sequence absrel_depth)
  IR              DVLT's point-map inlier ratio at 3% (per_sequence inlier_depth@3%, x100)
then the mean over the evaluation seeds (+- the standard deviation of the seed-level means, ddof=1). "Mean (abs.)" is the mean
over the four datasets (as the generalization table); "Mean (rel. %)" is the relative change against the frozen model per
dataset and seed, averaged over the four datasets and then over seeds (as the main table; for Rel. L2 a negative change is an
improvement). A cell is filled only when every scene of every requested seed is present.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from ..config import METHODS, MODELS
from .datasets import DATASETS
from .runner import PER_SCENE_METHODS, run_name

METRICS = (
    ('AUC@3', 'pose', 'Auc_3', 100.0),
    ('AUC@30', 'pose', 'Auc_30', 100.0),
    ('Rel. L2', 'pointmap', 'absrel_depth', 1.0),
    ('IR', 'pointmap', 'inlier_depth@3%', 100.0),
)


def per_scene(out: str, names: list, dvlt_dataset: str) -> dict:
    """{sequence: {metric: value}} merged over runs (one run per dataset or one run per scene)."""
    res = {}
    for n in names:
        fs = sorted(glob.glob(f'{out}/work/outputs/{n}/*/test_results/{dvlt_dataset}/metrics.json'))
        if not fs:
            continue
        with open(fs[-1]) as f:
            d = json.load(f)
        for s in d['pose']['per_sequence']:
            res[s] = {lbl: d[grp]['per_sequence'][s][key] * sc for lbl, grp, key, sc in METRICS}
    return res


def collect(out: str, seeds: list, tag: str = '') -> dict:
    """{(model, method, dataset, seed): {sequence: metrics}} for every complete dataset. ``tag``: the runs of one set of
    overrides (runner.override_tag); the frozen model is always the untagged run."""
    vals = {}
    for m in MODELS:
        for meth in METHODS:
            for ds in DATASETS.values():
                for sd in seeds:
                    t = '' if meth == 'frozen' else tag
                    names = (
                        [run_name(m, meth, ds.key, sd, v, t) for v in range(ds.n_scenes)]
                        if meth in PER_SCENE_METHODS
                        else [run_name(m, meth, ds.key, sd, None, t)]
                    )
                    ps = per_scene(out, names, ds.dvlt_name)
                    if len(ps) == ds.n_scenes:
                        vals[m, meth, ds.key, sd] = ps
    return vals


def _fmt(lbl: str) -> str:
    """Number format of a metric."""
    return '{:.4f}' if lbl == 'Rel. L2' else '{:.1f}'


def table(vals: dict, seeds: list) -> list:
    """Markdown lines: one table per model, a row per method, the four metrics per dataset and their means."""
    keys = list(DATASETS)
    lines = []
    for m in MODELS:
        rows = [meth for meth in METHODS if any((m, meth, ds, sd) in vals for ds in keys for sd in seeds)]
        if not rows:
            continue
        lines += [
            f'## {m}',
            '',
            '| method | '
            + ' | '.join(f'{ds} {lbl}' for ds in keys + ['Mean (abs.)', 'Mean (rel. %)'] for lbl, *_ in METRICS)
            + ' |',
            '|---|' + '---|' * (4 * (len(keys) + 2)),
        ]

        def dmean(meth, ds, sd, lbl, m=m):
            """Mean of ``lbl`` over the scenes of one dataset and seed."""
            return float(np.mean([v[lbl] for v in vals[m, meth, ds, sd].values()]))

        for meth in rows:
            cells = []
            for ds in keys:
                for lbl, *_ in METRICS:
                    if all((m, meth, ds, sd) in vals for sd in seeds):
                        x = [dmean(meth, ds, sd, lbl) for sd in seeds]
                        cells.append(
                            _fmt(lbl).format(np.mean(x))
                            + (' +- ' + _fmt(lbl).format(np.std(x, ddof=1)) if len(x) > 1 else '')
                        )
                    else:
                        cells.append('-')
            full = all((m, meth, ds, sd) in vals for ds in keys for sd in seeds)
            ref = all((m, 'frozen', ds, sd) in vals for ds in keys for sd in seeds)
            for lbl, *_ in METRICS:
                cells.append(
                    _fmt(lbl).format(np.mean([dmean(meth, ds, sd, lbl) for ds in keys for sd in seeds]))
                    if full
                    else '-'
                )
            for lbl, *_ in METRICS:
                if full and ref and meth != 'frozen':
                    per = [
                        np.mean(
                            [
                                (dmean(meth, ds, sd, lbl) - dmean('frozen', ds, sd, lbl))
                                / dmean('frozen', ds, sd, lbl)
                                * 100
                                for ds in keys
                            ]
                        )
                        for sd in seeds
                    ]
                    cells.append(f'{np.mean(per):+.1f}' + (f' +- {np.std(per, ddof=1):.1f}' if len(per) > 1 else ''))
                else:
                    cells.append('-')
            lines.append(f'| {meth} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    return lines


def summarize(out: str, seeds: list, tag: str = '') -> str:
    """Write <out>/summary<tag>.md and .json and return the markdown."""
    vals = collect(out, seeds, tag)
    lines = [
        '# Free Geometry on the DVLT benchmark',
        '',
        f'Evaluation seeds: {seeds}. Cells: mean over scenes, then over seeds (+- std over seeds).',
        '',
    ]
    lines += table(vals, seeds)
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(out, f'summary{tag}.md'), 'w') as f:
        f.write(text)
    with open(os.path.join(out, f'summary{tag}.json'), 'w') as f:
        json.dump({'/'.join(map(str, k)): v for k, v in vals.items()}, f)
    return text
