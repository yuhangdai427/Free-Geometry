"""Build and run DVLT test-script calls: one call per (model, method, dataset, scene or whole dataset, evaluation seed).

Free Geometry and the baselines run one process per scene; the frozen model and the consensus one process per dataset.
Results: <out>/work/outputs/<run>/<time>/test_results/<dvlt dataset>/metrics.json (DVLT's files), <out>/logs/<run>.log,
<out>/logs/<run>.jsonl (per-scene trace), <out>/configs/<run>.yaml (the run's full configuration), <out>/status.jsonl.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from ..config import (
    BASELINES,
    METHODS,
    MODELS,
    PACKAGE_ROOT,
    RUN_CONFIG_ENV,
    RunConfig,
    baseline_config,
    free_geometry_config,
    model_config,
    save_run_config,
)
from .datasets import DATASETS

PER_SCENE_METHODS = ('free_geometry',) + BASELINES


@dataclass
class Paths:
    """Locations of the data, the weights, the third-party code and the outputs."""

    data_root: str
    weights: str
    third_party: str
    out: str


@dataclass
class Run:
    """One DVLT test-script call: its name (also the output folder) and its full configuration."""

    name: str
    config: RunConfig


def override_tag(overrides: Optional[dict]) -> str:
    """'' without overrides, else '_set-' + 8 hex digits of the overrides, so that an ablation never shares a run name
    (and its results) with the paper's protocol."""
    if not overrides:
        return ''
    return '_set-' + hashlib.sha1(json.dumps(overrides, sort_keys=True, default=str).encode()).hexdigest()[:8]


def run_name(model: str, method: str, dataset: str, eval_seed: int, scene: Optional[int], tag: str = '') -> str:
    """<method>_<model>_<dataset>_seed<k>[_scene<i>][<tag>]."""
    return f'{method}_{model}_{dataset}_seed{eval_seed}' + ('' if scene is None else f'_scene{scene}') + tag


def plan(
    models: Iterable[str],
    methods: Iterable[str],
    datasets: Iterable[str],
    eval_seeds: Iterable[int],
    scenes: Optional[list] = None,
    fg_overrides: Optional[dict] = None,
    baseline_overrides: Optional[dict] = None,
) -> list:
    """All runs of the cross product (baselines only for the models they are defined for). ``scenes`` applies to the
    per-scene methods; indices beyond a dataset's size are left out. Runs with overrides carry :func:`override_tag`."""
    out = []
    for sd in eval_seeds:
        for m in models:
            for ds_key in datasets:
                ds = DATASETS[ds_key]
                for meth in methods:
                    if meth not in METHODS:
                        raise KeyError(f'unknown method {meth!r}; one of {METHODS}')
                    if meth in BASELINES:
                        try:
                            bl = baseline_config(meth, m, baseline_overrides)
                        except KeyError:
                            continue
                    else:
                        bl = None
                    vs = (
                        [None]
                        if meth not in PER_SCENE_METHODS
                        else [v for v in (range(ds.n_scenes) if scenes is None else scenes) if v < ds.n_scenes]
                    )
                    for v in vs:
                        cfg = RunConfig(
                            model=m,
                            method=meth,
                            dataset=ds_key,
                            dvlt_dataset=ds.dvlt_name,
                            scene=v,
                            eval_seed=int(sd),
                            free_geometry=free_geometry_config(m, fg_overrides),
                        )
                        if bl is not None:
                            cfg.baseline = bl
                        tag = override_tag(baseline_overrides if meth in BASELINES else fg_overrides)
                        out.append(Run(run_name(m, meth, ds_key, sd, v, tag), cfg))
    return out


def command(run: Run, paths: Paths) -> list:
    """The DVLT test-script call (python -m dvlt.scripts.test with its Hydra overrides) of ``run``."""
    cfg = run.config
    mc = model_config(cfg.model)
    ds = DATASETS[cfg.dataset]
    ckpt = mc['dvlt']['checkpoint'].format(weights=paths.weights)
    args = [
        "--config-name",
        mc['dvlt']['config_name'],
        f'trainer.ckpt_dir={ckpt}',
        *mc['dvlt'].get('overrides', []),
        f"model._target_={mc['entry']}",
        'data=benchmark_lite',
        *ds.hydra_args.split(),
        *([ds.scene_arg(cfg.scene)] if cfg.scene is not None else []),
        f'user.data_root={paths.data_root}',
        f'trainer.experiment_name={run.name}',
        'trainer.mixed_precision=fp16',
    ]
    return [sys.executable, '-m', 'dvlt.scripts.test', *args]


def environment(run: Run, paths: Paths, config_path: str) -> dict:
    """Environment of the call: the Python path of the third-party code, the run configuration file and the evaluation seed."""
    tp = paths.third_party
    py = [
        str(PACKAGE_ROOT),
        f'{tp}/dvlt/src',
        f'{tp}/vggt',
        f'{tp}/Depth-Anything-3/src',
        f'{tp}/vggt-omega',
        f'{tp}/Pi3',
        f'{tp}/LightGlue',
    ]
    e = dict(os.environ, WANDB_MODE='disabled', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    e[RUN_CONFIG_ENV] = config_path
    if run.config.eval_seed:
        e['EVAL_SEED'] = str(run.config.eval_seed)  # read by DVLT's uniform view sampler (patches/dvlt.patch)
    else:
        e.pop('EVAL_SEED', None)
    if run.config.method == 'tco':  # TCO's own VGGT package first, as its official code
        py = [f'{tp}/TCO/base_models/vggt', f'{tp}/TCO'] + py
        e['TCO_DIR'] = f'{tp}/TCO'
    e['PYTHONPATH'] = ':'.join(py)
    return e


def is_done(out: str, name: str) -> bool:
    """True if the run ``name`` has written DVLT's metrics.json under ``out``."""
    return bool(glob.glob(f'{out}/work/outputs/{name}/*/test_results/*/metrics.json'))


def execute(run: Run, paths: Paths, timeout: int = 3600, dry_run: bool = False) -> bool:
    """Write the run configuration, call DVLT (output in logs/<run>.log), append to status.jsonl; True on success."""
    out = paths.out
    work = f'{out}/work'
    for d in (work, f'{out}/logs', f'{out}/configs'):
        os.makedirs(d, exist_ok=True)
    run.config.log_path = f'{out}/logs/{run.name}.jsonl' if run.config.method in PER_SCENE_METHODS else None
    cfg_path = f'{out}/configs/{run.name}.yaml'
    save_run_config(run.config, Path(cfg_path))
    cmd, env = command(run, paths), environment(run, paths, cfg_path)
    if dry_run:
        print(' '.join(cmd), f'  # config {cfg_path}')
        return True
    t0 = time.time()
    with open(f'{out}/logs/{run.name}.log', 'w') as f:
        f.write(f'# {time.strftime("%F %T")}\n# config {cfg_path}\n# {" ".join(cmd)}\n')
        f.flush()
        try:
            rc = subprocess.run(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    ok = is_done(out, run.name)
    st = dict(time=time.strftime('%F %T'), run=run.name, ok=ok, rc=rc, seconds=round(time.time() - t0))
    if not ok:
        with open(f'{out}/logs/{run.name}.log', errors='ignore') as f:
            st['tail'] = f.read()[-1500:]
    with open(f'{out}/status.jsonl', 'a') as f:
        f.write(json.dumps(st) + '\n')
    print(json.dumps({k: v for k, v in st.items() if k != 'tail'}), flush=True)
    if not ok:
        print(st['tail'], flush=True)
    return ok


def execute_all(runs: list, paths: Paths, timeout: int = 3600, retries: int = 1, dry_run: bool = False) -> list:
    """Run every run that has no result yet (re-running resumes); returns the names still missing."""
    print(f'{len(runs)} runs, {sum(is_done(paths.out, r.name) for r in runs)} already done', flush=True)
    for _ in range(1 + (0 if dry_run else retries)):
        for r in runs:
            if dry_run or not is_done(paths.out, r.name):
                execute(r, paths, timeout, dry_run)
        if dry_run:
            return []
    missing = [r.name for r in runs if not is_done(paths.out, r.name)]
    print(f'finished; {len(missing)} runs missing' + (': ' + ', '.join(missing[:20]) if missing else ''), flush=True)
    return missing


def add_common_arguments(ap) -> None:
    """Location, timeout and dry-run arguments shared by the run scripts."""
    ap.add_argument(
        '--data-root',
        default=os.environ.get('FG_DATA_ROOT', str(PACKAGE_ROOT / 'data')),
        help="DVLT's user.data_root, holding test/<dataset> (default: data/); env FG_DATA_ROOT",
    )
    ap.add_argument(
        '--weights',
        default=os.environ.get('FG_WEIGHTS', str(PACKAGE_ROOT / 'weights')),
        help='weights folder (default: weights/); env FG_WEIGHTS',
    )
    ap.add_argument(
        '--third-party',
        default=os.environ.get('FG_THIRD_PARTY', str(PACKAGE_ROOT / 'third_party')),
        help='setup_third_party.sh target (default: third_party/); env FG_THIRD_PARTY',
    )
    ap.add_argument('--out', default=str(PACKAGE_ROOT / 'outputs'), help='output folder (default: outputs/)')
    ap.add_argument('--timeout', type=int, default=3600, help='seconds per run')
    ap.add_argument('--dry-run', action='store_true', help='print the commands and write the run configurations only')


def paths_from(a, ap) -> Paths:
    """:class:`Paths` from the parsed arguments; stops if the data root has no test/ folder (unless --dry-run)."""
    if not os.path.isdir(os.path.join(a.data_root, 'test')) and not a.dry_run:
        ap.error(f'no test/ folder in the data root {a.data_root} (--data-root or env FG_DATA_ROOT)')
    return Paths(
        data_root=os.path.abspath(a.data_root),
        weights=os.path.abspath(a.weights),
        third_party=os.path.abspath(a.third_party),
        out=os.path.abspath(a.out),
    )


__all__ = [
    'MODELS',
    'METHODS',
    'Paths',
    'Run',
    'override_tag',
    'run_name',
    'plan',
    'command',
    'environment',
    'execute',
    'execute_all',
]
