"""Typed configuration.

The defaults of the dataclasses below are the paper's protocol. Each model file in ``configs/models/<model>.yaml`` holds only
what differs for that model, and ``configs/baselines.yaml`` holds the baseline settings. A run is fully described by one
:class:`RunConfig`, written to YAML by the runner and read back inside DVLT's test process.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PACKAGE_ROOT / 'configs'

MODELS = ('vggt', 'da3', 'vggt_omega', 'pi3', 'dvlt')
METHODS = ('frozen', 'consensus', 'free_geometry', 'tco', 'test3r', 'self_geometry')
BASELINES = ('tco', 'test3r', 'self_geometry')
RUN_CONFIG_ENV = 'FREE_GEOMETRY_RUN_CONFIG'  # path of the run's YAML, set by the runner for DVLT's test process


@dataclass
class ConsensusConfig:
    """The fixed target: the benchmark-order pass on all views plus the members described by ``members``.

    ``members`` is a ';'-separated list of tokens (see ``method.consensus.member_view_lists``):
    ``refsK`` (K reference orders including the base pass), ``randL:C`` (C random subsets of L views, random order),
    ``winL:S`` (contiguous windows), ``coverL:C`` (subsets that cover every view), ``permC`` (random orders of all views).
    The default is 7 other reference orders + 8 near-full subsets = 16 passes.
    """

    members: str = 'refs8;rand30:2;rand28:2;rand26:2;rand24:2'
    include_base_pass: bool = True  # ablation: False leaves the benchmark-order pass out of the consensus


@dataclass
class StudentConfig:
    """Partial-view students drawn at every step."""

    views: tuple[int, ...] = (16,)  # student length; several values are used in turn (mixed-length students)
    per_step: int = 2  # students per step
    keep_reference_view: bool = True  # every student contains view 0 and keeps the benchmark order
    skip_below_deg: float = 0.5  # tau: no gradient from a student whose rotation + direction error is below this


@dataclass
class LossConfig:
    """Loss terms; each term's gradient is normalized to unit norm before the terms are added."""

    terms: tuple[str, ...] = ('pose', 'relational', 'depth')  # ablation: leave terms out
    split_pose: bool = False  # rotation and translation direction as two separately normalized terms
    term_weights: dict[str, float] = field(default_factory=dict)  # e.g. {'pose': 3, 'translation': 3}


@dataclass
class OptimConfig:
    """Optimizer settings: AdamW steps, peak learning rate and which parameters are trained."""

    steps: int = 20
    lr: float = 3e-4
    trainable: str = 'norm'  # 'norm' (the method), ablations: 'lora' (rank lora_rank adapters), 'all' (backbone)
    lora_rank: int = 16


@dataclass
class MemoryConfig:
    """Memory options of VGGT (the paper's VGGT runs use both, see configs/models/vggt.yaml)."""

    slim_tokens: bool = False  # VGGT: keep only the tokens the heads read for the backward pass
    fp16_frozen_weights: bool = False  # VGGT: store the frozen aggregator weights in fp16 (they run under fp16 anyway)


@dataclass
class FreeGeometryConfig:
    """Complete Free Geometry configuration of one run (the defaults are the paper protocol)."""

    consensus: ConsensusConfig = field(default_factory=ConsensusConfig)
    students: StudentConfig = field(default_factory=StudentConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    seed: int = 0  # redraws the student subsets (the consensus subsets use their own fixed seed)
    save_params: Optional[str] = None  # save the adapted trainable parameters (analysis: adapted model + consensus)
    load_params: Optional[str] = None  # frozen / consensus runs: start from saved adapted parameters


@dataclass
class BaselineConfig:
    """One baseline run: the method's own options (see configs/baselines.yaml)."""

    name: str = ''
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunConfig:
    """Everything one DVLT test-script call needs: model, method, dataset, scene, seed and method settings."""

    model: str
    method: str
    dataset: str  # benchmark dataset key (benchmark.datasets.DATASETS)
    dvlt_dataset: str  # DVLT's dataset name (dtu, eth3d, sevenscenes, scannetpp)
    scene: Optional[int] = None  # None: all scenes of the dataset in one process
    eval_seed: int = 0
    free_geometry: FreeGeometryConfig = field(default_factory=FreeGeometryConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    log_path: Optional[str] = None  # per-scene JSON lines (adaptation trace, timing)


def _build(cls, data: Optional[dict]):
    """Dataclass ``cls`` from a (partial) dict, recursing into nested dataclasses; unknown keys are an error."""
    data = dict(data or {})
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        v = data.pop(f.name)
        sub = f.type if isinstance(f.type, type) else globals().get(str(f.type))
        if dataclasses.is_dataclass(sub):
            v = _build(sub, v)
        elif str(f.type).startswith('tuple') and isinstance(v, (list, tuple)):
            v = tuple(v)
        kwargs[f.name] = v
    if data:
        raise KeyError(f'{cls.__name__}: unknown keys {sorted(data)}')
    return cls(**kwargs)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_yaml(path: Path) -> dict:
    """Read a YAML file ({} if it is empty)."""
    with open(path) as f:
        return yaml.safe_load(f) or {}


def model_config(model: str) -> dict:
    """The model file: DVLT config name, checkpoint, entry class, and Free Geometry overrides."""
    if model not in MODELS:
        raise KeyError(f'unknown model {model!r}; one of {MODELS}')
    return load_yaml(CONFIG_DIR / 'models' / f'{model}.yaml')


def free_geometry_config(model: str, overrides: Optional[dict] = None) -> FreeGeometryConfig:
    """The paper protocol for ``model`` (dataclass defaults + the model file), with optional ablation overrides."""
    return _build(FreeGeometryConfig, _merge(model_config(model).get('free_geometry', {}), overrides or {}))


def baseline_config(name: str, model: str, overrides: Optional[dict] = None) -> BaselineConfig:
    """The baseline's options from configs/baselines.yaml (method defaults + per-model entries)."""
    cfg = load_yaml(CONFIG_DIR / 'baselines.yaml')[name]
    if model not in cfg.get('models', {}):
        raise KeyError(f'baseline {name} is not defined for model {model} (configs/baselines.yaml)')
    opts = _merge(cfg.get('options', {}), cfg['models'][model] or {})
    return BaselineConfig(name=name, options=_merge(opts, overrides or {}))


def to_dict(cfg) -> dict:
    """Nested dict of a configuration dataclass."""
    return dataclasses.asdict(cfg)


def save_run_config(cfg: RunConfig, path: Path) -> None:
    """Write the run configuration as YAML (read back by :func:`load_run_config`)."""

    def plain(x):
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [plain(v) for v in x]
        return x

    with open(path, 'w') as f:
        yaml.safe_dump(plain(to_dict(cfg)), f, sort_keys=False)


def load_run_config(path: Optional[str] = None) -> RunConfig:
    """The run's configuration inside DVLT's test process (path from the environment variable RUN_CONFIG_ENV)."""
    path = path or os.environ.get(RUN_CONFIG_ENV)
    if not path:
        raise RuntimeError(
            f'{RUN_CONFIG_ENV} is not set: start runs with scripts/run_scene.py or scripts/run_benchmark.py'
        )
    return _build(RunConfig, load_yaml(Path(path)))
