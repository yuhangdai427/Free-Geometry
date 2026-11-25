"""DVLT drop-in model classes: ``model._target_=free_geometry.benchmark.entry.<Class>`` with the DVLT config of that model.

Each class is DVLT's own wrapper for the model; only ``predict`` (called once per test scene) changes. It reads the run's
configuration (free_geometry.config.load_run_config) and dispatches on its method:

  frozen         the released model, one pass (through method.consensus, the same output path as every other row)
  consensus      the 16-pass consensus target itself, no training
  free_geometry  method.adaptation.adapt_and_predict
  tco / test3r / self_geometry   tta_baselines.common.run_baseline (VGGT, DA3-G)

DVLT's data loading, alignment and metrics are not changed.
"""

from __future__ import annotations

import torch
from dvlt.model.da3.model import DA3
from dvlt.model.dvlt.model import DVLT
from dvlt.model.pi3.model import Pi3
from dvlt.model.vggt.model import VGGT
from dvlt.model.vggt_omega.model import VGGTOmega

from ..config import BASELINES, load_run_config
from ..method import adaptation, consensus
from ..models import adapter_class


def _load_saved_parameters(adapter, path):
    """Copy saved adapted normalization parameters (FreeGeometryConfig.save_params) into the network; returns a restore list."""
    from ..method.parameters import normalization_parameters

    ps = normalization_parameters(adapter.network)
    saved = torch.load(path)
    assert len(saved) == len(ps) and all(
        tuple(w.shape) == tuple(p.shape) for p, w in zip(ps, saved)
    ), 'saved parameters do not match the model'
    orig = [p.detach().clone() for p in ps]
    for p, w in zip(ps, saved):
        p.copy_(w.to(p.device, p.dtype))
    return list(zip(ps, orig))


def run(wrapper, model_name: str, batch: dict, accelerator) -> dict:
    """Free Geometry's ``predict`` for one scene: read the run configuration and dispatch on its method."""
    cfg = load_run_config()
    assert cfg.model == model_name, (cfg.model, model_name)
    if getattr(wrapper, '_fg_adapter', None) is None:
        wrapper._fg_adapter = adapter_class(model_name)(wrapper)
        wrapper._fg_state = {}
    adapter = wrapper._fg_adapter
    adapter.before_predict()
    fg = cfg.free_geometry
    if cfg.method in ('frozen', 'consensus'):
        restore = _load_saved_parameters(adapter, fg.load_params) if fg.load_params else []
        try:
            return consensus.predict(adapter, batch, accelerator, fg.consensus if cfg.method == 'consensus' else None)
        finally:
            for p, o in restore:
                p.copy_(o)
    if cfg.method == 'free_geometry':
        return adaptation.adapt_and_predict(adapter, batch, accelerator, fg, log_path=cfg.log_path)
    if cfg.method in BASELINES:
        from ..tta_baselines.common import run_baseline

        return run_baseline(
            adapter,
            wrapper._fg_state,
            batch,
            accelerator,
            cfg.baseline.name,
            cfg.baseline.options,
            cfg.dvlt_dataset,
            one_scene=cfg.scene is not None,
            log_path=cfg.log_path,
        )
    raise ValueError(f'unknown method {cfg.method!r}')


class BenchmarkVGGT(VGGT):
    """DVLT's VGGT wrapper whose ``predict`` goes through :func:`run`."""

    wrapped_predict = VGGT.predict

    @torch.no_grad()
    def predict(self, batch, accelerator):
        return run(self, 'vggt', batch, accelerator)


class BenchmarkDA3(DA3):
    """DVLT's Depth Anything 3 wrapper whose ``predict`` goes through :func:`run`."""

    wrapped_predict = DA3.predict

    @torch.no_grad()
    def predict(self, batch, accelerator):
        return run(self, 'da3', batch, accelerator)


class BenchmarkVGGTOmega(VGGTOmega):
    """DVLT's VGGT-Omega wrapper whose ``predict`` goes through :func:`run`."""

    wrapped_predict = VGGTOmega.predict

    @torch.no_grad()
    def predict(self, batch, accelerator):
        return run(self, 'vggt_omega', batch, accelerator)


class BenchmarkPi3(Pi3):
    """DVLT's Pi3 wrapper whose ``predict`` goes through :func:`run`."""

    wrapped_predict = Pi3.predict

    @torch.no_grad()
    def predict(self, batch, accelerator):
        return run(self, 'pi3', batch, accelerator)


class BenchmarkDVLT(DVLT):
    """DVLT's own model wrapper whose ``predict`` goes through :func:`run`."""

    wrapped_predict = DVLT.predict

    @torch.no_grad()
    def predict(self, batch, accelerator):
        return run(self, 'dvlt', batch, accelerator)
