"""What the three baselines share: the per-scene driver and a LoRA layer."""

from __future__ import annotations

import json
import math
import time
from typing import Optional

import torch
import torch.nn.functional as F
from dvlt.common.constants import DataField

from ..method import consensus


class LoRALinear(torch.nn.Module):
    """y = base(x) + dropout(x) A^T B^T * alpha / r, switchable (``on``); A, B re-initialised per scene (``reset``)."""

    def __init__(self, base: torch.nn.Linear, r: int, alpha: float, dropout: float) -> None:
        super().__init__()
        self.base, self.r, self.scale, self.p = base, r, alpha / r, dropout
        self.on = False
        self.A = torch.nn.Parameter(torch.zeros(r, base.in_features, device=base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    @property
    def weight(self):
        """The wrapped layer's weight."""
        return self.base.weight

    @property
    def bias(self):
        """The wrapped layer's bias."""
        return self.base.bias

    @property
    def in_features(self):
        """The wrapped layer's input size."""
        return self.base.in_features

    @property
    def out_features(self):
        """The wrapped layer's output size."""
        return self.base.out_features

    def reset(self, g: torch.Generator) -> None:
        """Re-initialise A (uniform, as nn.Linear) and set B to zero, so the adapter starts as the identity."""
        with torch.no_grad():
            bound = 1 / math.sqrt(self.base.in_features)
            self.A.uniform_(-bound, bound, generator=g)
            self.B.zero_()

    def forward(self, x):
        """base(x), plus the low-rank update when the adapter is on."""
        y = self.base(x)
        if not self.on:
            return y
        h = F.dropout(x, self.p, self.training)
        return y + (h @ self.A.t().to(h.dtype)) @ self.B.t().to(h.dtype) * self.scale


class Baseline:
    """Interface of a baseline: per-scene ``adapt``, ``on`` / ``off`` around the prediction, ``trained_norm`` (zero before
    adaptation and after ``off``), optional ``predict`` (default: the frozen output path with the adapted parameters)."""

    name = ''

    def adapt(self, X01: torch.Tensor, seed: int = 0) -> dict:
        """Adapt to one scene (images (S,3,H,W) in [0,1]); returns a log dict."""
        raise NotImplementedError

    def on(self) -> None:
        """Use the adapted parameters in the next prediction."""
        pass

    def off(self) -> None:
        """Remove the adapted parameters (back to the released model)."""
        pass

    def trained_norm(self) -> float:
        """Norm of the adapted parameters (zero before adaptation and after ``off``)."""
        raise NotImplementedError

    def expects_training(self) -> bool:
        """False if the run is configured with no update (zero steps), so a zero trained norm is expected."""
        return True

    predict = None


def build_baseline(adapter, name: str, options: dict, dataset: str) -> Baseline:
    """The baseline ``name`` for ``adapter`` with its options from configs/baselines.yaml."""
    if name == 'self_geometry':
        from .self_geometry import SelfGeometry

        return SelfGeometry(adapter, **options)
    if name == 'test3r':
        from .test3r import Test3R

        return Test3R(adapter, dataset=dataset, **options)
    if name == 'tco':
        from .tco import TCO

        return TCO(adapter, dataset=dataset, **options)
    raise KeyError(f'unknown baseline {name!r}')


def run_baseline(
    adapter,
    state: dict,
    batch: dict,
    accelerator,
    name: str,
    options: dict,
    dataset: str,
    one_scene: bool = True,
    log_path: Optional[str] = None,
) -> dict:
    """Adapt with baseline ``name`` on the scene in ``batch`` (from the released weights), predict, reset. ``state`` keeps the
    baseline object across calls in one process; ``one_scene`` guards that a per-scene process sees exactly one scene."""
    t0 = time.monotonic()
    if state.get('baseline') is None:
        state['baseline'] = build_baseline(adapter, name, options, dataset)
    bl = state['baseline']
    X01 = batch[DataField.IMAGES][0]
    state['scenes'] = state.get('scenes', 0) + 1
    if one_scene and state['scenes'] > 1:
        raise RuntimeError('baseline: a second scene in a one-scene process')
    norm_before = bl.trained_norm()
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda', enabled=False):
        info = bl.adapt(X01.float())
    t_adapt = time.monotonic() - t0
    norm_adapted = bl.trained_norm()
    if bl.expects_training() and not norm_adapted > 0:
        raise RuntimeError(f'baseline {name}: trained part is zero after adaptation (would report the frozen model)')
    bl.on()
    try:
        with torch.no_grad():
            out = (
                bl.predict(batch, accelerator)
                if bl.predict is not None
                else consensus.predict(adapter, batch, accelerator, None)
            )
    finally:
        bl.off()
    if log_path:
        with open(log_path, 'a') as f:
            f.write(
                json.dumps(
                    dict(
                        method=name,
                        model=adapter.name,
                        n=int(X01.shape[0]),
                        scene_in_process=state['scenes'],
                        trained_norm_before=norm_before,
                        trained_norm_adapted=norm_adapted,
                        trained_norm_after_off=bl.trained_norm(),
                        seconds_adapt=round(t_adapt, 1),
                        seconds=round(time.monotonic() - t0, 1),
                        peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                        **info,
                    )
                )
                + '\n'
            )
    return out
