"""The interface every model adapter implements.

An adapter wraps one of DVLT's model wrappers (the object DVLT's test script builds from its config, e.g.
``dvlt.model.vggt.model.VGGT``) and gives the method and the baselines what they need, so neither contains model-specific
branches:

  frozen_predict(batch)           the wrapper's own prediction (one pass); used for every consensus member
  forward_cameras_depth(images)   differentiable world-to-camera R (S,3,3), t (S,3) and depth (S,H,W) for a view subset
  network / backbone              the network (whose normalization layers are trained) and its backbone (LoRA / all ablations)
  train_mode                      module mode during the adaptation
  prepare_adaptation(memory)      memory-only preparation before the first scene (VGGT)
  final_predict(batch)            the prediction that is evaluated after the adaptation
  baseline_forward(x01, grad)     depth, confidence, K, E for the baselines (VGGT and DA3-G only)
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from ..method import consensus


class ModelAdapter(ABC):
    """Common interface of the five models: frozen prediction, differentiable forward pass, final prediction."""

    name: str = ''
    #: module mode while adapting (train mode enables the models' own activation checkpointing; Pi3 and DVLT adapt in eval mode)
    train_mode: bool = True
    #: True: the evaluated output after adaptation goes through method.consensus.predict (depth unprojected with the cameras),
    #: the same output path as the frozen rows; False: the DVLT wrapper's own predict
    final_through_consensus_path: bool = False

    def __init__(self, wrapper) -> None:
        self.wrapper = wrapper

    # ------------------------------------------------------------------ prediction
    @property
    def network(self) -> torch.nn.Module:
        """The model network inside the DVLT wrapper."""
        return self.wrapper.model

    @property
    def backbone(self) -> torch.nn.Module:
        """The backbone (target of the LoRA / all-weights ablations)."""
        raise NotImplementedError(f'{self.name}: no backbone defined for the LoRA / all-weights ablations')

    def before_predict(self) -> None:
        """Called at the start of every prediction (any method)."""

    def frozen_predict(self, batch: dict, accelerator) -> dict:
        """The wrapper's own one-pass prediction on ``batch`` (any view subset)."""
        return self.wrapper.wrapped_predict(batch, accelerator)

    @abstractmethod
    def forward_cameras_depth(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """images (1,S,3,H,W) in [0,1] -> differentiable w2c rotation (S,3,3), translation (S,3), depth (S,H,W)."""

    def prepare_adaptation(self, memory) -> None:
        """Memory-only preparation (MemoryConfig); default: nothing."""

    def final_predict(self, batch: dict, accelerator) -> dict:
        """Prediction of all views with the adapted parameters (the evaluated output)."""
        if self.final_through_consensus_path:
            return consensus.predict(self, batch, accelerator, None)
        return self.frozen_predict(batch, accelerator)

    # ------------------------------------------------------------------ baselines
    def baseline_forward(self, x01: torch.Tensor, grad: bool):
        """x01 (S,3,H,W) in [0,1] -> depth (S,H,W), conf (S,H,W), K (S,3,3), E (S,3,4) w2c, for the baselines."""
        raise NotImplementedError(f'the baselines are defined for VGGT and DA3-G, not {self.name}')
