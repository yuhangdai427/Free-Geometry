"""Partial-view students."""

from __future__ import annotations

import torch


def step_generator(step: int, seed: int = 0) -> torch.Generator:
    """The CPU generator that draws the students of one step (fixed per step and seed)."""
    return torch.Generator().manual_seed(7 + step + 1000 * int(seed))


def sample_student_views(generator: torch.Generator, n_views: int, size: int, keep_reference_view: bool) -> list:
    """A random subset of ``size`` of the ``n_views`` input views (all views when size >= n_views).

    keep_reference_view: view 0 (the evaluated reference) replaces the last drawn view if it was not drawn, and the views
    are put in benchmark order; otherwise the subset keeps its random order (random reference).
    """
    views = torch.randperm(n_views, generator=generator)[:size].tolist()
    if keep_reference_view and 0 not in views:
        views[-1] = 0
    if keep_reference_view:
        views = sorted(views)
    return views
