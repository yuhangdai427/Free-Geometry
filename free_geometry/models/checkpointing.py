"""Activation checkpointing helpers (memory only; the computed values are unchanged)."""

from __future__ import annotations

import contextlib

import torch
from torch.utils.checkpoint import checkpoint


@contextlib.contextmanager
def checkpoint_block_lists(block_lists):
    """Per-block checkpointing (inputs cloned) for the given lists of blocks while grad is enabled."""
    saved = []
    try:
        for blocks in block_lists:
            for blk in blocks:
                f = blk.forward
                saved.append((blk, f))
                blk.forward = (
                    lambda x, *r, _f=f, **k: checkpoint(_f, x.clone(), *r, use_reentrant=False, **k)
                    if torch.is_grad_enabled()
                    else _f(x, *r, **k)
                )
        yield
    finally:
        for blk, f in saved:
            blk.forward = f


@contextlib.contextmanager
def checkpoint_vit_blocks(vit, enabled: bool = True):
    """Per-block checkpointing of a ViT's blocks in train mode with grad enabled (DA3). The input is cloned because DA3's ViT
    writes camera tokens into it in place between blocks."""
    originals = []
    try:
        if enabled:
            for block in vit.blocks:
                original = block.forward
                originals.append((block, original))

                def wrapped(x, *args, _original=original, _block=block, **kwargs):
                    if _block.training and torch.is_grad_enabled():
                        return checkpoint(
                            _original, x.clone(), *args, use_reentrant=False, preserve_rng_state=True, **kwargs
                        )
                    return _original(x, *args, **kwargs)

                block.forward = wrapped
        yield
    finally:
        for block, original in originals:
            block.forward = original
