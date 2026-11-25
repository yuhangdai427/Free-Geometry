"""Pi3 (DVLT config ``pi3``). Pi3 has no reference view, so its consensus uses near-full subsets only
(configs/models/pi3.yaml)."""

from __future__ import annotations

import torch

from .base import ModelAdapter
from .checkpointing import checkpoint_block_lists


class Pi3Adapter(ModelAdapter):
    """Pi3 (no reference view): adapts in eval mode."""

    name = 'pi3'
    train_mode = False
    final_through_consensus_path = True

    def forward_cameras_depth(self, images):
        """Pi3.forward's pieces with per-block checkpointing (encoder, decoder, camera and point decoders), fp16 trunk, heads
        fp32 as upstream; cameras c2w -> w2c; depth = z of the local points = exp(point_head z)."""
        m = self.network
        B, N, _, H, W = images.shape
        with (
            checkpoint_block_lists([m.encoder.blocks, m.decoder, m.camera_decoder.blocks, m.point_decoder.blocks]),
            torch.autocast('cuda', dtype=torch.float16),
        ):
            x = ((images - m.image_mean) / m.image_std).reshape(B * N, 3, H, W)
            hidden = m.encoder(x, is_training=True)
            if isinstance(hidden, dict):
                hidden = hidden['x_norm_patchtokens']
            hidden, pos = m.decode(hidden, N, H, W)
            cam = m.camera_decoder(hidden, xpos=pos)
            pt = m.point_decoder(hidden, xpos=pos)
        with torch.autocast('cuda', enabled=False):
            c2w = m.camera_head(cam.float()[:, m.patch_start_idx :], H // 14, W // 14).reshape(N, 4, 4)
            ret = m.point_head([pt.float()[:, m.patch_start_idx :]], (H, W)).reshape(N, H, W, -1)
        R = c2w[:, :3, :3].transpose(1, 2)
        return R, -(R @ c2w[:, :3, 3:])[..., 0], torch.exp(ret[..., 2]).float()
