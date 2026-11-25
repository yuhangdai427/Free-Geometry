"""VGGT-Omega (DVLT config ``vggt_omega``). Evaluated in fp16 like every model: its own bf16 autocast is turned off so that
DVLT's fp16 mixed precision applies (frozen, consensus and adapted alike)."""

from __future__ import annotations

import torch

from .base import ModelAdapter


class VGGTOmegaAdapter(ModelAdapter):
    """VGGT-Omega, the same protocol as VGGT."""

    name = 'vggt_omega'
    train_mode = True
    final_through_consensus_path = True

    def before_predict(self) -> None:
        """Turn off the network's own autocast before every prediction."""
        self.network.autocast = False

    def forward_cameras_depth(self, images):
        """Aggregator fp16 with its own block checkpointing (use_checkpoint, train mode), camera head -> encoding_to_camera
        (w2c), dense head per 8 frames checkpointed, fp32."""
        from torch.utils.checkpoint import checkpoint
        from vggt_omega.utils.pose_enc import encoding_to_camera

        net = self.network
        H, W = images.shape[-2:]
        net.aggregator.use_checkpoint = True
        with torch.autocast('cuda', dtype=torch.float16):
            tokens, ps = net.aggregator(images)
        with torch.autocast('cuda', enabled=False):
            ext, _ = encoding_to_camera(
                net.camera_head(tokens, patch_token_start=ps).float(), (H, W), build_intrinsics=True
            )
            head = net.dense_head
            S = images.shape[1]
            idx = list(head.intermediate_layer_idx)

            def run(s, e, *layers):
                full = [None] * len(tokens)
                for i, t in zip(idx, layers):
                    full[i] = t
                return head._forward_impl(full, images, ps, s, e)[0]

            d = torch.cat(
                [
                    checkpoint(run, s, min(s + 8, S), *[tokens[i] for i in idx], use_reentrant=False)
                    for s in range(0, S, 8)
                ],
                dim=1,
            )
        return ext[0, :, :3, :3].float(), ext[0, :, :3, 3].float(), d[0, ..., 0].float()
