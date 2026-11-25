"""VGGT (DVLT config ``vggt``)."""

from __future__ import annotations

import contextlib

import torch

from .base import ModelAdapter


class VGGTAdapter(ModelAdapter):
    """VGGT, with two optional memory savings (MemoryConfig)."""

    name = 'vggt'
    train_mode = True
    final_through_consensus_path = False

    def __init__(self, wrapper) -> None:
        super().__init__(wrapper)
        self.slim_tokens = False

    @property
    def backbone(self) -> torch.nn.Module:
        """The aggregator (target of the LoRA / all-weights ablations)."""
        return self.network.aggregator

    def prepare_adaptation(self, memory) -> None:
        """slim_tokens: keep only what the heads read for the backward pass. fp16_frozen_weights: store the aggregator's
        non-normalization weights in fp16 once per process (its matmuls run under fp16 autocast anyway); normalization
        parameters stay fp32 because they are trained; the heads (fp32) are untouched."""
        self.slim_tokens = memory.slim_tokens
        net = self.network
        if memory.fp16_frozen_weights and not getattr(net, '_fp16_frozen_weights', False):
            for mod in net.aggregator.modules():
                if 'Norm' not in type(mod).__name__:
                    for p in mod.parameters(recurse=False):
                        p.data = p.data.half()
            net._fp16_frozen_weights = True

    def forward_cameras_depth(self, images):
        """Aggregator in fp16 (checkpointed blocks in train mode), camera head and depth head in fp32 as upstream; the depth
        head runs 8 frames at a time, checkpointed."""
        from torch.utils.checkpoint import checkpoint
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        net = self.network
        H, W = images.shape[-2:]
        with torch.autocast('cuda', dtype=torch.float16):
            tokens, ps = net.aggregator(images)
        if self.slim_tokens:  # keep the depth head's 4 layers and the last layer's camera token (same values)
            keep = set(net.depth_head.intermediate_layer_idx)
            L = len(tokens)
            tokens = [
                t.clone() if i in keep else (t[:, :, :1].clone() if i == L - 1 else None) for i, t in enumerate(tokens)
            ]
        with torch.autocast('cuda', enabled=False):
            pose_enc = net.camera_head(tokens)[-1]
            extr, _ = pose_encoding_to_extri_intri(pose_enc.float(), (H, W))
            head = net.depth_head
            S = images.shape[1]
            idx = list(head.intermediate_layer_idx)

            def run(s, e, *layers):
                full = [None] * len(tokens)
                for i, t in zip(idx, layers):
                    full[i] = t
                return head._forward_impl(full, images, ps, s, e)[0]

            depth = torch.cat(
                [
                    checkpoint(run, s, min(s + 8, S), *[tokens[i] for i in idx], use_reentrant=False)
                    for s in range(0, S, 8)
                ],
                dim=1,
            )
        return extr[0, :, :3, :3].float(), extr[0, :, :3, 3].float(), depth[0, ..., 0].float()

    def baseline_forward(self, x01, grad):
        """Depth, confidence, intrinsics and w2c cameras for the baselines (see ModelAdapter)."""
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        S, _, H, Wd = x01.shape
        with contextlib.nullcontext() if grad else torch.no_grad():
            m = self.network
            m.aggregator.train(grad)
            with torch.autocast('cuda', dtype=torch.float16):
                tokens, start = m.aggregator(x01[None])
            with torch.autocast('cuda', enabled=False):
                pose = m.camera_head(tokens)[-1]
                if grad:
                    from torch.utils.checkpoint import checkpoint

                    head = m.depth_head
                    idx = list(head.intermediate_layer_idx)

                    def run(s0, e0, *layers):
                        full = [None] * len(tokens)
                        for i_, t_ in zip(idx, layers):
                            full[i_] = t_
                        return head._forward_impl(full, x01[None], start, s0, e0)

                    outs = [
                        checkpoint(run, s0, min(s0 + 4, S), *[tokens[i_] for i_ in idx], use_reentrant=False)
                        for s0 in range(0, S, 4)
                    ]
                    depth = torch.cat([o[0] for o in outs], dim=1)
                    conf = torch.cat([o[1] for o in outs], dim=1)
                else:
                    depth, conf = m.depth_head(tokens, images=x01[None], patch_start_idx=start)
            E, K = pose_encoding_to_extri_intri(pose.float(), (H, Wd))
            return depth[0, ..., 0].float(), conf[0].float(), K[0].float(), E[0].float()
