"""Depth Anything 3-Giant (DVLT config ``da3-giant`` with ``model.da3_cfg.use_ray_pose=False``: cameras from its camera
decoder, as DA3 itself does). The reference view follows the wrapper config's ``ref_view_strategy`` (``first`` in DVLT's
``da3-giant`` config: the first input view, as for the other models)."""

from __future__ import annotations

import contextlib

import torch

from .base import ModelAdapter
from .checkpointing import checkpoint_block_lists, checkpoint_vit_blocks


class DA3Adapter(ModelAdapter):
    """Depth Anything 3-Giant: cameras from the camera decoder, per-block checkpointing while adapting."""

    name = 'da3'
    train_mode = True
    final_through_consensus_path = False

    def __init__(self, wrapper) -> None:
        super().__init__(wrapper)
        assert not wrapper.cfg.get(
            'use_ray_pose', True
        ), 'DA3-G runs with its camera decoder: model.da3_cfg.use_ray_pose=False'

    @property
    def backbone(self) -> torch.nn.Module:
        """The ViT backbone (target of the LoRA / all-weights ablations)."""
        return self.network.backbone

    def forward_cameras_depth(self, images):
        """Backbone fp16 with checkpointed blocks; w2c R, t from the camera decoder (autocast off, as upstream); depth from the
        DualDPT head 8 frames at a time, checkpointed."""
        from addict import Dict as ADict
        from torch.utils.checkpoint import checkpoint

        model = self.wrapper
        net = model.model
        x = (images - net._img_mean) / net._img_std
        H, W = x.shape[-2:]
        with checkpoint_vit_blocks(net.backbone.pretrained, True), torch.autocast('cuda', dtype=torch.float16):
            feats, _ = net.backbone(
                x, cam_token=None, export_feat_layers=[], ref_view_strategy=model.cfg.get('ref_view_strategy', 'first')
            )
        with torch.autocast('cuda', enabled=False):
            cam = net._process_camera_estimation(feats, H, W, ADict())
        E = cam.extrinsics.float().reshape(-1, *cam.extrinsics.shape[-2:])
        b, s, tk, ch = feats[0][0].shape
        patches = [f[0].reshape(b * s, tk, ch).float() for f in feats]

        def dec(*v):
            with torch.autocast('cuda', enabled=False):
                return net.head._forward_impl(list(v), H, W, patch_start_idx=0)['depth']

        depth = torch.cat(
            [checkpoint(dec, *[f[i : i + 8] for f in patches], use_reentrant=False) for i in range(0, b * s, 8)], 0
        ).float()
        return E[:, :3, :3], E[:, :3, 3], depth.reshape(s, H, W)

    # ------------------------------------------------------------------ baselines
    def baseline_grad_forward(self, x01, amp=torch.float16) -> dict:
        """Forward for baseline training with bounded memory: backbone with per-block checkpointing, camera decoder on the
        last features (autocast off), DualDPT head 8 frames at a time, checkpointed.
        Returns depth (1,S,H,W), depth_conf (1,S,H,W), extrinsics (1,S,4,4) w2c, intrinsics."""
        from addict import Dict as ADict
        from torch.utils.checkpoint import checkpoint

        model = self.wrapper
        net = model.model
        x = (x01[None] - net._img_mean) / net._img_std
        H, W = x.shape[-2:]
        with checkpoint_block_lists([net.backbone.pretrained.blocks]), torch.autocast('cuda', dtype=amp):
            feats, _ = net.backbone(
                x, cam_token=None, export_feat_layers=[], ref_view_strategy=model.cfg.get('ref_view_strategy', 'first')
            )
        with torch.autocast('cuda', enabled=False):
            cam = net._process_camera_estimation(feats, H, W, ADict())
        b, s_, tk, ch = feats[0][0].shape
        patches = [f[0].reshape(b * s_, tk, ch).float() for f in feats]

        def dec(*v):
            with torch.autocast('cuda', enabled=False):
                o = net.head._forward_impl(list(v), H, W, patch_start_idx=0)
            return o['depth'], o['depth_conf']

        outs = [checkpoint(dec, *[f[i : i + 8] for f in patches], use_reentrant=False) for i in range(0, b * s_, 8)]
        d = torch.cat([o[0] for o in outs], 0).float().reshape(1, s_, H, W)
        c = torch.cat([o[1] for o in outs], 0).float().reshape(1, s_, H, W)
        E = cam.extrinsics.float()
        E = (
            E
            if E.shape[-2] == 4
            else torch.cat([E, torch.tensor([0, 0, 0, 1.0], device=E.device).expand(*E.shape[:-2], 1, 4)], -2)
        )
        return dict(depth=d, depth_conf=c, extrinsics=E, intrinsics=cam.intrinsics.float())

    def baseline_forward(self, x01, grad):
        """Depth, confidence, intrinsics and w2c cameras for the baselines (see ModelAdapter)."""
        with contextlib.nullcontext() if grad else torch.no_grad():
            if grad:
                p = self.baseline_grad_forward(x01)
                return p['depth'][0], p['depth_conf'][0], p['intrinsics'][0], p['extrinsics'][0][..., :3, :4]
            model = self.wrapper
            net = model.model
            x = (x01[None] - net._img_mean) / net._img_std
            with torch.autocast('cuda', dtype=torch.float16):
                p = net(
                    x,
                    extrinsics=None,
                    intrinsics=None,
                    use_ray_pose=False,
                    ref_view_strategy=model.cfg.get('ref_view_strategy', 'first'),
                )
            d = p['depth']
            d = d[..., 0] if d.dim() == 5 else d
            return (
                d[0].float(),
                p['depth_conf'][0].float(),
                p['intrinsics'][0].float(),
                p['extrinsics'][0][..., :3, :4].float(),
            )
