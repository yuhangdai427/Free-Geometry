"""DVLT (DVLT config ``dvlt``). DVLT predicts a ray map; the benchmark recovers its cameras by a RANSAC homography fit, which
is not differentiable. Here the rotation is the Kabsch fit of the predicted world ray directions to the same rays in the camera
frame of the current prediction: its value equals DVLT's own rotation and its gradient follows the ray field. The camera
centre is the mean ray origin and the depth is the decoder's depth. Its pose loss is split into a rotation and a
translation-direction term (configs/models/dvlt.yaml)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import ModelAdapter
from .checkpointing import checkpoint_block_lists


class DVLTAdapter(ModelAdapter):
    """DVLT: cameras recovered from its ray map; adapts in eval mode."""

    name = 'dvlt'
    train_mode = False
    final_through_consensus_path = True

    def ray_map_and_depth(self, images):
        """forward_inference without its no_grad: encoder (blocks checkpointed), the inference solver with each recurrent step
        checkpointed, the ray / depth decoders per 8 frames checkpointed; fp16. Returns the full-resolution ray map
        (S,H,W,6: direction, origin) and depth (S,H,W)."""
        from torch.utils.checkpoint import checkpoint
        from dvlt.model.dvlt.model import _slice_expand_flatten

        m = self.network
        B, S, _, H, W = images.shape
        with checkpoint_block_lists([m.patch_embed_encoder.blocks]), torch.autocast('cuda', dtype=torch.float16):
            z0 = m._encode_images(images)
            reg = m.register_token.expand(B, S, -1, -1).reshape(B * S, m.num_register_tokens, -1)
            x = torch.cat([_slice_expand_flatten(m.camera_token, B, S), reg, z0], dim=1)
            rope = m._get_rope_positions(B * S, H, W, images.device)
            if m.k_sampling == 'linspace':
                ts = torch.linspace(0.0, 1.0, m.inference_steps).tolist()
                for i in range(m.inference_steps):
                    x = checkpoint(
                        m._interval_step,
                        x,
                        ts[i],
                        ts[i + 1] if i + 1 < m.inference_steps else 1.0,
                        rope,
                        B,
                        S,
                        use_reentrant=False,
                    )
            else:
                for start, end in m._block_ranges:
                    for k in range(start, end):
                        x = checkpoint(m._step, x, k, rope, B, S, use_reentrant=False)

            def dec(f, p):
                o = m._decode(f, H, W, 1, f.shape[0], p)
                return o['rays'], o['depth']

            outs = [checkpoint(dec, x[i : i + 8], rope[i : i + 8], use_reentrant=False) for i in range(0, B * S, 8)]
        r = torch.cat([o[0][0] for o in outs], 0).float()
        d = torch.cat([o[1][0] for o in outs], 0).float()
        return r, d[..., 0]

    def forward_cameras_depth(self, images):
        """Differentiable cameras (from the ray map) and depth of the input views."""
        from dvlt.common.rays import _camray_to_caminfo

        r, d = self.ray_map_and_depth(images)
        S, H, W = d.shape
        ps = self.wrapper.patch_size
        with torch.autocast('cuda', enabled=False):  # the QR inside the camera fit has no fp16 kernel
            return _rays_to_differentiable_camera(r.float(), d.float(), S, H, W, ps, _camray_to_caminfo)


def _rays_to_differentiable_camera(r, d, S, H, W, ps, _camray_to_caminfo):
    rp = (
        F.interpolate(r.permute(0, 3, 1, 2), size=(H // ps, W // ps), mode='bilinear', align_corners=True)
        .permute(0, 2, 3, 1)
        .reshape(S, -1, 6)
    )
    dirs = F.normalize(rp[..., :3], dim=-1)
    with torch.no_grad():
        R0 = _camray_to_caminfo(
            rp.detach()[None].reshape(1, S, H // ps, W // ps, 6),
            torch.ones(1, S, H // ps, W // ps, device=r.device),
            H,
            W,
            reproj_threshold=0.2,
        )[0][0]
        kc = torch.einsum(
            'sji,snj->sni', R0.float(), dirs.detach()
        )  # camera-frame rays of the current prediction (R0^T d)
    Hm = torch.einsum('sni,snj->sij', kc, dirs)  # sum_n k d^T
    U, _, Vh = torch.linalg.svd(Hm)
    D = torch.ones(S, 3, device=r.device)
    D[:, 2] = torch.sign(torch.det(Vh.transpose(1, 2) @ U.transpose(1, 2)))
    Rc2w = Vh.transpose(1, 2) @ torch.diag_embed(D) @ U.transpose(1, 2)
    C = rp[..., 3:].mean(1)
    Rw = Rc2w.transpose(1, 2)
    return Rw, -(Rw @ C[..., None])[..., 0], d
