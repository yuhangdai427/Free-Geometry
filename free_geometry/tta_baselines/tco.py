"""TCO baseline with the official TCO code (third_party/TCO) and its per-dataset settings. VGGT: TCO's own LoRA-VGGT and
adaptation loop. DA3-G: TCO's LoRA on the alternating backbone blocks and TCO's loss, with our memory-bounded DA3 forward."""

from __future__ import annotations

import os
import random
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import Baseline

TCO_DIR = Path(os.environ.get('TCO_DIR', Path(__file__).resolve().parents[2] / 'third_party' / 'TCO'))
DEFAULTS = dict(
    tco_steps=40,
    tco_lr=5e-4,
    lambda_pose=1,
    pose_translation_weight=2,
    enforce_canonical_reference=True,
    lambda_intrinsics=0.01,
    tco_num_pose_pairs=None,
    pose_rot_loss_type='angle',
    pose_trans_loss_type='normed_l1',
    lambda_depth=0,
    lambda_mv_consistency=0.2,
    mv_depth_weight=0,
    mv_normal_weight=0,
    mv_rgb_weight=1,
    num_view_groups=100,
    use_cos_weighting=True,
    lambda_redundancy=0,
    lora_rank=4,
    lora_alpha=16,
    lora_target_modules=['qkv', 'proj', 'fc1', 'fc2'],
    lora_dropout=0.0,
)
PER_DATASET = {
    'dtu': dict(tco_steps=50, tco_lr=2e-4, lambda_mv_consistency=1),
    'sevenscenes': dict(tco_steps=40, tco_lr=1e-3, lambda_mv_consistency=0.2),
    'eth3d': dict(tco_steps=40, tco_lr=5e-4, lambda_mv_consistency=0.2),
    'scannetpp': dict(tco_steps=40, tco_lr=1e-3, lambda_mv_consistency=0.2),
}
AMP = torch.bfloat16


def _use_tco_peft() -> None:
    """Make ``import peft`` resolve to TCO's own peft folder (not a pip package of the same name)."""
    for k in [k for k in sys.modules if k == 'peft' or k.startswith('peft.')]:
        del sys.modules[k]
    _peft = types.ModuleType('peft')
    _peft.__path__ = [str(TCO_DIR / 'peft')]
    sys.modules['peft'] = _peft


class _VGGTBackend:
    def __init__(self, adapter):
        import vggt.models.vggt as _vm

        assert (
            Path(_vm.__file__).resolve().is_relative_to(TCO_DIR.resolve())
        ), f'TCO needs its own vggt first on PYTHONPATH, got {_vm.__file__}'
        from tco_vggt_lora import TCO_VGGT_LoRA

        model = adapter.wrapper
        tco = TCO_VGGT_LoRA(enable_track=False)
        missing, unexpected = tco.load_state_dict(model.model.state_dict(), strict=False)
        assert not missing and all(k.startswith('track_head') for k in unexpected), (missing, unexpected[:5])
        dev = next(model.model.parameters()).device
        model.model = tco.to(dev).eval()
        model.model.requires_grad_(False)
        self.adapter = adapter
        self.adapted = None

    def adapt(self, X01, E, K, cfg, info):
        import tco_vggt_lora as _tv

        orig, rec = _tv.compute_tco_losses, []

        def logged(*a, **k):
            k = dict(
                k,
                predictions={
                    kk: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                    for kk, v in k['predictions'].items()
                },
                images=k['images'].float() if torch.is_tensor(k.get('images')) else k.get('images'),
            )
            with torch.autocast('cuda', enabled=False):
                out = orig(*a, **k)
            rec.append(
                (float(out[0]), {kk: float(v) for kk, v in out[1].items() if torch.is_tensor(v) and v.numel() == 1})
            )
            return out

        _tv.compute_tco_losses = logged
        try:
            with torch.enable_grad(), torch.autocast('cuda', dtype=AMP):
                self.adapted = self.adapter.network(X01[None], gt_extrinsics=E, gt_intrinsics=K, **cfg)
            bad = [k for k in ('depth', 'pose_enc', 'depth_conf') if not bool(torch.isfinite(self.adapted[k]).all())]
            if bad:
                raise RuntimeError(f'TCO: non-finite adapted {bad}')
        finally:
            _tv.compute_tco_losses = orig
        net = self.adapter.network
        lp = net.get_lora_parameters() if getattr(net, '_lora_setup_done', False) else []
        return dict(
            info,
            loss_first=rec[0][0] if rec else None,
            loss_last=rec[-1][0] if rec else None,
            terms_first=rec[0][1] if rec else None,
            terms_last=rec[-1][1] if rec else None,
            lora_params=sum(p.numel() for p in lp),
        )

    def predict(self, batch, accelerator):
        a = self.adapted
        self.adapted = None
        return self.adapter.wrapper._postprocess_predictions(
            batch, {'pose_enc': a['pose_enc'], 'depth': a['depth'], 'depth_conf': a['depth_conf']}
        )

    def off(self):
        self.adapter.network.reset_lora_adapters(merge_weights=False)


class _DA3Backend:
    def __init__(self, adapter):
        from peft.lora import LoRAModel

        vit = adapter.network.backbone.pretrained
        adapter.network.requires_grad_(False)
        self.vit = vit
        self.adapter = adapter
        for blk in vit.blocks:  # SwiGLU MLP written out so that TCO's LoRA sees w12 / w3 as linear layers
            mlp = blk.mlp
            if hasattr(mlp, 'w12') and hasattr(mlp, 'w3'):

                def fwd(x, _m=mlp):
                    x1, x2 = _m.w12(x).chunk(2, dim=-1)
                    return _m.w3(F.silu(x1) * x2)

                mlp.forward = fwd

        a0 = vit.alt_start if vit.alt_start != -1 else 0
        self.lora_blocks = list(vit.blocks)[a0:]
        backend = self

        class DA3LoRA(LoRAModel):
            def __init__(self_):
                self_._init_lora_model()

            def get_lora_target_modules(self_):
                return backend.lora_blocks

        self.hold = DA3LoRA()

    def adapt(self, X01, E, K, cfg, info, trained_norm):
        from tco_loss import compute_tco_losses
        from utils.geometry import extrinsics_to_se3, invert_se3, unproject_depth_to_world_points_torch

        hold = self.hold
        tl = ['qkv', 'proj', 'w12', 'w3']
        terms = []
        hold.reset_lora_adapters(merge_weights=False)
        hold.setup_lora_adapters(cfg['lora_rank'], cfg['lora_alpha'], tl, cfg['lora_dropout'])
        prm = hold.get_lora_parameters()
        hold.enable_lora_gradients()
        opt = torch.optim.Adam(prm, lr=cfg['tco_lr'])
        assert trained_norm() == 0.0, 'TCO-DA3: LoRA B not zero after the per-scene setup'
        rgb = X01[None]
        losses = []
        with torch.enable_grad():
            for step in range(cfg['tco_steps']):
                p = self.adapter.baseline_grad_forward(X01, amp=AMP)
                d = p['depth'][..., None]
                E4 = extrinsics_to_se3(p['extrinsics'][..., :3, :4].float())
                pred = dict(
                    extrinsics=E4,
                    camera_poses=invert_se3(E4),
                    intrinsics=p['intrinsics'].float(),
                    depth=d.float(),
                    depth_conf=p['depth_conf'].float(),
                )
                pred['depth_points'] = unproject_depth_to_world_points_torch(
                    pred['depth'], pred['extrinsics'], pred['intrinsics']
                )
                with torch.autocast('cuda', enabled=False):
                    loss, ld = compute_tco_losses(
                        predictions=pred,
                        images=rgb,
                        depths=None,
                        depth_masks=None,
                        depth_alignment_mode='per_scene',
                        depth_confidence_percentile=0.5,
                        depth_scale_reg_weight=0.0,
                        depth_shift_reg_weight=0.0,
                        gt_extrinsics=E,
                        gt_intrinsics=K,
                        lambda_pose=cfg['lambda_pose'],
                        lambda_depth=0.0,
                        pose_translation_weight=cfg['pose_translation_weight'],
                        lambda_intrinsics=cfg['lambda_intrinsics'],
                        lambda_mv_consistency=cfg['lambda_mv_consistency'],
                        pose_rot_loss_type=cfg['pose_rot_loss_type'],
                        pose_trans_loss_type=cfg['pose_trans_loss_type'],
                        mv_depth_weight=cfg['mv_depth_weight'],
                        mv_normal_weight=0.0,
                        mv_rgb_weight=cfg['mv_rgb_weight'],
                        num_view_groups=cfg['num_view_groups'],
                        use_cos_weighting=cfg['use_cos_weighting'],
                        lambda_redundancy=0.0,
                        meta_info={'sample_idx': None, 'tco_step': step, 'scene_name': None},
                    )
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f'TCO: non-finite loss at step {step}')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(prm, max_norm=1.0)
                opt.step()
                losses.append(float(loss))
                terms.append({k: float(v) for k, v in ld.items() if torch.is_tensor(v) and v.numel() == 1})
        hold.disable_lora_gradients()
        return dict(
            info,
            loss_first=losses[0] if losses else None,
            loss_last=losses[-1] if losses else None,
            terms_first=terms[0] if terms else None,
            terms_last=terms[-1] if terms else None,
            lora_params=sum(p.numel() for p in prm),
        )

    predict = None

    def off(self):
        self.hold.reset_lora_adapters(merge_weights=False)


class TCO(Baseline):
    """TCO (official code): LoRA adaptation to the frozen priors with per-dataset settings."""

    name = 'tco'

    def __init__(self, adapter, dataset, steps=None, lr=None, lr_scale=None):
        _use_tco_peft()
        assert dataset in PER_DATASET, f'TCO: no official setting for dataset {dataset!r}'
        self.adapter = adapter
        self.cfg = dict(DEFAULTS, **PER_DATASET[dataset])
        self.ds = dataset
        self.lr_scale = None
        if steps is not None:
            self.cfg['tco_steps'] = int(steps)
        if lr is not None:
            self.cfg['tco_lr'] = float(lr)
        if lr_scale is not None:
            assert adapter.name == 'da3', 'TCO on VGGT runs the official settings, not tuned'
            self.cfg['tco_lr'] = self.cfg['tco_lr'] * float(lr_scale)
            self.lr_scale = float(lr_scale)
        backends = {'vggt': _VGGTBackend, 'da3': _DA3Backend}
        if adapter.name not in backends:
            raise NotImplementedError(f'TCO is ported to {sorted(backends)}, not {adapter.name}')
        self.backend = backends[adapter.name](adapter)
        if self.backend.predict is not None:
            self.predict = self.backend.predict

    def adapt(self, X01, seed=0):
        cfg = self.cfg
        torch.manual_seed(7 + seed)
        random.seed(7 + seed)
        S = X01.shape[0]
        info = dict(
            dataset=self.ds,
            lr_scale=self.lr_scale,
            **{
                k: cfg[k]
                for k in (
                    'tco_steps',
                    'tco_lr',
                    'lambda_pose',
                    'lambda_intrinsics',
                    'lambda_mv_consistency',
                    'mv_rgb_weight',
                    'mv_depth_weight',
                )
            },
        )
        assert self.trained_norm() == 0.0, 'TCO: an adapter is installed while the frozen priors are computed'
        with torch.no_grad():
            _, _, K0, E0 = self.adapter.baseline_forward(X01, False)
        E = torch.eye(4, device=X01.device).repeat(1, S, 1, 1)
        E[0, :, :3, :] = E0.float()
        K = K0[None].float()
        if isinstance(self.backend, _VGGTBackend):
            return self.backend.adapt(X01, E, K, cfg, info)
        return self.backend.adapt(X01, E, K, cfg, info, self.trained_norm)

    def trained_norm(self):
        return (
            float(
                sum(
                    float(p.detach().float().square().sum())
                    for n, p in self.adapter.network.named_parameters()
                    if n.endswith('lora_B')
                )
            )
            ** 0.5
        )

    def expects_training(self):
        return self.cfg['tco_steps'] > 0

    def off(self):
        self.backend.off()
