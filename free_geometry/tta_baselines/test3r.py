"""Test3R baseline (reimplementation following the paper): learnable visual prompts in the per-image encoder, trained per
scene on the consistency of the two pointmaps that two image pairs sharing their first view predict for it. Per-model prompt
ports: VGGT (patches/vggt.patch: vggt/models/vggt_test3r.py) and DA3-G (:class:`DA3Prompts`)."""

from __future__ import annotations

import random

import torch

from ..models.checkpointing import checkpoint_vit_blocks
from .common import Baseline

#: the paper's learning rate per dataset (DVLT dataset names)
PAPER_LR = {'sevenscenes': 1e-5, 'dtu': 4e-5, 'eth3d': 1e-5, 'scannetpp': 1e-5}


class DA3Prompts:
    """Deep visual prompts in DA3's per-image encoder (the blocks before alt_start), as official Test3R prompts the DUSt3R
    encoder: zero init, inserted after the cls token, no positional embedding, replaced after every block (block 1 keeps the
    output of block 0), dropped at the end of the encoder. The alternating blocks get no prompts."""

    def __init__(self, dnet, size):
        vit = dnet.backbone.pretrained
        self.vit, self.size = vit, size
        self.active = False
        self._carry = None
        n_enc = vit.alt_start if vit.alt_start != -1 else len(vit.blocks)
        self.idx = {id(vit.blocks[i]): i for i in range(n_enc)}
        self.P = torch.nn.Parameter(torch.zeros(n_enc, size, vit.embed_dim, device='cuda'))
        orig = vit.process_attention
        ps = vit.patch_start_idx

        def pa(x, block, attn_type='global', pos=None, attn_mask=None):
            if not self.active or attn_type != 'local' or id(block) not in self.idx:
                return orig(x, block, attn_type, pos=pos, attn_mask=attn_mask)
            i = self.idx[id(block)]
            b, s = x.shape[:2]
            if i == 1 and self._carry is not None and self._carry.shape[:2] == (b, s):
                p = self._carry
            else:
                p = self.P[max(i - 1, 0)].to(x.dtype)[None, None].expand(b, s, -1, -1)
            x2 = torch.cat([x[:, :, :ps], p.to(x.dtype), x[:, :, ps:]], dim=2)
            pos2 = (
                None
                if pos is None
                else torch.cat(
                    [
                        pos[:, :, :ps],
                        torch.zeros(b, s, size, pos.shape[-1], dtype=pos.dtype, device=pos.device),
                        pos[:, :, ps:],
                    ],
                    dim=2,
                )
            )
            y = orig(x2, block, 'local', pos=pos2, attn_mask=attn_mask)
            self._carry = y[:, :, ps : ps + size] if i == 0 else None
            return torch.cat([y[:, :, :ps], y[:, :, ps + size :]], dim=2)

        vit.process_attention = pa


class _VGGTPrompts:
    """VGGT: the network is replaced by VGGTTest3R (same weights + prompts in the first ``enc_blocks`` frame-attention blocks)."""

    default_target = 'points'

    def __init__(self, adapter, prompt, enc_blocks):
        from vggt.models.vggt_test3r import VGGTTest3R

        model = adapter.wrapper
        t3r = VGGTTest3R(prompt_size=prompt, prompt_site='encoder', prompt_enc_blocks=enc_blocks, enable_track=False)
        missing, unexpected = t3r.load_state_dict(model.model.state_dict(), strict=False)
        assert set(missing) == {'aggregator.ttt_prompt'} and all(k.startswith('track_head') for k in unexpected), (
            missing,
            unexpected[:3],
        )
        dev = next(model.model.parameters()).device
        model.model = t3r.to(dev).eval()
        model.model.requires_grad_(False)
        self.adapter = adapter

    def prompt(self):
        return self.adapter.network.aggregator.ttt_prompt

    def pair_loss(self, X01, ch, target):
        from vggt.test_time_adaption.test3r_utils import ttt_consistency_loss_batched

        return ttt_consistency_loss_batched(
            self.adapter.network, X01, ch, amp_dtype=torch.float16, use_amp=True, target=target
        )

    def on(self, train=False):
        self.adapter.network.train(train)

    def off(self):
        self.adapter.network.eval()


class _DA3Prompts:
    """DA3-G: prompts in the per-image encoder blocks (:class:`DA3Prompts`); the loss compares the two depth maps of the
    shared first view, back-projected with their own intrinsics."""

    default_target = 'depth'

    def __init__(self, adapter, prompt, enc_blocks):
        adapter.network.requires_grad_(False)
        self.da3p = DA3Prompts(adapter.network, prompt)
        self.adapter = adapter

    def prompt(self):
        return self.da3p.P

    def pair_loss(self, X01, ch, target):
        net = self.adapter.network
        images = (X01 - net._img_mean[0]) / net._img_std[0]
        i1 = torch.tensor([[t[0], t[1]] for t in ch], device=images.device)
        i2 = torch.tensor([[t[0], t[2]] for t in ch], device=images.device)
        M = len(ch)
        x = torch.cat([images[i1], images[i2]], dim=0)
        with checkpoint_vit_blocks(net.backbone.pretrained, True), torch.autocast('cuda', dtype=torch.float16):
            p = net(x, extrinsics=None, intrinsics=None, use_ray_pose=False, ref_view_strategy='first')
        d = p['depth']
        d = d[..., 0] if d.dim() == 5 else d
        K = p['intrinsics']
        d, K = d[:, 0].float(), K[:, 0].float()
        H, Wd = d.shape[-2:]
        v, u = torch.meshgrid(
            torch.arange(H, device=d.device, dtype=d.dtype) + 0.5,
            torch.arange(Wd, device=d.device, dtype=d.dtype) + 0.5,
            indexing='ij',
        )
        X = (u - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * d
        Y = (v - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * d
        pts = torch.stack([X, Y, d], dim=-1)
        a, b = pts[:M], pts[M:]
        valid = torch.isfinite(a).all(-1) & torch.isfinite(b).all(-1) & (a[..., 2] > 1e-4) & (b[..., 2] > 1e-4)
        if int(valid.sum()) < 10:
            return (a - b).abs().mean() * 0.0
        return (a[valid] - b[valid]).abs().mean()

    def on(self, train=False):
        self.da3p.active = True

    def off(self):
        self.da3p.active = False


BACKENDS = {'vggt': _VGGTPrompts, 'da3': _DA3Prompts}


class Test3R(Baseline):
    """Test3R (reimplemented): visual prompts trained on image triplets for pairwise consistency."""

    name = 'test3r'

    def __init__(
        self,
        adapter,
        dataset,
        triplets=165,
        lr=None,
        accum=2,
        batch=2,
        prompt=32,
        enc_blocks=None,
        target=None,
        clip=None,
        lr_scale=None,
    ):
        assert lr is not None or dataset in PAPER_LR, f'Test3R: no paper lr for dataset {dataset!r}'
        lr = PAPER_LR[dataset] if lr is None else float(lr)
        if lr_scale is not None:
            lr = lr * float(lr_scale)
        if adapter.name not in BACKENDS:
            raise NotImplementedError(f'Test3R is ported to {sorted(BACKENDS)}, not {adapter.name}')
        if enc_blocks is None and adapter.name == 'vggt':
            enc_blocks = 12
        self.backend = BACKENDS[adapter.name](adapter, prompt, enc_blocks)
        self.lr_scale = lr_scale
        self.target = target or self.backend.default_target
        self.clip = clip
        self.ds = dataset
        self.K, self.lr, self.accum, self.batch = triplets, lr, accum, batch
        self.enc_blocks, self.prompt_size = enc_blocks, prompt

    def prompt(self):
        return self.backend.prompt()

    def reset(self):
        with torch.no_grad():
            self.prompt().zero_()

    def trained_norm(self):
        return float(self.prompt().detach().float().norm())

    def expects_training(self):
        return self.K > 0

    def pair_loss(self, X01, ch):
        return self.backend.pair_loss(X01, ch, self.target)

    def adapt(self, X01, seed=0):
        from vggt.test_time_adaption.test3r_utils import build_test3r_triplets

        n = X01.shape[0]
        trip = build_test3r_triplets(num_views=n, seed=43 + seed, max_triplets=self.K)
        self.reset()
        P = self.prompt()
        assert self.trained_norm() == 0.0, 'Test3R: prompts not zero after the per-scene reset'
        fixed = build_test3r_triplets(num_views=n, seed=999, max_triplets=8)
        self.on(train=False)
        with torch.no_grad():
            loss_fixed_before = sum(
                float(self.pair_loss(X01, fixed[i : i + 2])) for i in range(0, len(fixed), 2)
            ) / max(1, (len(fixed) + 1) // 2)
        P.requires_grad_(True)
        self.on(train=True)
        torch.manual_seed(7 + seed)
        random.seed(7 + seed)
        opt = torch.optim.AdamW([P], lr=self.lr, betas=(0.9, 0.95), weight_decay=0.0)
        opt.zero_grad(set_to_none=True)
        chunks = [trip[i : i + self.batch] for i in range(0, len(trip), self.batch)]
        per_update = max(1, self.accum // self.batch) if self.batch <= self.accum else 1
        losses, skipped, updates, LS = [], 0, 0, 1024.0
        gn = []
        with torch.enable_grad():
            for ci, ch in enumerate(chunks):
                loss = self.pair_loss(X01, ch)
                (loss * LS / per_update).backward()
                losses.append(float(loss.detach()))
                if (ci + 1) % per_update == 0 or ci + 1 == len(chunks):
                    g = P.grad
                    if g is None or not torch.isfinite(g).all():
                        skipped += 1
                    else:
                        g.div_(LS)
                        gn.append(float(g.norm()))
                        if self.clip:
                            torch.nn.utils.clip_grad_norm_([P], float(self.clip))
                        opt.step()
                        updates += 1
                    opt.zero_grad(set_to_none=True)
        P.requires_grad_(False)
        self.on(train=False)
        if len(trip) and (updates == 0 or skipped > 0.1 * (updates + skipped)):
            raise RuntimeError(f'Test3R: {skipped} of {updates+skipped} updates non-finite')
        with torch.no_grad():
            loss_fixed_after = sum(float(self.pair_loss(X01, fixed[i : i + 2])) for i in range(0, len(fixed), 2)) / max(
                1, (len(fixed) + 1) // 2
            )
        k = max(1, len(losses) // 10)
        return dict(
            triplets=len(trip),
            updates=updates,
            skipped_nonfinite=skipped,
            loss_first_tenth=sum(losses[:k]) / k,
            loss_last_tenth=sum(losses[-k:]) / k,
            prompt_norm=float(P.norm()),
            grad_norm_first=gn[0] if gn else None,
            grad_norm_mean=sum(gn) / len(gn) if gn else None,
            loss_fixed_before=loss_fixed_before,
            loss_fixed_after=loss_fixed_after,
            dataset=self.ds,
            lr=self.lr,
            lr_scale=self.lr_scale,
            max_triplets=self.K,
            batch=self.batch,
            accum=self.accum,
            prompt=self.prompt_size,
            enc_blocks=self.enc_blocks,
            target=self.target,
            clip=self.clip,
        )

    def on(self, train=False):
        self.backend.on(train)

    def off(self):
        self.reset()
        self.backend.off()
