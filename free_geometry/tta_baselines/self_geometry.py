"""Self-Geometry baseline (reimplementation following the paper), for VGGT and DA3-G through their adapters."""

from __future__ import annotations

import math
import random
import time

import torch
import torch.nn.functional as F

from .common import Baseline, LoRALinear

# LoRA parameter count of the paper's setting (rank 64 on every qkv of the backbone), checked at construction
SG_LORA_PARAMS = {'vggt': 18874368, 'da3': 15728640}


class SelfGeometry(Baseline):
    """Self-Geometry, reimplemented following the paper: LoRA (rank 64) on the qkv projections of the backbone, trained
    per scene for iters steps on multi-view consistency, epipolar, photometric, smoothness and depth-consistency terms
    computed from SuperPoint + LightGlue matches of the scene's views; the best checkpoint by the matching score is kept."""

    name = 'self_geometry'

    def __init__(
        self,
        adapter,
        iters=50,
        lr=5e-5,
        rank=64,
        bin_deg=15.0,
        keypoints=2048,
        select='fixed',
        filter='init',
        max_deg=120.0,
    ):
        from lightglue import LightGlue, SuperPoint

        self.adapter, self.kind, self.iters, self.lr, self.bin = adapter, adapter.name, iters, float(lr), bin_deg
        self.select, self.filter, self.max_deg = select, filter, max_deg
        root = adapter.network
        self.loras = []
        scope = 'aggregator.' if self.kind == 'vggt' else 'backbone.'
        for name, mod in list(root.named_modules()):
            if name.startswith(scope) and isinstance(getattr(mod, 'qkv', None), torch.nn.Linear):
                lo = LoRALinear(mod.qkv, rank, rank, 0.1)
                mod.qkv = lo
                self.loras.append(lo)
        self.params = [p for lo in self.loras for p in (lo.A, lo.B)]
        self.n_params = sum(p.numel() for p in self.params)
        if rank == 64:
            assert self.n_params == SG_LORA_PARAMS[self.kind], (self.kind, self.n_params, len(self.loras))
        self.sp = SuperPoint(max_num_keypoints=keypoints, origin='corner').eval().cuda()
        self.lg = LightGlue(features='superpoint').eval().cuda()

    def set_lora(self, on, train=False):
        for lo in self.loras:
            lo.on = on
            lo.train(train)

    def adapt(self, X01, seed=0):
        a_iters, lr = self.iters, self.lr
        N = X01.shape[0]
        RGB = X01
        t0 = time.monotonic()
        fwd = lambda x, grad: self.adapter.baseline_forward(x, grad)
        params = self.params
        for p in self.adapter.network.parameters():
            p.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        g = torch.Generator(device='cuda').manual_seed(7 + seed)
        torch.manual_seed(7 + seed)
        random.seed(7 + seed)
        for lo in self.loras:
            lo.reset(g)
        assert self.trained_norm() == 0.0, 'Self-Geometry: LoRA B not zero after the per-scene reset'

        def sample(img, xy):
            H_, W_ = img.shape[-2:]
            gg = torch.stack([xy[:, 0] / W_ * 2 - 1, xy[:, 1] / H_ * 2 - 1], -1)[None, None]
            return F.grid_sample(img[None], gg, align_corners=False, mode='bilinear', padding_mode='border')[
                0, :, 0
            ].t()

        def skew(t):
            z = torch.zeros_like(t[..., 0])
            return torch.stack(
                [
                    torch.stack([z, -t[..., 2], t[..., 1]], -1),
                    torch.stack([t[..., 2], z, -t[..., 0]], -1),
                    torch.stack([-t[..., 1], t[..., 0], z], -1),
                ],
                -2,
            )

        def residuals(D, K, E, pairs):
            out = []
            for ti, tj, xi, xj in pairs:
                dj = sample(D[tj][None], xj)[:, 0]
                Xc = torch.cat([xj, torch.ones_like(xj[:, :1])], 1) @ torch.linalg.inv(K[tj]).t() * dj[:, None]
                Rj, tjv, Ri, tiv = E[tj, :, :3], E[tj, :, 3], E[ti, :, :3], E[ti, :, 3]
                Xw = (Xc - tjv) @ Rj
                Xi = Xw @ Ri.t() + tiv
                pi = Xi @ K[ti].t()
                xh = pi[:, :2] / pi[:, 2:].clamp(min=1e-6)
                r_mvc = ((xh - xi).square().sum(-1) + 1e-12).sqrt()
                Rij = Ri @ Rj.t()
                tij = tiv - Rij @ tjv
                Fm = torch.linalg.inv(K[ti]).t() @ skew(tij) @ Rij @ torch.linalg.inv(K[tj])
                hi = torch.cat([xi, torch.ones_like(xi[:, :1])], 1)
                hj = torch.cat([xj, torch.ones_like(xj[:, :1])], 1)
                Fx = hj @ Fm.t()
                Ftx = hi @ Fm
                num = (hi * Fx).sum(-1) ** 2
                den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftx[:, 0] ** 2 + Ftx[:, 1] ** 2
                r_ec = ((num / den.clamp(min=1e-12)).clamp(min=0) + 1e-12).sqrt()
                out.append((r_mvc, r_ec, Xi[:, 2] > 1e-6))
            return out

        def mad_delta(r):
            r = r[torch.isfinite(r)]
            if r.numel() == 0:
                raise RuntimeError('Self-Geometry: no finite residual to set a Huber threshold')
            return 1.345 * 1.4826 * float(r.abs().median().clamp(min=1e-6))

        def mad_delta_step(r):
            r = r[torch.isfinite(r)]
            return 1.345 * 1.4826 * float(r.abs().median().clamp(min=1e-6)) if r.numel() else float('nan')

        def filt(rr):
            keeps = []
            for r_mvc, r_ec, ok in rr:
                with torch.no_grad():
                    keep = ok & torch.isfinite(r_ec) & torch.isfinite(r_mvc)
                    if keep.sum() > 8:
                        keep = keep & (r_ec <= 3 * 1.4826 * r_ec[keep].median())
                    if keep.sum() > 8:
                        keep = keep & (r_mvc <= 3 * 1.4826 * r_mvc[keep].median())
                keeps.append(keep)
            return keeps

        def huber(r, d):
            if r.numel() == 0:
                return r.sum() * 0.0
            r = r.abs()
            return torch.where(r <= d, 0.5 * r * r, d * (r - 0.5 * d)).mean()

        def ssim(x, y):
            C1, C2 = 0.01**2, 0.03**2
            p = lambda t: F.avg_pool2d(F.pad(t, (1, 1, 1, 1), mode='reflect'), 3, 1)
            mx, my = p(x), p(y)
            sx, sy, sxy = p(x * x) - mx**2, p(y * y) - my**2, p(x * y) - mx * my
            return ((2 * mx * my + C1) * (2 * sxy + C2) / ((mx**2 + my**2 + C1) * (sx + sy + C2))).clamp(0, 1)

        def photometric(D, K, E, rgb, ti, srcs, s=4):
            H_, W_ = D.shape[-2:]
            h, w = H_ // s, W_ // s
            v, u = torch.meshgrid(
                (torch.arange(h, device='cuda') + 0.5) * H_ / h,
                (torch.arange(w, device='cuda') + 0.5) * W_ / w,
                indexing='ij',
            )
            xy = torch.stack([u, v], -1).reshape(-1, 2)
            It = sample(rgb[ti], xy).t().reshape(1, 3, h, w)
            dt = sample(D[ti][None], xy)[:, 0]
            Xc = torch.cat([xy, torch.ones_like(xy[:, :1])], 1) @ torch.linalg.inv(K[ti]).t() * dt[:, None]
            Xw = (Xc - E[ti, :, 3]) @ E[ti, :, :3]
            res = []
            for j in srcs:
                Xj = Xw @ E[j, :, :3].t() + E[j, :, 3]
                pj = Xj @ K[j].t()
                xj = pj[:, :2] / pj[:, 2:].clamp(min=1e-6)
                ok = (
                    (Xj[:, 2] > 1e-6)
                    & torch.isfinite(xj).all(-1)
                    & (xj[:, 0] >= 0)
                    & (xj[:, 0] < W_)
                    & (xj[:, 1] >= 0)
                    & (xj[:, 1] < H_)
                )
                xj = torch.where(ok[:, None], xj, torch.zeros_like(xj))
                Iw = sample(rgb[j], xj).t().reshape(1, 3, h, w)
                okm = ok.reshape(1, 1, h, w).to(Iw.dtype)
                Iw = Iw * okm + It * (1 - okm)
                r = (0.85 * (1 - ssim(It, Iw)) / 2 + 0.15 * (It - Iw).abs()).mean(1).reshape(-1)
                ok = ok & torch.isfinite(r)
                ok = ok & (F.max_pool2d((~ok).reshape(1, 1, h, w).float(), 3, 1, 1).reshape(-1) == 0)
                res.append(r[ok])
            return torch.cat(res) if res else D.sum() * 0

        def smooth(D, rgb):
            d = D / D.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            gr = rgb.mean(1)
            dx = (d[:, :, 1:] - d[:, :, :-1]).abs() * torch.exp(-(gr[:, :, 1:] - gr[:, :, :-1]).abs())
            dy = (d[:, 1:] - d[:, :-1]).abs() * torch.exp(-(gr[:, 1:] - gr[:, :-1]).abs())
            return dx.mean() + dy.mean()

        def geodesic_deg(Ra, Rb):
            c = ((Ra @ Rb.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
            return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))

        self.set_lora(False)
        with torch.no_grad():
            feats = [self.sp.extract(RGB[i][None]) for i in range(N)]
            M = {}
            for i in range(N):
                for j in range(i + 1, N):
                    r = self.lg({'image0': feats[i], 'image1': feats[j]})
                    mm = r['matches'][0]
                    if len(mm) >= 8:
                        M[(i, j)] = (
                            feats[i]['keypoints'][0][mm[:, 0]].float(),
                            feats[j]['keypoints'][0][mm[:, 1]].float(),
                        )
            D0, _, K0, E0 = fwd(X01, False)
        t_match = time.monotonic() - t0
        th = geodesic_deg(E0[:, None, :3, :3], E0[None, :, :3, :3])
        nb = int(round(self.max_deg / self.bin)) + 1
        best = None
        for v in range(N):
            bins = [
                [
                    j
                    for j in range(N)
                    if j != v and min(nb - 1, int(th[v, j] // self.bin)) == b and ((min(v, j), max(v, j)) in M)
                ]
                for b in range(nb)
            ]
            active = [b for b in bins if b]
            cnt = torch.tensor([len(b) for b in active], dtype=torch.float)
            Hn = float(-(cnt / cnt.sum() * torch.log(cnt / cnt.sum())).sum()) if len(active) else -1.0
            if best is None or (len(active), Hn) > (best[0], best[1]):
                best = (len(active), Hn, v, active)
        _, _, vstar, active = best
        if not active:
            raise RuntimeError(f'Self-Geometry: no view pair with >= 8 matches ({len(M)} matched pairs)')

        def pairs_for(ids):
            out = []
            for tj, j in enumerate(ids[1:], start=1):
                i = ids[0]
                k = (min(i, j), max(i, j))
                if k in M:
                    xi, xj = M[k] if i < j else (M[k][1], M[k][0])
                    out.append((0, tj, xi, xj))
            return out

        full = list(range(N))
        ids0 = [vstar] + [j for j in full if j != vstar]
        Dp, Kp, Ep = D0[ids0], K0[ids0], E0[ids0]
        with torch.no_grad():
            rr = residuals(Dp, Kp, Ep, pairs_for(ids0))
            keeps0 = filt(rr)
            n_raw = sum(int(x[0].numel()) for x in rr)
            n_kept = sum(int(k.sum()) for k in keeps0)
            if self.filter == 'init':
                for key, kp in zip(
                    [(min(vstar, j), max(vstar, j)) for j in ids0[1:] if (min(vstar, j), max(vstar, j)) in M], keeps0
                ):
                    M[key] = (M[key][0][kp], M[key][1][kp])
            rm = torch.cat([x[0][k] for x, k in zip(rr, keeps0)])
            re = torch.cat([x[1][k] for x, k in zip(rr, keeps0)])
            trim = lambda r: r[r <= torch.quantile(r, 0.9)] if r.numel() > 10 else r
            d_mvc, d_ec = mad_delta(trim(rm)), mad_delta(trim(re))
            r0_pc = photometric(Dp, Kp, Ep, RGB[ids0], 0, list(range(1, N)))
            r0_pc = r0_pc[torch.isfinite(r0_pc)]
            pc_off = r0_pc.numel() == 0
            d_pc = None if pc_off else mad_delta(trim(r0_pc))

        def score():
            self.set_lora(True, train=False)
            with torch.no_grad():
                Df, _, Kf, Ef = fwd(X01[ids0], False)
                rq = residuals(Df, Kf, Ef, pairs_for(ids0))
                if self.filter != 'init':
                    kq = filt(rq)
                    ra = torch.cat([x[0][k] for x, k in zip(rq, kq)])
                    rb = torch.cat([x[1][k] for x, k in zip(rq, kq)])
                else:
                    ok_ = [x[2] & torch.isfinite(x[0]) & torch.isfinite(x[1]) for x in rq]
                    ra = torch.cat([torch.where(k, x[0], torch.full_like(x[0], 10 * d_mvc)) for x, k in zip(rq, ok_)])
                    rb = torch.cat([torch.where(k, x[1], torch.full_like(x[1], 10 * d_ec)) for x, k in zip(rq, ok_)])
                if ra.numel() == 0 or rb.numel() == 0:
                    return float('inf')
                a = huber(ra, d_mvc)
                b = huber(rb, d_ec)
            return math.sqrt(max(float(a), 0) * max(float(b), 0))

        hist, best_metric, best_state, log, best_t = [], float('inf'), None, [], 0
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
        warm = max(1, round(0.05 * a_iters))
        sched = (
            lambda t: (t + 1) / warm
            if t < warm
            else (1e-8 / lr + (1 - 1e-8 / lr) * 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, a_iters - warm))))
        )
        LS = 1024.0
        nonfinite = 0
        for t in range(a_iters):
            for gp in opt.param_groups:
                gp['lr'] = lr * sched(t)
            ids = [vstar] + [b[t % len(b)] for b in active]
            x = X01[ids]
            rgb = RGB[ids]
            self.set_lora(False)
            with torch.no_grad():
                Db, Cb, _, _ = fwd(x, False)
            self.set_lora(True, train=True)
            with torch.enable_grad():
                D, Cc, K, E = fwd(x, True)
                rr = residuals(D, K, E, pairs_for(ids))
                ks = (
                    filt(rr)
                    if self.filter == 'every'
                    else [x[2] & torch.isfinite(x[0]) & torch.isfinite(x[1]) for x in rr]
                )
                r_mvc, r_ec = torch.cat([x[0][k] for x, k in zip(rr, ks)]), torch.cat([x[1][k] for x, k in zip(rr, ks)])
                r_pc = photometric(D, K, E, rgb, 0, list(range(1, len(ids))))
                vc = Cb >= Cb.flatten(1).median(1).values[:, None, None]
                r_bdc = (D - Db)[vc]
                L = dict(
                    mvc=huber(r_mvc, d_mvc),
                    ec=huber(r_ec, d_ec),
                    pc=None if pc_off else huber(r_pc, d_pc),
                    eds=smooth(D, rgb),
                    bdc=huber(r_bdc, mad_delta_step(r_bdc.detach())),
                )
                if pc_off:
                    del L['pc']
                raw = dict(mvc=float(r_mvc.mean()), ec=float(r_ec.mean()))
                metric = None
                if self.select == 'subset':
                    metric = math.sqrt(max(raw['mvc'], 0) * max(raw['ec'], 0))
                    if t > 0 and metric < best_metric:
                        best_metric = metric
                        best_state = [p.detach().clone() for p in params]
                        best_t = t
                cur = {k: float(v) for k, v in L.items()}
                hist.append(cur)
                if len(hist) >= 3:
                    rk = {k: min(2.0, max(0.5, hist[-2][k] / max(hist[-3][k], 1e-12))) for k in L}
                    ex = {k: math.exp(rk[k]) for k in L}
                    w = {k: len(L) * ex[k] / sum(ex.values()) for k in L}
                else:
                    w = {k: 1.0 for k in L}
                aux = sum(w[k] * L[k] for k in ('pc', 'eds', 'bdc') if k in L)
                terms = [w['ec'] * L['ec'], w['mvc'] * L['mvc'], aux]
                sc = [LS / max(1.0, float(tm.detach())) for tm in terms]
                g_ec = torch.autograd.grad(terms[0] * sc[0], params, retain_graph=True, allow_unused=True)
                g_mvc = torch.autograd.grad(terms[1] * sc[1], params, retain_graph=True, allow_unused=True)
                g_aux = torch.autograd.grad(terms[2] * sc[2], params, allow_unused=True)
            z = lambda gs, k: [torch.zeros_like(p) if gg is None else gg.float() / k for gg, p in zip(gs, params)]
            g_ec, g_mvc, g_aux = z(g_ec, sc[0]), z(g_mvc, sc[1]), z(g_aux, sc[2])
            dot = sum((a_ * b_).sum() for a_, b_ in zip(g_mvc, g_ec))
            nn2 = sum((b_ * b_).sum() for b_ in g_ec)
            coef = float(dot / nn2) if float(nn2) > 0 else 0.0
            for p, ge, gm, ga in zip(params, g_ec, g_mvc, g_aux):
                p.grad = ge + (gm - coef * ge) + ga
            finite = all(torch.isfinite(p.grad).all() for p in params)
            if finite:
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
            opt.zero_grad(set_to_none=True)
            nonfinite += 0 if finite else 1
            if self.select != 'subset' and finite:
                metric = score()
                self.set_lora(True, train=True)
                if metric < best_metric:
                    best_metric = metric
                    best_state = [p.detach().clone() for p in params]
                    best_t = t + 1
            log.append(
                dict(
                    t=t,
                    n_match=int(r_mvc.numel()),
                    metric=metric,
                    finite=finite,
                    **{f'L_{k}': v for k, v in cur.items()},
                )
            )
            del D, Cc, K, E, L, rr
        if a_iters and nonfinite > 0.1 * a_iters:
            raise RuntimeError(f'Self-Geometry: {nonfinite}/{a_iters} steps non-finite')
        self.set_lora(True, train=False)
        if self.select == 'subset':
            with torch.no_grad():
                ids = [vstar] + [b[a_iters % len(b)] for b in active]
                D, _, K, E = fwd(X01[ids], False)
                rr = residuals(D, K, E, pairs_for(ids))
                okf = [x[2] & torch.isfinite(x[0]) & torch.isfinite(x[1]) for x in rr]
                m_fin = math.sqrt(
                    float(torch.cat([x[0][k] for x, k in zip(rr, okf)]).mean())
                    * float(torch.cat([x[1][k] for x, k in zip(rr, okf)]).mean())
                )
        else:
            m_fin = float('inf')
        if a_iters and best_state is None and m_fin == float('inf'):
            raise RuntimeError('Self-Geometry: no finite checkpoint score')
        if m_fin < best_metric or best_state is None:
            best_metric, best_t = m_fin, a_iters
        elif best_state is not None:
            with torch.no_grad():
                for p, b in zip(params, best_state):
                    p.copy_(b)
        for p in params:
            p.requires_grad_(False)
        return dict(
            nonfinite_steps=nonfinite,
            match_seconds=round(t_match, 1),
            matched_pairs=len(M),
            target_view=vstar,
            active_bins=len(active),
            selected_iter=best_t,
            lora_modules=len(self.loras),
            lora_params=self.n_params,
            select=self.select,
            filter=self.filter,
            lr=self.lr,
            bins=nb,
            matches_raw=n_raw,
            matches_kept=n_kept,
            delta_mvc=d_mvc,
            delta_ec=d_ec,
            delta_pc=d_pc,
            pc_off=pc_off,
            metric_first=log[0]['metric'] if log else None,
            metric_selected=best_metric,
            L_first=log[0] if log else None,
            L_last=log[-1] if log else None,
        )

    def on(self):
        self.set_lora(True, train=False)

    def off(self):
        self.set_lora(False)

    def trained_norm(self):
        return float(sum(float(lo.B.detach().float().square().sum()) for lo in self.loras)) ** 0.5

    def expects_training(self):
        return self.iters > 0
