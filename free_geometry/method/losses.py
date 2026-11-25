"""Loss terms of Free Geometry and the learning-rate schedule. Ground truth is never read.

All terms compare relative quantities between a student and the consensus restricted to the student's views, so the two need
no alignment: relative poses (:func:`relative_pose_loss`), relations between camera centres (:func:`relational_centre_loss`,
:func:`centre_depth_coupling`) and log-depth up to one shift (:func:`log_depth_loss`).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def lr_at_step(step: int, steps: int, peak: float) -> float:
    """Linear warm-up over 20% of the steps (at least one), then cosine decay to 1e-3 of the peak."""
    w = max(1, round(0.2 * steps))
    return (
        peak * step / w
        if step <= w
        else peak * (1e-3 + (1 - 1e-3) * 0.5 * (1 + math.cos(math.pi * (step - w) / (steps - w))))
    )


def relative_pose_loss(R, t, Rs, ts):
    """Chordal relative-rotation distance and translation-direction term, each the mean over all view pairs i < j.

    R, t: student world-to-camera rotations (S,3,3) and translations (S,3); Rs, ts: the consensus for the same views.
    The direction term is sign-free like the benchmark's translation error, min(angle, 180 - angle): a smoothed |sin| of
    the angle between the two relative directions, linear in the angle like the chordal rotation term.
    Returns (rotation term, direction term, median rotation error in degrees, median direction error in degrees).
    """
    n = len(R)
    i, j = torch.triu_indices(n, n, 1, device=R.device)

    def rel(R, t):
        Rij = R[j] @ R[i].transpose(1, 2)
        tij = t[j] - (Rij @ t[i][..., None])[..., 0]
        return Rij, tij / tij.norm(dim=1, keepdim=True).clamp_min(1e-9)

    a, b = rel(R, t)
    c, d = rel(Rs, ts)
    cos = (b * d).sum(1)
    rot = (a - c).flatten(1).norm(dim=1)
    tra = 1 - cos**2
    tra = (tra.clamp_min(0) + 1e-6).sqrt() - 1e-3
    rd, dd = (
        float(torch.rad2deg(2 * torch.asin((rot / (2 * math.sqrt(2))).clamp(max=1))).median()),
        float(torch.rad2deg(torch.acos(cos.abs().clamp(max=1))).median()),
    )
    return rot.mean(), tra.mean(), rd, dd


def relational_centre_loss(cs, ct, delta: float = 0.2):
    """Relations between camera centres, student ``cs`` (S,3) against consensus ``ct`` (S,3): Huber (delta) on the pairwise
    distances normalized by their mean, plus Huber on the cosines of the angles at each centre between two others (this
    angle term needs at least three views)."""

    def hub(a, b):
        r = (a.float() - b.float()).abs()
        return torch.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta)).mean()

    ct = ct.detach().float()
    cs = cs.float()
    S = cs.shape[0]
    i, j = torch.triu_indices(S, S, 1, device=cs.device)
    ds = (cs[i] - cs[j]).norm(dim=-1).clamp_min(1e-6)
    dt = (ct[i] - ct[j]).norm(dim=-1).clamp_min(1e-6)
    dloss = hub(ds / ds.mean(), dt / dt.mean())

    def cosines(c):
        v = F.normalize(c[None, :, :] - c[:, None, :], dim=-1, eps=1e-8)
        return torch.einsum('kad,kbd->kab', v, v)

    k, x, y = torch.meshgrid(*(torch.arange(S, device=cs.device),) * 3, indexing='ij')
    m = (x < y) & (x != k) & (y != k)
    if not m.any():  # two views: no angle between centres
        return dloss
    return dloss + hub(cosines(cs)[m], cosines(ct)[m])


def centre_depth_coupling(cs, ds, ct, dt, valid):
    """(log RMS spread of the centres - log mean depth over the consensus' valid pixels), student against consensus, squared:
    keeps the depth scale and the camera spread together."""

    def stat(c, d):
        spr = (c - c.mean(0, keepdim=True)).norm(dim=-1).pow(2).mean().sqrt()
        m = torch.isfinite(d) & (d > 0) & valid
        return torch.log(spr.clamp_min(1e-6)) - torch.log(d[m].mean().clamp_min(1e-6))

    return (stat(cs, ds) - stat(ct.detach(), dt.detach())) ** 2


def log_depth_loss(pred, target):
    """mean |log d - log d* - shift| over the pixels with a valid target depth, with one shift (the mean residual) for the
    whole input: one global scale is free, the per-frame scale and the shape are not."""
    assert pred.shape == target.shape, (pred.shape, target.shape)
    m = (target > 0) & torch.isfinite(target)
    r = torch.log(pred.clamp_min(1e-6))[m] - torch.log(target[m])
    return (r - r.mean()).abs().mean()


def pop_gradients(params) -> list:
    """The current gradients (aligned with params, None where absent); the parameters' .grad is cleared."""
    g = [p.grad for p in params]
    for p in params:
        p.grad = None
    return g
