"""The consensus target: passes of the frozen model on reorderings and near-full subsets of the views, aligned to the
benchmark-order pass by a similarity (rotation from the cameras, scale from the camera centres or, as a fallback, from the
depth) and fused per frame (chordal-mean rotation with one outlier pass, median centre, intrinsics, depth, confidence).
Computed once per scene and kept fixed.
"""

from __future__ import annotations


import numpy as np
import torch
from dvlt.common.constants import DataField, PredictionField
from dvlt.common.geometry import depth_to_world_coords_points
from dvlt.struct.util import extri_intri_to_cameras


# ----------------------------------------------------------------------------- geometry helpers (numpy, float64)
def cam_to_world(E):
    """world-to-camera [R|t] (n, 3, 4) -> camera-to-world rotation (n, 3, 3) and centre (n, 3)."""
    R, t = E[:, :3, :3], E[:, :3, 3]
    Rc = np.transpose(R, (0, 2, 1))
    return Rc, -np.einsum('nij,nj->ni', Rc, t)


def world_to_cam(Rc, C):
    """camera-to-world rotation (n, 3, 3) and centre (n, 3) -> world-to-camera [R|t] (n, 3, 4)."""
    R = np.transpose(Rc, (0, 2, 1))
    return np.concatenate([R, -np.einsum('nij,nj->ni', R, C)[..., None]], -1)


def project_so3(M):
    """Closest rotation to M (SVD, determinant +1)."""
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def geodesic_deg(A, B):
    """Geodesic angle in degrees between the rotations A[i] and B[i] (both (n, 3, 3))."""
    c = (np.trace(np.transpose(A, (0, 2, 1)) @ B, axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def similarity(base_Rc, base_C, Rc, C):
    """(s, Q, tau) with base ~ s Q member + tau on the shared frames (all inputs already restricted to them)."""
    Q = project_so3(np.einsum('nij,nkj->ik', base_Rc, Rc))
    mb, mm = base_C.mean(0), C.mean(0)
    a, b = base_C - mb, (C - mm) @ Q.T
    s = float((a * b).sum() / max((b * b).sum(), 1e-12))
    return s, Q, mb - s * (Q @ mm)


# ----------------------------------------------------------------------------- alignment and fusion
def align_by_cameras(member: dict, base: dict) -> dict:
    """Member predictions in the base frame, scale from the camera centres. member/base: dict(frames, E, K, depth, conf)."""
    pos = {f: k for k, f in enumerate(base['frames'])}
    idx = [pos[f] for f in member['frames']]
    bRc, bC = cam_to_world(base['E'][idx])
    Rc, C = cam_to_world(member['E'])
    s, Q, tau = similarity(bRc, bC, Rc, C)
    return dict(
        frames=member['frames'],
        Rc=np.einsum('ij,njk->nik', Q, Rc),
        C=s * C @ Q.T + tau,
        K=member['K'],
        depth=s * member['depth'],
        conf=member['conf'],
        scale=s,
    )


def align_by_depth(member: dict, base: dict) -> dict:
    """As :func:`align_by_cameras`, scale = median over the shared frames of each frame's median base / member depth ratio
    (frames with more than 100 valid pixels in both; NaN if there is none)."""
    pos = {f: k for k, f in enumerate(base['frames'])}
    idx = [pos[f] for f in member['frames']]
    bRc, bC = cam_to_world(base['E'][idx])
    Rc, C = cam_to_world(member['E'])
    _, Q, _ = similarity(bRc, bC, Rc, C)
    r = []
    for j, f in enumerate(member['frames']):
        bd, md = base['depth'][pos[f]], member['depth'][j]
        v = np.isfinite(bd) & np.isfinite(md) & (bd > 0) & (md > 0)
        if v.sum() > 100:
            r.append(np.median(bd[v] / md[v]))
    s = float(np.median(r)) if r else float('nan')
    tau = bC.mean(0) - s * (Q @ C.mean(0))
    return dict(
        frames=member['frames'],
        Rc=np.einsum('ij,njk->nik', Q, Rc),
        C=s * C @ Q.T + tau,
        K=member['K'],
        depth=s * member['depth'],
        conf=member['conf'],
        scale=s,
    )


def align_member(member: dict, base: dict) -> dict:
    """Camera-based scale unless it is <= 0 or more than 1.5x away from the depth-based one; then the depth-based scale.
    Without a depth-based scale (no frame with enough valid depth) the camera-based scale is used if it is positive."""
    a = align_by_cameras(member, base)
    d = align_by_depth(member, base)
    if not np.isfinite(d['scale']):
        if np.isfinite(a['scale']) and a['scale'] > 0:
            return a
        raise ValueError(f'consensus member {member["frames"][:3]}...: no valid scale from the cameras or the depth')
    return a if a['scale'] > 0 and abs(np.log(a['scale'] / d['scale'])) <= np.log(1.5) else d


def fuse_members(aligned: list, n: int):
    """Per frame over the members that contain it (aligned to the base frame) -> (E (n,3,4), K, depth, conf, info)."""
    H, W = aligned[0]['depth'].shape[1:]
    Rc, C, K = np.zeros((n, 3, 3)), np.zeros((n, 3)), np.zeros((n, 3, 3))
    depth, conf, used, dropped = np.zeros((n, H, W), np.float32), np.zeros((n, H, W), np.float32), np.zeros(n, int), 0
    for f in range(n):
        rows = [(a, a['frames'].index(f)) for a in aligned if f in a['frames']]
        R = np.stack([a['Rc'][k] for a, k in rows])
        mean = project_so3(R.sum(0))
        d = geodesic_deg(np.repeat(mean[None], len(R), 0), R)
        keep = d <= max(2.0, 3 * float(np.median(d)))
        dropped += int((~keep).sum())
        rows = [r for r, ok in zip(rows, keep) if ok]
        R = R[keep]
        Rc[f] = project_so3(R.sum(0))
        C[f] = np.median(np.stack([a['C'][k] for a, k in rows]), 0)
        K[f] = np.median(np.stack([a['K'][k] for a, k in rows]), 0)
        depth[f] = np.median(np.stack([a['depth'][k] for a, k in rows]), 0)
        conf[f] = np.median(np.stack([a['conf'][k] for a, k in rows]), 0)
        used[f] = len(rows)
    return (
        world_to_cam(Rc, C).astype(np.float32),
        K.astype(np.float32),
        depth,
        conf,
        dict(members_per_frame=used.tolist(), dropped_rotations=dropped),
    )


# ----------------------------------------------------------------------------- members
def windows(n: int, size: int, stride: int) -> list:
    """Windows of ``size`` consecutive views (wrapping around n), one starting every ``stride`` views."""
    return [[(s + j) % n for j in range(size)] for s in range(0, n, stride)]


def member_view_lists(n: int, spec: str) -> list:
    """View lists (first = reference) of the consensus members besides the base pass. spec: ';'-separated tokens:
      refsK    all n views, view round(i n / K) first, i = 1..K-1 (K reference orders including the base pass)
      winL:S   contiguous windows of L views (benchmark order, wrapping), a start every S views
      randL:C  C random subsets of L views in random order (random reference), fixed seed
      coverL:C C subsets of L views from repeated random partitions of all n views (every view is covered)
      permC    C random orders of all n views, fixed seed
    ''        no members (the target is the base pass alone)."""
    out = []
    rng = np.random.default_rng(1234)
    for tok in [t.strip() for t in spec.split(';') if t.strip()]:
        if tok.startswith('refs'):
            K = int(tok[4:])
            for r in sorted({round(i * n / K) for i in range(1, K)}):
                if 0 < r < n:
                    out.append([r] + [j for j in range(n) if j != r])
        elif tok.startswith('win'):
            L, S = (int(x) for x in tok[3:].split(':'))
            for w in windows(n, L, S):
                if len(set(w)) == len(w):
                    out.append(w)
        elif tok.startswith('cover'):
            L, C = (int(x) for x in tok[5:].split(':'))
            if not 0 < L <= n:
                raise ValueError(f'consensus member token {tok!r}: needs 0 < L <= {n} views')
            got = 0
            while got < C:
                perm = [int(x) for x in rng.permutation(n)]
                for a in range(0, n - L + 1, L):
                    if got < C:
                        out.append(perm[a : a + L])
                        got += 1
        elif tok.startswith('rand'):
            L, C = (int(x) for x in tok[4:].split(':'))
            for _ in range(C):
                out.append([int(x) for x in rng.permutation(n)[:L]])
        elif tok.startswith('perm'):
            for _ in range(int(tok[4:] or 1)):
                out.append([int(x) for x in np.random.default_rng(4321 + len(out)).permutation(n)])
        else:
            raise ValueError(f'consensus member token {tok!r}')
    return out


def member_pass(adapter, batch: dict, frames: list, accelerator) -> dict:
    """One pass of the frozen wrapper on the batch restricted to ``frames`` (first = reference)."""
    b = dict(batch)
    b[DataField.IMAGES] = batch[DataField.IMAGES][:, frames]
    p = adapter.frozen_predict(b, accelerator)
    cam = p[PredictionField.CAMERAS][0]
    c2w = torch.eye(4, device=cam.camera_to_worlds.device).repeat(len(frames), 1, 1)
    c2w[:, :3, :] = cam.camera_to_worlds.float()
    w2c = torch.linalg.inv(c2w)[:, :3, :].double().cpu().numpy()
    K = cam.get_intrinsics_matrices().double().cpu().numpy().reshape(len(frames), 3, 3)
    depth = p[PredictionField.DEPTHS][0].float().cpu().numpy()
    conf = p[PredictionField.DEPTHS_CONF]
    conf = np.ones_like(depth) if conf is None else conf[0].float().cpu().numpy()
    dt = {
        k: p[k].dtype if torch.is_tensor(p.get(k)) else torch.float32
        for k in (PredictionField.DEPTHS, PredictionField.DEPTHS_CONF, PredictionField.WORLD_POINTS)
    }
    dt['cam'] = cam.camera_to_worlds.dtype  # the evaluators mix our tensors with the wrapper's own dtypes
    return dict(frames=list(frames), E=w2c, K=K, depth=depth, conf=conf, dt=dt)


def build_consensus(adapter, batch: dict, accelerator, cfg=None):
    """(base pass, E w2c (n,3,4), K (n,3,3), depth (n,H,W), conf) of the consensus; ``cfg=None``: the base pass alone.
    cfg: free_geometry.config.ConsensusConfig."""
    n = batch[DataField.IMAGES].shape[1]
    base = member_pass(adapter, batch, list(range(n)), accelerator)
    if cfg is None:
        return base, base['E'], base['K'], base['depth'], base['conf']
    mem = []
    for fr in member_view_lists(n, cfg.members):
        mem.append(member_pass(adapter, batch, fr, accelerator))
    al = ([align_by_cameras(base, base)] if cfg.include_base_pass else []) + [align_member(m, base) for m in mem]
    assert al, 'empty consensus: include_base_pass=False needs members'
    E, K, depth, conf, _ = fuse_members(al, n)
    return base, np.asarray(E), np.asarray(K), np.asarray(depth), np.asarray(conf)


def predict_from_cameras_depth(batch: dict, base: dict, E, K, depth, conf) -> dict:
    """DVLT prediction dict from w2c cameras, intrinsics and depth: world points = depth unprojected with the cameras."""
    n = batch[DataField.IMAGES].shape[1]
    H, W = batch[DataField.IMAGES].shape[-2:]
    dev = batch[DataField.IMAGES].device
    c2w = torch.eye(4, dtype=torch.float32).repeat(n, 1, 1)
    c2w[:, :3, :] = torch.linalg.inv(
        torch.cat(
            [
                torch.tensor(E, dtype=torch.float64),
                torch.tensor([[[0, 0, 0, 1.0]]], dtype=torch.float64).repeat(n, 1, 1),
            ],
            1,
        )
    )[:, :3, :].float()
    c2w = c2w.to(dev)[None]
    Kt = torch.tensor(np.asarray(K), dtype=torch.float32, device=dev)[None]
    d = torch.tensor(np.asarray(depth), dtype=torch.float32, device=dev)[None]
    cf = torch.tensor(np.asarray(conf), dtype=torch.float32, device=dev)[None]
    wp, _, _ = depth_to_world_coords_points(d, c2w, Kt)
    dt = base['dt']
    return {
        PredictionField.CAMERAS: [extri_intri_to_cameras(c2w[0].to(dt['cam']), Kt[0].to(dt['cam']), (H, W))],
        PredictionField.DEPTHS: d.to(dt[PredictionField.DEPTHS]),
        PredictionField.DEPTHS_CONF: cf.to(dt[PredictionField.DEPTHS_CONF]),
        PredictionField.WORLD_POINTS: wp.to(dt[PredictionField.WORLD_POINTS]),
    }


def predict(adapter, batch: dict, accelerator, cfg=None) -> dict:
    """The frozen model (``cfg=None``, its base pass) or the consensus (``cfg``) as a DVLT prediction."""
    assert batch[DataField.IMAGES].shape[0] == 1, 'one sequence per batch'
    base, E, K, depth, conf = build_consensus(adapter, batch, accelerator, cfg)
    return predict_from_cameras_depth(batch, base, E, K, depth, conf)
