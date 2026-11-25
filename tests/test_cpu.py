"""CPU self-test (no GPU, no weights, no data): configurations, run planning, and one full adaptation of a toy model.

PYTHONPATH=.:third_party/dvlt/src python tests/test_cpu.py
"""

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

for fn in (
    'synchronize',
    'reset_peak_memory_stats',
    'empty_cache',
):  # the adaptation calls these for timing / memory only
    setattr(torch.cuda, fn, lambda *a, **k: None)
torch.cuda.max_memory_allocated = lambda *a, **k: 0

from dvlt.common.constants import DataField, PredictionField  # noqa: E402
from dvlt.struct.util import extri_intri_to_cameras  # noqa: E402

from free_geometry.benchmark import runner  # noqa: E402
from free_geometry.config import BASELINES, MODELS, baseline_config, free_geometry_config  # noqa: E402
from free_geometry.method.adaptation import adapt_and_predict  # noqa: E402
from free_geometry.method.consensus import align_member, member_view_lists  # noqa: E402
from free_geometry.method.losses import relational_centre_loss  # noqa: E402
from free_geometry.models.base import ModelAdapter  # noqa: E402


def test_configs():
    for m in MODELS:
        cfg = free_geometry_config(m)
        assert cfg.students.views == (16,) and cfg.optim.steps == 20 and cfg.optim.lr == 3e-4
        assert len(member_view_lists(32, cfg.consensus.members)) == 15, m  # 16 passes with the base pass
    assert free_geometry_config('dvlt').loss.split_pose and free_geometry_config('pi3').consensus.members.startswith(
        'rand30:1'
    )
    for b in BASELINES:
        for m in ('vggt', 'da3'):
            baseline_config(b, m)
    runs = runner.plan(MODELS, ['frozen', 'free_geometry'] + list(BASELINES), ['eth3d'], [0])
    assert len(runs) == 5 + 5 * 13 + 3 * 2 * 13, len(runs)
    ablation = runner.plan(['vggt'], ['free_geometry'], ['eth3d'], [0], [0], {'optim': {'steps': 2}})[0].name
    assert ablation.startswith('free_geometry_vggt_eth3d_seed0_scene0_set-'), ablation  # never the main run's name


def axis_angle(v):
    th = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = v / th
    K = torch.zeros(*v.shape[:-1], 3, 3)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = (
        -k[..., 2],
        k[..., 1],
        k[..., 2],
        -k[..., 0],
        -k[..., 1],
        k[..., 0],
    )
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3) + s * K + (1 - c) * K @ K


class ToyNet(torch.nn.Module):
    """Per-view cameras and depth that depend on which other views are in the input (like a multi-view model)."""

    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.ModuleDict(
            dict(
                enc=torch.nn.Linear(3, 16),
                norm1=torch.nn.LayerNorm(16),
                mix=torch.nn.Linear(16, 16),
                norm2=torch.nn.LayerNorm(16),
            )
        )
        self.normh = torch.nn.LayerNorm(16)
        self.cam = torch.nn.Linear(32, 6)
        self.dep = torch.nn.Linear(16, 1)

    def forward(self, images):
        b = self.backbone
        pix = images[0].permute(0, 2, 3, 1)
        h = b['norm1'](b['enc'](pix))
        ctx = torch.tanh(4 * h).mean(dim=(0, 1, 2)) * 8
        h = b['norm2'](torch.nn.functional.gelu(b['mix'](h + ctx)))
        g = self.normh(h.mean(dim=(1, 2)))
        cam = self.cam(torch.cat([g, ctx.expand_as(g)], -1))
        return axis_angle(cam[:, :3] * 0.6), cam[:, 3:] * 2, torch.nn.functional.softplus(self.dep(h))[..., 0] + 0.5


class ToyWrapper:
    def __init__(self):
        torch.manual_seed(3)
        self.model = ToyNet()

    def wrapped_predict(self, batch, accelerator):
        with torch.no_grad():
            R, t, d = self.model(batch[DataField.IMAGES])
        n, (H, W) = R.shape[0], d.shape[-2:]
        w2c = torch.eye(4).repeat(n, 1, 1)
        w2c[:, :3, :3], w2c[:, :3, 3] = R, t
        K = torch.tensor([[20.0, 0, W / 2], [0, 20.0, H / 2], [0, 0, 1]]).repeat(n, 1, 1)
        return {
            PredictionField.CAMERAS: [extri_intri_to_cameras(torch.linalg.inv(w2c), K, (H, W))],
            PredictionField.DEPTHS: d[None],
            PredictionField.DEPTHS_CONF: torch.ones_like(d)[None],
            PredictionField.WORLD_POINTS: torch.zeros(1, n, H, W, 3),
        }


class ToyAdapter(ModelAdapter):
    name = 'toy'

    def forward_cameras_depth(self, images):
        return self.network(images)


def test_toy_adaptation():
    wrapper = ToyWrapper()
    before = [p.detach().clone() for p in wrapper.model.parameters()]
    batch = {DataField.IMAGES: torch.rand(1, 32, 3, 12, 16, generator=torch.Generator().manual_seed(11))}
    frozen = wrapper.wrapped_predict(batch, None)[PredictionField.DEPTHS]
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, 'trace.jsonl')
        out = adapt_and_predict(ToyAdapter(wrapper), batch, None, free_geometry_config('vggt'), log_path=log)
        with open(log) as f:
            trace = json.loads(f.read().splitlines()[-1])['trace']
    assert out[PredictionField.DEPTHS].shape == (1, 32, 12, 16)
    assert all(
        torch.equal(a, b) for a, b in zip(before, wrapper.model.parameters())
    ), 'released parameters not restored'
    assert len(trace) == 20 and any(t['skipped'] < 2 for t in trace), 'no step trained'
    assert not torch.equal(out[PredictionField.DEPTHS], frozen), 'the adapted prediction equals the frozen one'


def test_edge_cases():
    """Two-view students, a member without valid depth, and invalid settings."""
    gen = torch.Generator().manual_seed(0)
    cs, ct = torch.randn(2, 3, generator=gen), torch.randn(2, 3, generator=gen)
    assert torch.isfinite(relational_centre_loss(cs, ct)), 'two views'
    base = dict(
        frames=list(range(4)),
        E=np.tile(np.eye(3, 4), (4, 1, 1)),
        K=np.tile(np.eye(3), (4, 1, 1)),
        depth=np.ones((4, 8, 8), np.float32),
        conf=np.ones((4, 8, 8), np.float32),
    )
    base['E'][:, :, 3] = np.arange(12.0).reshape(4, 3)
    member = dict(
        base,
        frames=[1, 2, 3],
        E=base['E'][1:],
        K=base['K'][1:],
        depth=np.zeros((3, 8, 8), np.float32),
        conf=base['conf'][1:],
    )
    assert np.isclose(align_member(member, base)['scale'], 1.0), 'camera scale when no depth is valid'
    for spec in ('cover40:1', 'bogus3'):
        try:
            member_view_lists(32, spec)
        except ValueError:
            continue
        raise AssertionError(f'{spec} accepted')


if __name__ == '__main__':
    test_configs()
    test_toy_adaptation()
    test_edge_cases()
    print('CPU self-test passed')
