"""Free Geometry: per-scene test-time adaptation.

For one scene: build the consensus with the frozen model (method.consensus), then train the trainable parameters for
``optim.steps`` AdamW steps on partial-view students fitted to the consensus (pose, relational and depth losses, each term's
gradient normalized to unit norm, the sum clipped at 1; students closer than ``students.skip_below_deg`` are skipped),
predict all views with the adapted model, and restore the released parameters.
"""

from __future__ import annotations

import json
import time
from typing import Optional

import torch
from dvlt.common.constants import DataField

from ..config import FreeGeometryConfig
from . import consensus as consensus_lib
from .losses import (
    centre_depth_coupling,
    log_depth_loss,
    lr_at_step,
    pop_gradients,
    relational_centre_loss,
    relative_pose_loss,
)
from .parameters import select_trainable
from .students import sample_student_views, step_generator

LOSS_SCALE = 1024.0
TERM_ORDER = ('pose', 'relational', 'depth', 'translation')  # order in which the normalized term gradients are added
LOSS_TERMS = ('pose', 'relational', 'depth')  # the terms that ``loss.terms`` can select


def _check_loss_config(loss_cfg) -> set:
    """Validate ``loss.terms`` and ``loss.term_weights``; return the set of dropped terms."""
    unknown = set(loss_cfg.terms) - set(LOSS_TERMS)
    if unknown:
        raise ValueError(f'unknown loss term(s) {sorted(unknown)}; choose from {list(LOSS_TERMS)}')
    unknown = set(loss_cfg.term_weights) - set(TERM_ORDER)
    if unknown:
        raise ValueError(f'unknown term_weights key(s) {sorted(unknown)}; choose from {list(TERM_ORDER)}')
    dropped = set(LOSS_TERMS) - set(loss_cfg.terms)
    if len(dropped) == len(LOSS_TERMS):
        raise ValueError('loss.terms must keep at least one loss term')
    return dropped


def _fp32():
    """Context in which autocast is off (the losses are computed in float32)."""
    return torch.autocast('cuda', enabled=False)


def adapt_and_predict(
    adapter, batch: dict, accelerator, cfg: FreeGeometryConfig, log_path: Optional[str] = None
) -> dict:
    """Adapt ``adapter``'s model to the scene in ``batch``, predict it, restore the released parameters; return the prediction."""
    students_cfg, loss_cfg, optim_cfg = cfg.students, cfg.loss, cfg.optim
    if optim_cfg.trainable == 'all' and cfg.memory.fp16_frozen_weights:
        raise ValueError('trainable=all trains the backbone: memory.fp16_frozen_weights must be off')
    dropped = _check_loss_config(loss_cfg)
    net = adapter.network
    t0 = time.monotonic()
    cudnn_benchmark = torch.backends.cudnn.benchmark
    was_training = net.training
    requires_grad = {id(p): p.requires_grad for p in net.parameters()}
    params, hooks, original = [], [], []
    try:
        torch.backends.cudnn.benchmark = False  # no cudnn autotuning during the adaptation
        adapter.prepare_adaptation(cfg.memory)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _, cams, _, target_depth, _ = consensus_lib.build_consensus(adapter, batch, accelerator, cfg.consensus)
        torch.cuda.synchronize()
        t_consensus = time.monotonic() - t0
        images = batch[DataField.IMAGES]
        dev = images.device
        cons_cams = torch.tensor(cams, dtype=torch.float32, device=dev)
        cons_depth = torch.tensor(target_depth, dtype=torch.float32, device=dev)
        cons_depth_valid = (cons_depth > 0) & torch.isfinite(cons_depth)
        cons_centres = -(cons_cams[:, :, :3].transpose(1, 2) @ cons_cams[:, :, 3:])[..., 0]
        weights = dict(loss_cfg.term_weights)
        params, hooks = select_trainable(adapter, optim_cfg)
        offload = 'cpu' if optim_cfg.trainable == 'all' else None
        original = [p.detach().to(offload or p.device, copy=True) for p in params]
        train_ids = {id(p) for p in params}
        for p in net.parameters():
            p.requires_grad_(id(p) in train_ids)
        peak, steps = float(optim_cfg.lr), int(optim_cfg.steps)
        torch.manual_seed(7)
        opt = torch.optim.AdamW(params, lr=peak, betas=(0.9, 0.999), weight_decay=0.05, foreach=False)
        net.train(adapter.train_mode)
        trace = []
        sizes, per_step = list(students_cfg.views), int(students_cfg.per_step)

        def backward_terms(terms, into):
            """Back-propagate each (name, loss) on its own and add its gradient into ``into[name]``."""
            for i, (name, loss) in enumerate(terms):
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite {name} loss')
                (loss * LOSS_SCALE).backward(retain_graph=i < len(terms) - 1)
                grads = pop_gradients(params)
                acc = into.get(name)
                into[name] = (
                    grads
                    if acc is None
                    else [a if b is None else (b if a is None else a.add_(b)) for a, b in zip(acc, grads)]
                )
                del grads

        with torch.enable_grad():
            for step in range(1, steps + 1):
                opt.zero_grad(set_to_none=True)
                term_grads = {}
                n_skipped = 0
                gen = step_generator(step, cfg.seed)
                n_views = images.shape[1]
                sum_pose = sum_rel = sum_depth = 0.0
                rot_err_med = dir_err_med = 0.0
                for k in range(per_step):
                    views = sample_student_views(gen, n_views, sizes[k % len(sizes)], students_cfg.keep_reference_view)
                    loss_dir = None
                    rot, trans, depth = adapter.forward_cameras_depth(images[:, views])
                    with _fp32():
                        target_cams = cons_cams[views]
                        rot_term, dir_term, rot_err, dir_err = relative_pose_loss(
                            rot.float(), trans.float(), target_cams[:, :, :3], target_cams[:, :, 3]
                        )
                        centres = -(rot.float().transpose(1, 2) @ trans.float()[..., None])[..., 0]
                        loss_pose = (rot_term + dir_term) / per_step
                        loss_depth = log_depth_loss(depth.float(), cons_depth[views]) / per_step
                        if (
                            loss_cfg.split_pose
                        ):  # rotation -> 'pose', translation direction -> 'translation', normalized separately
                            loss_pose, loss_dir = rot_term / per_step, dir_term / per_step
                        loss_rel = (
                            1.5 * relational_centre_loss(centres, cons_centres[views])
                            + centre_depth_coupling(
                                centres, depth.float(), cons_centres[views], cons_depth[views], cons_depth_valid[views]
                            )
                        ) / per_step
                    rot_err_med, dir_err_med = rot_err_med + rot_err / per_step, dir_err_med + dir_err / per_step
                    terms = [('pose', loss_pose), ('relational', loss_rel), ('depth', loss_depth)]
                    if loss_dir is not None:
                        terms.append(('translation', loss_dir))
                    terms = [(name, loss) for name, loss in terms if name not in dropped]
                    if (
                        students_cfg.skip_below_deg > 0 and rot_err + dir_err < students_cfg.skip_below_deg
                    ):  # nothing to learn
                        n_skipped += 1
                        terms = []
                    if terms:
                        backward_terms(terms, term_grads)
                    sum_pose, sum_rel, sum_depth = (
                        sum_pose + float(loss_pose),
                        sum_rel + float(loss_rel),
                        sum_depth + float(loss_depth),
                    )
                    del rot, trans, depth, centres, loss_pose, loss_rel, loss_depth
                parts = [(name, term_grads[name]) for name in TERM_ORDER if name in term_grads]
                norms = {
                    name: float(torch.sqrt(sum(x.double().square().sum() for x in g if x is not None)))
                    for name, g in parts
                }
                for i, p in enumerate(params):
                    gs = [
                        g[i] * (weights.get(name, 1.0) / (norms[name] + 1e-30)) for name, g in parts if g[i] is not None
                    ]
                    p.grad = sum(gs[1:], gs[0]) if gs else None
                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                for group in opt.param_groups:
                    group['lr'] = lr_at_step(step, steps, peak)
                opt.step()
                trace.append(
                    dict(
                        step=step,
                        pose=sum_pose,
                        relational=sum_rel,
                        depth=sum_depth,
                        rot_med_deg=rot_err_med,
                        dir_med_deg=dir_err_med,
                        grad_norm=float(grad_norm),
                        skipped=n_skipped,
                        **{f'gn_{name}': v / LOSS_SCALE for name, v in norms.items()},
                    )
                )
                del parts
        opt.zero_grad(set_to_none=True)
        del opt
        net.train(was_training)
        if cfg.save_params:
            torch.save([p.detach().cpu().clone() for p in params], cfg.save_params)
        with torch.no_grad():
            out = adapter.final_predict(batch, accelerator)
    finally:
        torch.backends.cudnn.benchmark = cudnn_benchmark
        with torch.no_grad():
            for p, o in zip(params, original):
                p.copy_(o)
        for p in net.parameters():
            p.requires_grad_(requires_grad[id(p)])
        for h in hooks:
            h.remove()
        net.train(was_training)
        torch.cuda.empty_cache()
    if log_path:
        with open(log_path, 'a') as f:
            f.write(
                json.dumps(
                    dict(
                        n=int(images.shape[1]),
                        lr=peak,
                        steps=steps,
                        seconds=round(time.monotonic() - t0, 1),
                        seconds_consensus=round(t_consensus, 1),
                        trainable=optim_cfg.trainable,
                        n_params=sum(p.numel() for p in params),
                        consensus=cfg.consensus.members,
                        include_base_pass=cfg.consensus.include_base_pass,
                        seed=cfg.seed,
                        peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 1),
                        trace=trace,
                    )
                )
                + '\n'
            )
    return out
