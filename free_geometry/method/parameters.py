"""Which parameters are trained."""

from __future__ import annotations

import math

import torch


def normalization_parameters(net: torch.nn.Module) -> list:
    """Weights and biases of every normalization layer of ``net`` (any module whose class name contains 'Norm'), in the
    order of ``net.parameters()``. This includes the norms of the patch encoder and of the prediction heads."""
    norm = {id(p) for mod in net.modules() if 'Norm' in type(mod).__name__ for p in mod.parameters(recurse=False)}
    return [p for p in net.parameters() if id(p) in norm]


def attach_lora(root: torch.nn.Module, rank: int) -> tuple[list, list]:
    """LoRA ablation: a rank-r update B A on every nn.Linear under ``root``, as forward hooks (out + x A^T B^T); A
    Kaiming-uniform, B zero (the adapter starts as the identity), fp32 parameters. Returns (parameters, hook handles)."""
    params, handles = [], []
    for mod in root.modules():
        if isinstance(mod, torch.nn.Linear):
            A = torch.nn.Parameter(torch.empty(rank, mod.in_features, device=mod.weight.device, dtype=torch.float32))
            torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
            B = torch.nn.Parameter(torch.zeros(mod.out_features, rank, device=mod.weight.device, dtype=torch.float32))

            def hook(m_, inp, out, A=A, B=B):
                return out + (inp[0].to(out.dtype) @ A.to(out.dtype).t() @ B.to(out.dtype).t())

            handles.append(mod.register_forward_hook(hook))
            params += [A, B]
    return params, handles


def select_trainable(adapter, cfg) -> tuple[list, list]:
    """(parameters to train, hooks to remove afterwards) for cfg.trainable: 'norm' | 'lora' | 'all' (OptimConfig)."""
    net = adapter.network
    if cfg.trainable == 'norm':
        return normalization_parameters(net), []
    if cfg.trainable == 'lora':
        torch.manual_seed(7)
        return attach_lora(adapter.backbone, cfg.lora_rank)
    if cfg.trainable == 'all':
        return list(adapter.backbone.parameters()), []
    raise ValueError(f'trainable={cfg.trainable!r}')
