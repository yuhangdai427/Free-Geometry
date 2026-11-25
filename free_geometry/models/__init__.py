"""One adapter per model behind one interface (base.ModelAdapter)."""

from __future__ import annotations

from .base import ModelAdapter


def adapter_class(name: str) -> type:
    """The adapter class of a model name (imported lazily: each model needs only its own third-party package)."""
    if name == 'vggt':
        from .vggt import VGGTAdapter as cls
    elif name == 'da3':
        from .da3 import DA3Adapter as cls
    elif name == 'vggt_omega':
        from .vggt_omega import VGGTOmegaAdapter as cls
    elif name == 'pi3':
        from .pi3 import Pi3Adapter as cls
    elif name == 'dvlt':
        from .dvlt import DVLTAdapter as cls
    else:
        raise KeyError(f'unknown model {name!r}')
    return cls


__all__ = ['ModelAdapter', 'adapter_class']
