"""On-device storage accounting for model patchers.

``torch.nn.utils.parametrize`` replaces a parameter with a computed property:
``weight_norm`` stores ``original0`` (magnitude) and ``original1`` (direction)
inside ``mod.parametrizations["weight"]`` and synthesizes ``mod.weight`` on
access. Summing the underlying parameters is the only correct storage answer
and avoids the ``ParametrizationList`` AttributeError from upstream #196
(AceStep's audio VAE uses weight-normed Conv1d blocks).
"""

import torch


def param_storage_bytes(mod, name):
    """Return the byte cost of ``mod.<name>``, including parametrized storage."""
    parametrizations = getattr(mod, "parametrizations", None)
    if isinstance(parametrizations, torch.nn.ModuleDict) and name in parametrizations:
        return sum(p.numel() * p.element_size() for p in parametrizations[name].parameters())
    value = getattr(mod, name, None)
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    return 0


def model_storage_bytes(model):
    """Return the total weight+bias bytes across every module in ``model``."""
    return sum(
        param_storage_bytes(module, "weight") + param_storage_bytes(module, "bias")
        for _name, module in model.named_modules()
    )
