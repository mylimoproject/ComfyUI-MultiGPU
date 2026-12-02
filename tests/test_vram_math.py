from torch import nn

from vram_math import model_storage_bytes, param_storage_bytes


def test_plain_linear_matches_the_old_formula():
    layer = nn.Linear(10, 5)
    expected = (layer.weight.numel() + layer.bias.numel()) * layer.weight.element_size()
    assert param_storage_bytes(layer, "weight") == layer.weight.numel() * layer.weight.element_size()
    assert param_storage_bytes(layer, "bias") == layer.bias.numel() * layer.bias.element_size()
    assert model_storage_bytes(layer) == expected


def test_weight_normed_layer_sums_underlying_parameters():
    from torch.nn.utils.parametrizations import weight_norm

    layer = weight_norm(nn.Conv1d(3, 4, 5))
    stored = param_storage_bytes(layer, "weight")
    original = sum(p.numel() * p.element_size() for p in layer.parametrizations["weight"].parameters())
    assert stored == original
    assert stored > 0


def test_none_bias_is_zero():
    layer = nn.Linear(10, 5, bias=False)
    assert param_storage_bytes(layer, "bias") == 0


def test_sequential_counts_every_module():
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    expected = sum(
        (m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)) * m.weight.element_size()
        for m in model if isinstance(m, nn.Linear)
    )
    assert model_storage_bytes(model) == expected
