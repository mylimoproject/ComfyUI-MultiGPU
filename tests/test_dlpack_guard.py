import os

import dlpack_guard


class Device:
    def __init__(self, type_, index):
        self.type = type_
        self.index = index


class Tensor:
    def __init__(self, device):
        self.device = device
        self.moves = []

    def to(self, target):
        self.moves.append(target)
        return self


class Guard:
    def __init__(self, calls):
        self.calls = calls

    def __call__(self, device, reason=None):
        self.calls.append((device, reason))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_cuda_tensor_uses_its_own_device_and_never_stages(monkeypatch):
    monkeypatch.delenv("MULTIGPU_DLPACK_CPU_STAGING", raising=False)
    seen = []
    guards = []
    tensor = Tensor(Device("cuda", 1))

    def wrap(*args, **kwargs):
        seen.append((args, kwargs))
        return "result"

    wrapped = dlpack_guard.build_wrap(wrap, Guard(guards), _logger())
    assert wrapped(tensor, "extra") == "result"
    assert guards == [(tensor.device, "comfy_kitchen._wrap_for_dlpack(device-aligned)")]
    assert seen[0][0][0] is tensor
    assert tensor.moves == []
    assert wrapped._dlpack_staging_count == 0
    assert wrapped._multigpu_dlpack_mode == "device-aligned"


def test_cpu_tensor_passes_through_without_a_guard(monkeypatch):
    monkeypatch.delenv("MULTIGPU_DLPACK_CPU_STAGING", raising=False)
    guards = []
    tensor = Tensor(Device("cpu", None))

    def wrap(*_args, **_kwargs):
        return "cpu-result"

    wrapped = dlpack_guard.build_wrap(wrap, Guard(guards), _logger())
    assert wrapped(tensor) == "cpu-result"
    assert guards == []


def test_backout_stages_and_counts(monkeypatch):
    monkeypatch.setenv("MULTIGPU_DLPACK_CPU_STAGING", "1")
    tensor = Tensor(Device("cuda", 0))
    legacy = []

    def wrap(*_args, **_kwargs):
        return "wrapped"

    def stage(original, value, args, kwargs):
        legacy.append((original, value, args, kwargs))
        return "staged"

    wrapped = dlpack_guard.build_wrap(wrap, Guard([]), _logger(), legacy_staging=stage)
    assert wrapped(tensor) == "staged"
    assert len(legacy) == 1 and legacy[0][1] is tensor
    assert wrapped._dlpack_staging_count == 1
    assert wrapped._multigpu_dlpack_mode == "cpu-staging"


def test_install_is_idempotent_and_missing_wrap_is_false():
    module = type("Module", (), {})()
    module._wrap_for_dlpack = lambda *_a, **_k: "ok"
    assert dlpack_guard.install(module, Guard([]), _logger()) is True
    first = module._wrap_for_dlpack
    assert dlpack_guard.install(module, Guard([]), _logger()) is True
    assert module._wrap_for_dlpack is first

    empty = type("Module", (), {})()
    assert dlpack_guard.install(empty, Guard([]), _logger()) is False


def test_no_staging_verbatim_in_init_default():
    path = os.environ.get("MGPU_INIT_PATH")
    if not path:
        path = os.path.join(os.path.dirname(__file__), "..", "__init__.py")
    source = open(path, encoding="utf-8").read()
    assert source.count('tensor.to("cpu").to(exec_device)') == 1
    assert "_legacy_dlpack_staging" in source
    assert "device-aligned" in source


def _logger():
    class Logger:
        def info(self, *_args, **_kwargs):
            pass

        def warning(self, *_args, **_kwargs):
            pass

        def debug(self, *_args, **_kwargs):
            pass

    return Logger()
