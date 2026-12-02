import torch

import p2p_registry


def _reset(monkeypatch):
    p2p_registry._libcudart = None
    p2p_registry._probe_warned = False
    p2p_registry._p2p_disabled = False
    p2p_registry.p2p_registry.clear_cache()


def test_same_device_is_true_without_probing(monkeypatch):
    _reset(monkeypatch)

    def fail(*_args, **_kwargs):
        raise AssertionError("the probe must not run for the same device")

    monkeypatch.setattr(p2p_registry, "_get_libcudart", fail)
    assert p2p_registry.p2p_registry.can_access_peer(1, 1) is True


def test_torch_false_never_loads_ctypes(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "can_access_peer", lambda a, b: False, raising=False)

    def fail(*_args, **_kwargs):
        raise AssertionError("ctypes must not be used when torch answers")

    monkeypatch.setattr(p2p_registry, "_get_libcudart", fail)
    assert p2p_registry.p2p_registry.can_access_peer(0, 1) is False


def test_ctypes_fallback_when_torch_api_is_missing(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "can_access_peer", None, raising=False)

    class FakeLib:
        @staticmethod
        def cudaDeviceCanAccessPeer(out, a, b):
            out._obj.value = 1
            return 0

    monkeypatch.setattr(p2p_registry, "_get_libcudart", lambda: FakeLib())
    assert p2p_registry.p2p_registry.can_access_peer(0, 1) is True


def test_every_cdll_failure_is_not_fatal(monkeypatch, caplog):
    _reset(monkeypatch)
    monkeypatch.setattr(p2p_registry.ctypes, "CDLL", lambda _name: (_ for _ in ()).throw(OSError("missing")))
    monkeypatch.setattr(p2p_registry.ctypes.util, "find_library", lambda _name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "can_access_peer", None, raising=False)
    assert p2p_registry.p2p_registry.can_access_peer(0, 1) is False
    assert p2p_registry._libcudart is False


def test_nonzero_cuda_result_is_false(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "can_access_peer", None, raising=False)

    class FakeLib:
        @staticmethod
        def cudaDeviceCanAccessPeer(_out, _a, _b):
            return 35

    monkeypatch.setattr(p2p_registry, "_get_libcudart", lambda: FakeLib())
    assert p2p_registry.p2p_registry.can_access_peer(0, 1) is False


def test_no_cuda_is_false(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert p2p_registry.p2p_registry.can_access_peer(0, 1) is False


def test_cache_prevents_repeat_probes(monkeypatch):
    _reset(monkeypatch)
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "can_access_peer", lambda a, b: calls.append((a, b)) or True, raising=False)
    assert p2p_registry.p2p_registry.can_access_peer(0, 1) is True
    assert p2p_registry.p2p_registry.can_access_peer(0, 1) is True
    assert calls == [(0, 1)]


def test_disable_env_forces_false(monkeypatch):
    _reset(monkeypatch)
    p2p_registry._p2p_disabled = True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "can_access_peer", lambda a, b: True, raising=False)
    assert p2p_registry.p2p_registry.can_access_peer(0, 1) is False


def test_windows_candidates_include_cudart_dll(monkeypatch):
    _reset(monkeypatch)
    monkeypatch.setattr(p2p_registry.platform, "system", lambda: "Windows")
    monkeypatch.setattr(p2p_registry.ctypes.util, "find_library", lambda _name: None)
    candidates = p2p_registry._cudart_candidates()
    assert "cudart64_13.dll" in candidates
    assert "libcudart.so" not in candidates
