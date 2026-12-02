"""P2P accessibility registry for multi-GPU DLPack operations.

Caches cudaDeviceCanAccessPeer results per GPU pair to avoid repeated CUDA
runtime API calls. The probe is advisory: a missing CUDA runtime, a Windows
build without ``libcudart.so``, a driver error, or a platform that cannot load
ctypes must never abort the import or a generation. Everything degrades to
"no P2P", which is the correct answer for consumer GeForce pairs.
"""

import ctypes
import ctypes.util
import logging
import os
import platform
from pathlib import Path

import torch

logger = logging.getLogger("MultiGPU")

# None: not tried yet. False: tried and unavailable. Anything else: a loaded CDLL.
_libcudart = None
_probe_warned = False
_p2p_disabled = os.environ.get("MULTIGPU_DISABLE_P2P", "").strip().lower() in {"1", "true", "yes", "on"}


def _cudart_candidates():
    """Return candidate CUDA runtime library names, most likely first.

    Order: the platform loader's own lookup, the runtime shipped inside the
    installed torch wheel, then the conventional names for Linux, Windows and
    macOS. A candidate may be a bare name (loader search path) or an absolute
    path (torch's lib directory).
    """
    candidates = []
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)

    try:
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if platform.system() == "Windows":
            candidates.extend(str(p) for p in sorted(torch_lib.glob("cudart64_*.dll"), reverse=True))
        elif platform.system() == "Darwin":
            candidates.extend(str(p) for p in sorted(torch_lib.glob("libcudart*.dylib"), reverse=True))
        else:
            candidates.extend(str(p) for p in sorted(torch_lib.glob("libcudart.so*"), reverse=True))
    except Exception:
        pass

    if platform.system() == "Windows":
        candidates.extend(["cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll"])
    elif platform.system() == "Darwin":
        candidates.extend(["libcudart.dylib"])
    else:
        candidates.extend(["libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"])

    seen = set()
    return [c for c in candidates if not (c in seen or seen.add(c))]


def _get_libcudart():
    """Load and cache the CUDA runtime, or return None when it cannot be loaded."""
    global _libcudart
    if _libcudart is not None:
        return _libcudart or None
    for candidate in _cudart_candidates():
        try:
            lib = ctypes.CDLL(candidate)
            getattr(lib, "cudaDeviceCanAccessPeer")
            _libcudart = lib
            logger.debug("[MultiGPU P2P] loaded CUDA runtime from %s", candidate)
            return lib
        except Exception:
            continue
    _libcudart = False
    return None


def _warn_once(message):
    global _probe_warned
    if not _probe_warned:
        _probe_warned = True
        logger.warning("[MultiGPU P2P] %s; assuming no P2P", message)


class MultiGPUP2PRegistry:
    """Cached registry for CUDA peer-to-peer accessibility between GPU pairs.

    ``torch.cuda.can_access_peer`` is preferred when it exists; the ctypes
    ``cudaDeviceCanAccessPeer`` call is a fallback. Results are cached per
    (src, dst) pair for the lifetime of the registry. ``MULTIGPU_DISABLE_P2P=1``
    forces the answer to False without touching the driver (useful on consumer
    cards whose driver advertises P2P but cannot sustain it).
    """

    def __init__(self):
        self._cache = {}

    @staticmethod
    def _raw_can_access_peer(device_a: int, device_b: int) -> bool:
        """Call cudaDeviceCanAccessPeer via ctypes. Returns True if P2P is available."""
        if _p2p_disabled:
            return False
        lib = _get_libcudart()
        if lib is None:
            _warn_once("CUDA runtime is unavailable")
            return False
        try:
            can_access = ctypes.c_int(0)
            result = lib.cudaDeviceCanAccessPeer(ctypes.byref(can_access), int(device_a), int(device_b))
        except Exception as exc:
            _warn_once(f"cudaDeviceCanAccessPeer failed ({exc})")
            return False
        if result != 0:
            _warn_once(f"cudaDeviceCanAccessPeer({device_a}, {device_b}) returned error code {result}")
            return False
        return bool(can_access.value)

    def can_access_peer(self, src_device: int, dst_device: int) -> bool:
        """Check if src_device can access dst_device memory via P2P, cached per pair."""
        if src_device == dst_device:
            return True
        key = (int(src_device), int(dst_device))
        if key in self._cache:
            return self._cache[key]

        if _p2p_disabled:
            self._cache[key] = False
            return False
        try:
            available = bool(torch.cuda.is_available())
        except Exception:
            available = False
        if not available:
            self._cache[key] = False
            return False

        result = None
        torch_probe = getattr(torch.cuda, "can_access_peer", None)
        if callable(torch_probe):
            try:
                result = bool(torch_probe(key[0], key[1]))
            except Exception:
                result = None
        if result is None:
            result = self._raw_can_access_peer(key[0], key[1])
        self._cache[key] = result
        logger.info("[MultiGPU P2P] can_access_peer(%d, %d) = %s", key[0], key[1], result)
        return result

    def clear_cache(self):
        """Clear the P2P cache (useful for testing)."""
        self._cache.clear()


# Module-level singleton
p2p_registry = MultiGPUP2PRegistry()
