"""Device-aligned DLPack export guard for comfy_kitchen.

The original MultiGPU patch staged tensors through CPU when CUDA P2P was
unavailable. On consumer GeForce pairs that path is the reported
``cudaErrorIllegalAddress`` / ``CUDAMallocAsyncAllocator::free_impl`` abort
(upstream #211, #213, #218, including dual RTX 5060 Ti). The device-aligned
path exports the tensor under its own CUDA device and lets comfy_kitchen's
native cross-device DLPack handle the transfer (comfy_kitchen >= 0.2.35).

``MULTIGPU_DLPACK_CPU_STAGING=1`` restores the old staging path for debugging
only. It is read once when the patch is installed and the mode is logged.
"""

import os

_STAGING_ENV = "MULTIGPU_DLPACK_CPU_STAGING"
_TRUE = {"1", "true", "yes", "on"}
_REASON = "comfy_kitchen._wrap_for_dlpack(device-aligned)"


def _staging_requested():
    return os.environ.get(_STAGING_ENV, "").strip().lower() in _TRUE


def build_wrap(wrap_for_dlpack, cuda_device_guard, logger, legacy_staging=None):
    """Wrap comfy_kitchen's ``_wrap_for_dlpack`` with a device-aligned guard.

    ``wrap_for_dlpack`` is the original callable; ``cuda_device_guard`` is a
    context manager factory; ``legacy_staging`` is an optional debug callback
    with signature ``(wrap, tensor, args, kwargs) -> result``.
    """
    staging = _staging_requested()

    def wrap_for_dlpack_with_device_guard(*args, **kwargs):
        tensor = args[0] if args else kwargs.get("tensor")
        tensor_device = getattr(tensor, "device", None)
        if getattr(tensor_device, "type", None) != "cuda":
            return wrap_for_dlpack(*args, **kwargs)
        if staging and legacy_staging is not None:
            wrap_for_dlpack_with_device_guard._dlpack_staging_count += 1
            return legacy_staging(wrap_for_dlpack, tensor, args, kwargs)
        with cuda_device_guard(tensor_device, reason=_REASON):
            return wrap_for_dlpack(*args, **kwargs)

    wrap_for_dlpack_with_device_guard._multigpu_cuda_device_guard = True
    wrap_for_dlpack_with_device_guard._dlpack_staging_count = 0
    wrap_for_dlpack_with_device_guard._multigpu_dlpack_mode = "cpu-staging" if staging else "device-aligned"
    if staging:
        logger.warning(
            "[MultiGPU] MULTIGPU_DLPACK_CPU_STAGING=1: using the legacy CPU staging path "
            "(upstream #213 reports cudaErrorIllegalAddress on P2P-less consumer pairs)"
        )
    else:
        logger.info("[MultiGPU] DLPack mode: device-aligned (no CPU staging)")
    return wrap_for_dlpack_with_device_guard


def install(module, cuda_device_guard, logger, legacy_staging=None):
    """Patch ``module._wrap_for_dlpack`` once. Returns True when installed."""
    wrap_for_dlpack = getattr(module, "_wrap_for_dlpack", None)
    if wrap_for_dlpack is None:
        logger.debug("[MultiGPU] comfy_kitchen.backends.cuda._wrap_for_dlpack not found - skipping compat patch")
        return False
    if getattr(wrap_for_dlpack, "_multigpu_cuda_device_guard", False):
        return True
    module._wrap_for_dlpack = build_wrap(wrap_for_dlpack, cuda_device_guard, logger, legacy_staging)
    logger.info("[MultiGPU] Applied comfy_kitchen CUDA DLPack device guard patch (device-aligned)")
    return True
