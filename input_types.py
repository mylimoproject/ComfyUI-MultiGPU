"""Shared INPUT_TYPES helpers for the MultiGPU wrapper factories.

The wrappers must add their device/allocation inputs without deep-copying the
base node's schema: ``copy.deepcopy`` breaks the identity of the
``folder_paths`` filename lists, so a newly downloaded model does not appear
until ComfyUI restarts (upstream #182). A shallow copy plus a fresh
``optional`` dict preserves the list objects while leaving the base class's
schema unmutated.
"""

VIRTUAL_VRAM_INPUT = ("FLOAT", {"default": 4.0, "min": 0.0, "max": 128.0, "step": 0.1})
EXPERT_ALLOCATIONS_INPUT = ("STRING", {"multiline": False, "default": ""})


def add_distorch_inputs(base_inputs, device_param_name, devices, default_device, eject_models_default=True):
    """Return a copy of ``base_inputs`` with the DisTorch2 device inputs added.

    The top-level dict and its existing ``optional`` dict are copied; nested
    values (including ``folder_paths`` lists) keep their identity. The base
    class's ``INPUT_TYPES()`` result is never mutated.
    """
    inputs = dict(base_inputs)
    inputs["optional"] = dict(inputs.get("optional", {}))
    inputs["optional"][device_param_name] = (devices, {"default": default_device})
    inputs["optional"]["virtual_vram_gb"] = VIRTUAL_VRAM_INPUT
    inputs["optional"]["donor_device"] = (devices, {"default": "cpu"})
    inputs["optional"]["expert_mode_allocations"] = EXPERT_ALLOCATIONS_INPUT
    inputs["optional"]["eject_models"] = ("BOOLEAN", {"default": eject_models_default})
    return inputs
