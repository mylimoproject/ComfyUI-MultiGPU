"""Achieved per-device residency for a DisTorch2 load list."""


def compute_resident(loading, unpack):
    """Sum bytes by device for the modules in ``loading``.

    ``loading`` is ComfyUI's ``_load_list()`` output: 5-tuples in 0.6+, 4-tuples
    in older builds. ``unpack`` is ``unpack_load_item``; it normalizes the item
    and is where the legacy/5-tuple shape is handled. Unpacking the raw item as
    a 4-tuple here would raise ``ValueError`` on every 0.41 safetensor load.
    """
    resident = {}
    for item in loading:
        _size, _name, module, _params = unpack(item)
        for parameter in module.parameters(recurse=False):
            key = str(parameter.device)
            resident[key] = resident.get(key, 0) + parameter.numel() * parameter.element_size()
    return resident
