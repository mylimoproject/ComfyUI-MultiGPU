import os


def test_distorch_status_surface_is_present():
    path = os.path.join(os.path.dirname(__file__), "..", "distorch_2.py")
    source = open(path, encoding="utf-8").read()
    assert "DISTORCH_STATUS = {" in source
    for key in ("patched", "dynamic_bypass", "dynamic_loads", "noop_count", "last_loaded_bytes", "last_allocation", "last_resident"):
        assert f'"{key}"' in source
    assert "resident=resident" in source
    assert "compute_resident(loading, unpack_load_item)" in source
    assert "for _size, _name, module_object, _params in loading" not in source
    residency_path = os.path.join(os.path.dirname(__file__), "..", "residency.py")
    residency = open(residency_path, encoding="utf-8").read()
    assert "for item in loading:" in residency
    assert "unpack(item)" in residency
    assert '"distorch_load"' in source
    assert "ModelPatcherDynamic overrides partially_load" in source
    assert "--disable-dynamic-vram" in source


def test_noop_is_counted_only_for_a_real_allocation():
    path = os.path.join(os.path.dirname(__file__), "..", "distorch_2.py")
    source = open(path, encoding="utf-8").read()
    assert "if allocations and mem_counter == 0:" in source
    assert 'DISTORCH_STATUS["noop_count"] += 1' in source
    # cached modules still add their size, so a warm cache is not a zero-byte load
    assert "mem_counter += module_size" in source
