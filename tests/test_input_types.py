from input_types import add_distorch_inputs


def _base(folder_list):
    return {
        "required": {"ckpt_name": (folder_list, {})},
        "optional": {"seed": ("INT", {"default": 0})},
    }


def test_preserves_the_folder_paths_list_identity():
    folder_list = ["a.safetensors"]
    base = _base(folder_list)
    out = add_distorch_inputs(base, "device", ["cuda:0", "cuda:1"], "cuda:1")
    assert out["required"] is base["required"]
    assert out["required"]["ckpt_name"][0] is folder_list
    folder_list.append("b.safetensors")
    assert out["required"]["ckpt_name"][0] == ["a.safetensors", "b.safetensors"]


def test_adds_device_and_allocation_inputs_without_mutating_the_base():
    folder_list = ["a.safetensors"]
    base = _base(folder_list)
    out = add_distorch_inputs(base, "device", ["cuda:0", "cuda:1"], "cuda:1")
    assert out["optional"] is not base["optional"]
    assert "device" not in base["optional"]
    assert out["optional"]["device"] == (["cuda:0", "cuda:1"], {"default": "cuda:1"})
    assert out["optional"]["virtual_vram_gb"][0] == "FLOAT"
    assert out["optional"]["donor_device"][1] == {"default": "cpu"}
    assert out["optional"]["expert_mode_allocations"][0] == "STRING"
    assert out["optional"]["eject_models"][1] == {"default": True}


def test_wrappers_have_no_deepcopy_input_types_and_at_least_nine_shallow_sites():
    import os

    path = os.path.join(os.path.dirname(__file__), "..", "wrappers.py")
    source = open(path, encoding="utf-8").read()
    assert "deepcopy(cls.INPUT_TYPES())" not in source
    shallow = source.count('inputs["optional"] = inputs.get("optional", {}).copy()')
    helper = source.count("add_distorch_inputs(")
    assert shallow + helper >= 9
