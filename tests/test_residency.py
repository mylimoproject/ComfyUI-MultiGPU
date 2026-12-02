from residency import compute_resident


class Param:
    def __init__(self, device, numel, size):
        self.device = device
        self._numel = numel
        self._size = size

    def numel(self):
        return self._numel

    def element_size(self):
        return self._size


class Module:
    def __init__(self, params):
        self._params = params

    def parameters(self, recurse=False):
        return iter(self._params)


def unpack_load_item(item):
    if len(item) == 5:
        return item[1], item[2], item[3], item[4]
    return item[0], item[1], item[2], item[3]


def test_five_tuple_load_items_are_unpacked_and_summed_by_device():
    module = Module([Param("cuda:1", 2, 4), Param("cuda:0", 3, 2)])
    loading = [(0, 10, "block", module, {})]
    assert compute_resident(loading, unpack_load_item) == {"cuda:1": 8, "cuda:0": 6}


def test_legacy_four_tuple_load_items_still_work():
    module = Module([Param("cpu", 5, 1)])
    loading = [(10, "block", module, {})]
    assert compute_resident(loading, unpack_load_item) == {"cpu": 5}
