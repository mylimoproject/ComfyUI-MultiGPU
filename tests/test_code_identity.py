import os

from code_identity import CodeIdentity


def test_identity_is_read_once_and_cached():
    calls = []

    def read():
        calls.append(1)
        return {"rev": f"r{len(calls)}", "dirty": False}

    identity = CodeIdentity(read)
    assert identity.get()["rev"] == "r1"
    assert identity.get()["rev"] == "r1"
    assert len(calls) == 1


def test_identity_returns_a_copy():
    identity = CodeIdentity(lambda: {"rev": "abc", "dirty": False})
    first = identity.get()
    first["rev"] = "mutated"
    assert identity.get()["rev"] == "abc"


def test_status_route_serves_the_cached_startup_identity():
    path = os.environ.get("MGPU_INIT_PATH")
    if not path:
        path = os.path.join(os.path.dirname(__file__), "..", "__init__.py")
    source = open(path, encoding="utf-8").read()
    assert "_CODE_IDENTITY = CodeIdentity" in source
    start = source.index("async def _multigpu_status")
    route = source[start:source.index("_STATUS_ROUTE_REGISTERED = True", start)]
    assert '"code": _code_identity()' in route
    assert "git " not in route
