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
