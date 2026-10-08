from backend.remote.assignment import assign_cameras


def test_even_split():
    got = assign_cameras([f"c{i}" for i in range(7)], ["n1", "n2", "n3"])
    assert [len(got[n]) for n in ("n1", "n2", "n3")] == [3, 2, 2]
    assert sum(got.values(), []) == [f"c{i}" for i in range(7)]


def test_empty_nodes():
    assert assign_cameras(["c1"], []) == {}


def test_no_cameras():
    assert assign_cameras([], ["n1"]) == {"n1": []}
