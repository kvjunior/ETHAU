"""Tests for ethau.utils.hashing and ethau.utils.seed."""

from __future__ import annotations

import hashlib
import random
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from ethau.utils.hashing import canonical_json, sha256_bytes, sha256_file, sha256_ids, sha256_json
from ethau.utils.seed import derive_seed, make_rng, set_global_seed

SRC = str(Path(__file__).resolve().parents[1] / "src")


# ------------------------------------------------------------------ hashing --


def test_canonical_json_is_key_order_independent() -> None:
    assert canonical_json({"b": 1, "a": [1, 2]}) == canonical_json({"a": [1, 2], "b": 1})
    assert canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'


def test_canonical_json_handles_numpy_path_and_sets() -> None:
    obj = {"i": np.int64(3), "f": np.float32(0.5), "a": np.arange(3), "p": Path("x/y"), "s": {2, 1}}
    assert canonical_json(obj) == '{"a":[0,1,2],"f":0.5,"i":3,"p":"x/y","s":[1,2]}'


def test_canonical_json_rejects_nan_and_unknown_types() -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
    with pytest.raises(TypeError):
        canonical_json({"x": object()})


def test_sha256_matches_hashlib() -> None:
    assert sha256_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest()
    assert sha256_json({"a": 1}) == hashlib.sha256(b'{"a":1}').hexdigest()


def test_sha256_ids_is_order_independent_but_content_sensitive() -> None:
    assert sha256_ids(["0xb", "0xa"]) == sha256_ids(["0xa", "0xb"])
    assert sha256_ids(["0xa", "0xb"]) != sha256_ids(["0xa", "0xc"])
    assert sha256_ids(["0xa"]) != sha256_ids(["0xa", "0xa"])


def test_sha256_file_matches_hashlib_across_chunk_sizes(tmp_path: Path) -> None:
    data = bytes(range(256)) * 41
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    assert sha256_file(path) == expected
    assert sha256_file(path, chunk_size=7) == expected
    with pytest.raises(ValueError):
        sha256_file(path, chunk_size=0)


# --------------------------------------------------------------------- seed --


def test_derive_seed_is_deterministic_and_in_range() -> None:
    seed = derive_seed(0, "outer", 3)
    assert seed == derive_seed(0, "outer", 3)
    assert 0 <= seed < 2**32


def test_derive_seed_separates_streams() -> None:
    seeds = {
        derive_seed(0),
        derive_seed(1),
        derive_seed(0, "outer", 0),
        derive_seed(0, "outer", 1),
        derive_seed(0, "inner", 0),
        derive_seed(0, "a", "b"),
        derive_seed(0, "a/b"),
        derive_seed(0, "1"),
        derive_seed(0, 1),
    }
    assert len(seeds) == 9


def test_derive_seed_is_stable_across_processes() -> None:
    code = "from ethau.utils.seed import derive_seed; print(derive_seed(7, 'outer', 2))"
    outputs = set()
    for hash_seed in ("0", "123"):
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONPATH": SRC, "PYTHONHASHSEED": hash_seed},
        )
        outputs.add(result.stdout.strip())
    assert outputs == {str(derive_seed(7, "outer", 2))}


@pytest.mark.parametrize("bad", [-1, 2**32, 1.5, "3", True])
def test_seed_validation(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        derive_seed(bad)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        set_global_seed(bad)  # type: ignore[arg-type]


def test_derive_seed_rejects_bad_keys() -> None:
    with pytest.raises(TypeError):
        derive_seed(0, 1.5)  # type: ignore[arg-type]


def test_make_rng_streams_are_reproducible_and_distinct() -> None:
    a = make_rng(0, "noise").random(5)
    b = make_rng(0, "noise").random(5)
    c = make_rng(0, "bootstrap").random(5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_set_global_seed_reseeds_python_and_numpy() -> None:
    record = set_global_seed(11)
    first = (random.random(), float(np.random.rand()))  # noqa: NPY002
    set_global_seed(11)
    second = (random.random(), float(np.random.rand()))  # noqa: NPY002
    assert first == second
    assert record["seed"] == 11 and record["deterministic"] is True


def test_set_global_seed_configures_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The PyTorch branch is exercised against a recording stand-in module."""
    calls: list[tuple[str, object]] = []
    cudnn = types.SimpleNamespace(deterministic=False, benchmark=True)
    fake = types.ModuleType("torch")
    fake.__version__ = "0.0-test"  # type: ignore[attr-defined]
    fake.manual_seed = lambda s: calls.append(("manual_seed", s))  # type: ignore[attr-defined]
    fake.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        manual_seed_all=lambda s: calls.append(("cuda_seed_all", s)),
    )
    fake.backends = types.SimpleNamespace(cudnn=cudnn)  # type: ignore[attr-defined]
    fake.use_deterministic_algorithms = lambda flag, warn_only=False: calls.append(  # type: ignore[attr-defined]
        ("deterministic", (flag, warn_only))
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)

    record = set_global_seed(5, deterministic=True)

    assert ("manual_seed", 5) in calls and ("cuda_seed_all", 5) in calls
    assert ("deterministic", (True, True)) in calls
    assert cudnn.deterministic is True and cudnn.benchmark is False
    assert record["torch_version"] == "0.0-test" and record["cuda_available"] is True
    assert record["cublas_workspace_config"] == ":4096:8"

    calls.clear()
    cudnn.deterministic, cudnn.benchmark = False, True
    set_global_seed(5, deterministic=False)
    assert all(name != "deterministic" for name, _ in calls)
    assert cudnn.deterministic is False and cudnn.benchmark is True


def test_seed_worker_propagates_the_worker_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    from ethau.utils.seed import seed_worker

    fake = types.ModuleType("torch")
    fake.initial_seed = lambda: 2**32 + 1234  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake)

    seed_worker(0)
    first = (random.random(), float(np.random.rand()))  # noqa: NPY002
    random.seed(1234)
    np.random.seed(1234)  # noqa: NPY002
    assert first == (random.random(), float(np.random.rand()))  # noqa: NPY002


def test_set_global_seed_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)  # makes "import torch" raise ImportError
    record = set_global_seed(4)
    assert record["torch_version"] is None and record["cuda_available"] is False
