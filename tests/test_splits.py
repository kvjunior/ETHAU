"""Tests for ethau.data.splits."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from ethau.data.splits import (
    FIT_ROLES,
    OOD_ROLE,
    ROLES,
    Split,
    assert_cross_fitted,
    class_counts,
    leave_one_class_out,
    load_splits,
    make_kfold_splits,
    make_temporal_split,
    save_splits,
    subsample_train,
)
from ethau.utils.hashing import sha256_file

# Class sizes of the ETHAU dataset (2,643 labelled accounts, six classes).
CLASS_SIZES = {
    "exchange": 847,
    "ico-wallet": 523,
    "mining": 412,
    "phish-hack": 287,
    "defi": 356,
    "bridge": 218,
}
N = sum(CLASS_SIZES.values())


def _dataset(seed: int = 0) -> tuple[list[str], list[str], np.ndarray]:
    """Synthetic label table with the real class sizes, in random row order."""
    rng = np.random.default_rng(seed)
    labels = [name for name, size in CLASS_SIZES.items() for _ in range(size)]
    ids = [f"0x{value:040x}" for value in rng.choice(2**40, size=N, replace=False).tolist()]
    times = rng.uniform(1.5e9, 1.64e9, size=N)
    order = rng.permutation(N)
    return [ids[i] for i in order], [labels[i] for i in order], times[order]


IDS, LABELS, TIMES = _dataset()
LABEL_OF = dict(zip(IDS, LABELS, strict=True))


def _assert_disjoint(split: Split) -> None:
    for left, right in combinations(split.roles, 2):
        assert not set(split.ids(left)) & set(split.ids(right)), (left, right)


# -------------------------------------------------------------- Split object --


def _roles(**overrides: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    roles: dict[str, tuple[str, ...]] = {role: (f"0x{index}",) for index, role in enumerate(ROLES)}
    roles.update(overrides)
    return roles


def test_split_rejects_overlap_between_roles() -> None:
    with pytest.raises(ValueError, match="appears in both"):
        Split("s", "manual", _roles(test=("0x0",)))


def test_split_rejects_overlap_that_differs_only_in_case() -> None:
    with pytest.raises(ValueError, match="appears in both"):
        Split("s", "manual", _roles(train=("0xAB",), test=("0xab",)))


def test_split_rejects_duplicates_within_a_role() -> None:
    with pytest.raises(ValueError, match="appears in both"):
        Split("s", "manual", _roles(train=("0xa", "0xa")))


def test_split_rejects_missing_unknown_roles_and_bad_params() -> None:
    roles = _roles()
    del roles["thresh"]
    with pytest.raises(ValueError, match="missing roles"):
        Split("s", "manual", roles)
    with pytest.raises(ValueError, match="unknown roles"):
        Split("s", "manual", {**_roles(), "extra": ("0x9",)})
    with pytest.raises(TypeError):
        Split("s", "manual", _roles(), params={"x": object()})
    with pytest.raises(ValueError, match="non-empty"):
        Split("", "manual", _roles())
    with pytest.raises(ValueError, match="non-empty"):
        Split("s", "manual", _roles(train=(" ",)))


def test_split_normalises_and_orders() -> None:
    split = Split("s", "manual", _roles(train=(" 0xB ", "0xa")))
    assert split.ids("train") == ("0xa", "0xb")
    assert list(split.roles) == list(ROLES)
    with pytest.raises(KeyError):
        split.ids("ood")


def test_positions_follow_the_callers_row_order() -> None:
    split = make_kfold_splits(IDS, LABELS, seed=1)[0]
    for role in ROLES:
        positions = split.positions(role, IDS)
        assert positions.dtype == np.int64 and np.all(np.diff(positions) > 0)
        assert sorted(IDS[p] for p in positions) == list(split.ids(role))
    with pytest.raises(KeyError, match="not in id_order"):
        split.positions("test", IDS[:10])
    with pytest.raises(ValueError, match="duplicated"):
        split.positions("test", [*IDS, IDS[0].upper()])


def test_check_universe() -> None:
    split = make_kfold_splits(IDS, LABELS, seed=1)[0]
    split.check_universe(IDS)
    with pytest.raises(ValueError, match="not in the dataset"):
        split.check_universe(IDS[:-1])
    with pytest.raises(ValueError, match="unassigned"):
        split.check_universe([*IDS, "0xnew"])
    split.check_universe([*IDS, "0xnew"], exhaustive=False)


# -------------------------------------------------------------------- k-fold --


def test_kfold_roles_are_disjoint_and_exhaustive() -> None:
    splits = make_kfold_splits(IDS, LABELS, n_folds=5, n_repeats=2, seed=3)
    assert [s.name for s in splits] == [f"kfold_r{r}_f{f}" for r in range(2) for f in range(5)]
    for split in splits:
        _assert_disjoint(split)
        assert sum(split.sizes().values()) == N
        split.check_universe(IDS)


def test_kfold_default_proportions() -> None:
    split = make_kfold_splits(IDS, LABELS, seed=3)[0]
    expected = {"train": 0.5, "val": 0.1, "calib": 0.1, "thresh": 0.1, "test": 0.2}
    for role, share in expected.items():
        assert abs(split.sizes()[role] / N - share) < 0.005, role


def test_kfold_every_account_is_tested_exactly_once_per_repeat() -> None:
    splits = make_kfold_splits(IDS, LABELS, n_folds=5, n_repeats=3, seed=4)
    for repeat in range(3):
        tested = [a for s in splits if s.params["repeat"] == repeat for a in s.ids("test")]
        assert len(tested) == N and len(set(tested)) == N
    assert_cross_fitted(splits, IDS)
    with pytest.raises(ValueError, match="do not partition"):
        assert_cross_fitted(splits[1:], IDS)


def test_kfold_is_stratified() -> None:
    for split in make_kfold_splits(IDS, LABELS, seed=5):
        counts = class_counts(split, IDS, LABELS)
        for role in ROLES:
            for name, size in CLASS_SIZES.items():
                expected = size * split.sizes()[role] / N
                # Two nested stratified partitions: at most a couple of accounts off.
                assert abs(counts[role][name] - expected) <= 2.0, (split.name, role, name)


def test_kfold_is_deterministic_and_seed_dependent() -> None:
    first = make_kfold_splits(IDS, LABELS, n_repeats=2, seed=6)
    again = make_kfold_splits(IDS, LABELS, n_repeats=2, seed=6)
    other = make_kfold_splits(IDS, LABELS, n_repeats=2, seed=7)
    assert [s.fingerprint for s in first] == [s.fingerprint for s in again]
    assert first == again
    assert all(a.fingerprint != b.fingerprint for a, b in zip(first, other, strict=True))
    # Repetitions use independent shuffles.
    assert first[0].test_fingerprint != first[5].test_fingerprint


def test_kfold_does_not_depend_on_row_order_or_case() -> None:
    reference = make_kfold_splits(IDS, LABELS, seed=8)
    order = np.random.default_rng(0).permutation(N)
    shuffled = make_kfold_splits(
        [IDS[i].upper().replace("0X", "0x") for i in order], [LABELS[i] for i in order], seed=8
    )
    assert [s.fingerprint for s in reference] == [s.fingerprint for s in shuffled]


def test_kfold_accepts_integer_labels() -> None:
    codes = {name: index for index, name in enumerate(CLASS_SIZES)}
    as_int = make_kfold_splits(IDS, np.array([codes[label] for label in LABELS]), seed=8)
    as_str = make_kfold_splits(IDS, LABELS, seed=8)
    assert all(sum(s.sizes().values()) == N for s in as_int)
    assert [s.sizes() for s in as_int] == [s.sizes() for s in as_str]


def test_kfold_custom_inner_parts() -> None:
    parts = {"train": 4, "val": 1, "calib": 1, "thresh": 2}
    split = make_kfold_splits(IDS, LABELS, n_folds=4, inner_parts=parts, seed=9)[0]
    rest = N - split.sizes()["test"]
    assert abs(split.sizes()["test"] / N - 0.25) < 0.005
    for role, share in parts.items():
        assert abs(split.sizes()[role] / rest - share / 8) < 0.005


def test_kfold_groups_stay_in_one_role() -> None:
    rng = np.random.default_rng(1)
    groups = rng.integers(0, 900, size=N)
    splits = make_kfold_splits(IDS, LABELS, seed=10, groups=groups)
    group_of = dict(zip(IDS, groups.tolist(), strict=True))
    for split in splits:
        assert split.params["grouped"] is True
        seen: dict[int, str] = {}
        for role in ROLES:
            for account in split.ids(role):
                assert seen.setdefault(group_of[account], role) == role
    assert_cross_fitted(splits, IDS)


def test_kfold_argument_validation() -> None:
    with pytest.raises(ValueError, match="n_folds"):
        make_kfold_splits(IDS, LABELS, n_folds=1)
    with pytest.raises(ValueError, match="n_repeats"):
        make_kfold_splits(IDS, LABELS, n_repeats=0)
    with pytest.raises(ValueError, match="exactly the keys"):
        make_kfold_splits(IDS, LABELS, inner_parts={"train": 5, "val": 1})
    with pytest.raises(ValueError, match="positive integer"):
        make_kfold_splits(IDS, LABELS, inner_parts={"train": 5, "val": 0, "calib": 1, "thresh": 1})
    with pytest.raises(ValueError, match="duplicated"):
        make_kfold_splits([*IDS[:-1], IDS[0]], LABELS)
    with pytest.raises(ValueError, match="aligned"):
        make_kfold_splits(IDS, LABELS[:-1])
    with pytest.raises(ValueError, match="aligned"):
        make_kfold_splits(IDS, LABELS, groups=[0] * (N - 1))


def test_kfold_rejects_classes_that_are_too_small() -> None:
    ids = [f"0x{i:x}" for i in range(104)]
    labels = ["big"] * 100 + ["tiny"] * 4
    with pytest.raises(ValueError, match="'tiny' has 4 accounts"):
        make_kfold_splits(ids, labels, n_folds=5)
    labels = ["big"] * 96 + ["small"] * 8  # enough for 5 folds, not for 8 inner parts
    with pytest.raises(ValueError, match="inner parts"):
        make_kfold_splits(ids, labels, n_folds=5)


# ------------------------------------------------------------------ temporal --


def test_temporal_split_is_chronological() -> None:
    split = make_temporal_split(IDS, LABELS, TIMES)
    _assert_disjoint(split)
    split.check_universe(IDS)
    time_of = dict(zip(IDS, TIMES.tolist(), strict=True))
    previous_max = -np.inf
    for role in ROLES:
        role_times = [time_of[a] for a in split.ids(role)]
        assert min(role_times) >= previous_max, role
        previous_max = max(role_times)
        assert split.params["time_range"][role] == [min(role_times), max(role_times)]
    expected = {"train": 0.5, "val": 0.1, "calib": 0.1, "thresh": 0.1, "test": 0.2}
    for role, share in expected.items():
        assert abs(split.sizes()[role] - share * N) <= 1


def test_temporal_split_is_deterministic_under_ties_and_row_order() -> None:
    tied = np.floor(TIMES / 1e7)  # heavy ties
    reference = make_temporal_split(IDS, LABELS, tied, min_per_class=0)
    order = np.random.default_rng(2).permutation(N)
    shuffled = make_temporal_split(
        [IDS[i] for i in order], [LABELS[i] for i in order], tied[order], min_per_class=0
    )
    assert reference.fingerprint == shuffled.fingerprint


def test_temporal_split_accepts_datetime64_and_rejects_bad_times() -> None:
    stamps = TIMES.astype("int64").astype("datetime64[s]")
    assert (
        make_temporal_split(IDS, LABELS, stamps).fingerprint
        == make_temporal_split(IDS, LABELS, np.floor(TIMES)).fingerprint
    )
    broken = stamps.copy()
    broken[0] = np.datetime64("NaT", "s")
    with pytest.raises(ValueError, match="NaT"):
        make_temporal_split(IDS, LABELS, broken)
    with_nan = TIMES.copy()
    with_nan[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        make_temporal_split(IDS, LABELS, with_nan)
    with pytest.raises(ValueError, match="numeric"):
        make_temporal_split(IDS, LABELS, ["yesterday"] * N)


def test_temporal_split_reports_missing_classes() -> None:
    # All bridge accounts appear late, as on the real chain: absent from early roles.
    late = TIMES.copy()
    late[np.array(LABELS) == "bridge"] = TIMES.max() + 1.0 + np.arange(CLASS_SIZES["bridge"])
    with pytest.raises(ValueError, match="below min_per_class=1") as info:
        make_temporal_split(IDS, LABELS, late)
    assert "'train': {'bridge': 0}" in str(info.value)
    relaxed = make_temporal_split(IDS, LABELS, late, min_per_class=0)
    assert class_counts(relaxed, IDS, LABELS)["train"]["bridge"] == 0
    assert class_counts(relaxed, IDS, LABELS)["test"]["bridge"] == CLASS_SIZES["bridge"]


def test_temporal_argument_validation() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        make_temporal_split(IDS, LABELS, TIMES, fractions=dict.fromkeys(ROLES, 0.3))
    with pytest.raises(ValueError, match="exactly the keys"):
        make_temporal_split(IDS, LABELS, TIMES, fractions={"train": 1.0})
    bad = {"train": 0.6, "val": 0.0, "calib": 0.1, "thresh": 0.1, "test": 0.2}
    with pytest.raises(ValueError, match="positive"):
        make_temporal_split(IDS, LABELS, TIMES, fractions=bad)
    with pytest.raises(ValueError, match="too few"):
        make_temporal_split(IDS[:4], LABELS[:4], TIMES[:4], min_per_class=0)
    with pytest.raises(ValueError, match="min_per_class"):
        make_temporal_split(IDS, LABELS, TIMES, min_per_class=-1)


# ------------------------------------------------------------ derived splits --


def test_leave_one_class_out() -> None:
    parent = make_kfold_splits(IDS, LABELS, seed=11)[2]
    child = leave_one_class_out(parent, IDS, LABELS, "bridge")
    _assert_disjoint(child)
    assert child.name == "kfold_r0_f2_loco_bridge" and child.strategy == "kfold+loco"
    assert set(child.ids(OOD_ROLE)) == {a for a in IDS if LABEL_OF[a] == "bridge"}
    for role in ROLES:
        assert all(LABEL_OF[a] != "bridge" for a in child.ids(role))
        assert set(child.ids(role)) == {a for a in parent.ids(role) if LABEL_OF[a] != "bridge"}
    assert child.params["held_out_class"] == "bridge"
    assert child.params["parent_fingerprint"] == parent.fingerprint
    child.check_universe(IDS)
    with pytest.raises(ValueError, match="does not occur"):
        leave_one_class_out(parent, IDS, LABELS, "mixer")
    with pytest.raises(ValueError, match="already has a withheld class"):
        leave_one_class_out(child, IDS, LABELS, "defi")


def test_leave_one_class_out_with_numpy_integer_label() -> None:
    codes = np.array([list(CLASS_SIZES).index(label) for label in LABELS])
    parent = make_kfold_splits(IDS, codes, seed=11)[0]
    child = leave_one_class_out(parent, IDS, codes, np.int64(5))
    assert len(child.ids(OOD_ROLE)) == CLASS_SIZES["bridge"]
    assert child.params["held_out_class"] == 5
    json.dumps(child.to_dict())


def test_subsample_train_is_nested_stratified_and_leaves_other_roles_alone() -> None:
    parent = make_kfold_splits(IDS, LABELS, seed=12)[0]
    fractions = (0.1, 0.25, 0.5, 0.75, 1.0)
    children = [subsample_train(parent, IDS, LABELS, f, seed=0) for f in fractions]
    parent_counts = class_counts(parent, IDS, LABELS)["train"]
    for fraction, child in zip(fractions, children, strict=True):
        _assert_disjoint(child)
        for role in ROLES[1:]:
            assert child.ids(role) == parent.ids(role)
        assert set(child.ids("train")) <= set(parent.ids("train"))
        counts = class_counts(child, IDS, LABELS)["train"]
        for name, total in parent_counts.items():
            assert counts[name] == max(1, int(np.ceil(fraction * total - 1e-9)))
        assert child.test_fingerprint == parent.test_fingerprint
    for smaller, larger in zip(children, children[1:], strict=False):
        assert set(smaller.ids("train")) < set(larger.ids("train"))
    assert children[-1].ids("train") == parent.ids("train")
    assert children[0].name == "kfold_r0_f0_trainfrac0.1"


def test_subsample_train_seed_and_validation() -> None:
    parent = make_kfold_splits(IDS, LABELS, seed=12)[0]
    a = subsample_train(parent, IDS, LABELS, 0.25, seed=0)
    b = subsample_train(parent, IDS, LABELS, 0.25, seed=0)
    c = subsample_train(parent, IDS, LABELS, 0.25, seed=1)
    assert a.fingerprint == b.fingerprint != c.fingerprint
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="fraction"):
            subsample_train(parent, IDS, LABELS, bad)


def test_subsample_train_exact_count_despite_binary_rounding() -> None:
    # 0.07 * 100 evaluates to 7.000000000000001; a plain ceil would keep 8 accounts.
    assert 0.07 * 100 > 7.0
    train = tuple(f"0xa{i:03d}" for i in range(100)) + tuple(f"0xb{i:03d}" for i in range(100))
    others = {role: (f"0xc{index}",) for index, role in enumerate(ROLES[1:])}
    parent = Split("manual", "manual", {"train": train, **others})
    ids = [*train, *(members[0] for members in others.values())]
    labels = ["a"] * 100 + ["b"] * 100 + ["a"] * 4
    child = subsample_train(parent, ids, labels, 0.07)
    assert class_counts(child, ids, labels)["train"] == {"a": 7, "b": 7}


# --------------------------------------------------------------- persistence --


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    splits = make_kfold_splits(IDS, LABELS, n_repeats=2, seed=13)
    splits.append(make_temporal_split(IDS, LABELS, TIMES))
    splits.append(leave_one_class_out(splits[0], IDS, LABELS, "defi"))
    splits.append(subsample_train(splits[0], IDS, LABELS, 0.5))
    path = tmp_path / "nested" / "splits.json"
    digest = save_splits(splits, path)
    assert digest == sha256_file(path)
    assert not path.with_name("splits.json.tmp").exists()
    loaded = load_splits(path)
    assert list(loaded) == [s.name for s in splits]
    for split in splits:
        assert loaded[split.name] == split
        assert loaded[split.name].fingerprint == split.fingerprint
    # Writing the same splits again gives a byte-identical file.
    assert save_splits(splits, tmp_path / "again.json") == digest


def test_load_detects_tampering(tmp_path: Path) -> None:
    splits = make_kfold_splits(IDS, LABELS, seed=14)
    path = tmp_path / "splits.json"
    save_splits(splits, path)
    payload = json.loads(path.read_text())

    moved = json.loads(json.dumps(payload))
    account = moved["splits"][0]["roles"]["test"].pop()
    moved["splits"][0]["roles"]["train"].append(account)  # move a test account into train
    path.write_text(json.dumps(moved))
    with pytest.raises(ValueError, match="fingerprint does not match"):
        load_splits(path)

    leaked = json.loads(json.dumps(payload))
    leaked["splits"][0]["roles"]["train"].append(leaked["splits"][0]["roles"]["test"][0])
    path.write_text(json.dumps(leaked))
    with pytest.raises(ValueError, match="appears in both"):
        load_splits(path)

    payload["schema_version"] = 99
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="schema version"):
        load_splits(path)


def test_save_validation(tmp_path: Path) -> None:
    split = make_kfold_splits(IDS, LABELS, seed=15)[0]
    with pytest.raises(ValueError, match="at least one"):
        save_splits([], tmp_path / "x.json")
    with pytest.raises(ValueError, match="unique"):
        save_splits([split, split], tmp_path / "x.json")


def test_fit_roles_exclude_test() -> None:
    assert "test" not in FIT_ROLES and set(FIT_ROLES) | {"test"} == set(ROLES)


# ------------------------------------------------------- remaining branches --


def test_empty_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one identifier"):
        make_kfold_splits([], [])


def test_kfold_rejects_too_few_groups() -> None:
    with pytest.raises(ValueError, match="3 groups cannot fill 5 folds"):
        make_kfold_splits(IDS, LABELS, groups=np.arange(N) % 3)


def test_kfold_rejects_groups_that_swallow_a_class() -> None:
    # Every bridge account in one group: the class cannot be present in every role.
    groups = np.arange(N)
    groups[np.array(LABELS) == "bridge"] = -1
    with pytest.raises(ValueError, match="classes missing from roles"):
        make_kfold_splits(IDS, LABELS, groups=groups)


def test_assert_cross_fitted_rejects_other_strategies() -> None:
    with pytest.raises(ValueError, match="not a k-fold split"):
        assert_cross_fitted([make_temporal_split(IDS, LABELS, TIMES)], IDS)


def test_group_integrity_check_detects_a_straddling_group() -> None:
    from ethau.data.splits import _assert_groups_intact

    split = Split("s", "manual", _roles())
    group_of = {account: 0 for members in split.roles.values() for account in members}
    with pytest.raises(ValueError, match="is spread over"):
        _assert_groups_intact(split, group_of)


def test_leave_one_class_out_rejects_emptying_a_role() -> None:
    split = Split("s", "manual", _roles(train=("0xa", "0xb")))
    ids = ["0xa", "0xb", "0x1", "0x2", "0x3", "0x4"]
    labels = ["x", "y", "x", "y", "y", "y"]  # 'val' (0x1) holds only class x
    with pytest.raises(ValueError, match=r"leaves roles \['val'\] empty"):
        leave_one_class_out(split, ids, labels, "x")


def test_load_rejects_duplicate_names(tmp_path: Path) -> None:
    split = make_kfold_splits(IDS, LABELS, seed=16)[0]
    path = tmp_path / "splits.json"
    save_splits([split], path)
    payload = json.loads(path.read_text())
    payload["splits"].append(payload["splits"][0])
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="duplicate split name"):
        load_splits(path)
