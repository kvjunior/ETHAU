"""Evaluation splits with five disjoint data roles.

Every labelled account is assigned to exactly one role per split:

``train``   fits the model weights.
``val``     early stopping and hyper-parameter selection.
``calib``   fits the post-hoc probability calibrators.
``thresh``  selects the abstention threshold of the selective classifier.
``test``    reported once; never used for any fitting or selection.

Keeping ``calib`` and ``thresh`` apart from ``val`` and ``test`` is what makes
the reported calibration error and selective risk free of selection bias: no
quantity that is tuned ever sees the accounts it is evaluated on.

Three protocols are provided.

* :func:`make_kfold_splits` - stratified K-fold *cross-fitting*. Each account is
  a test account in exactly one fold per repetition, so the pooled out-of-fold
  predictions cover the whole dataset while every prediction comes from a model,
  a calibrator and a threshold that never saw that account. Optional groups keep
  related accounts (for example, accounts whose subgraphs overlap) in one role.
* :func:`make_temporal_split` - a single chronological split; all fitting uses
  accounts that are earlier than every test account.
* :func:`leave_one_class_out` and :func:`subsample_train` - derived splits for
  the uncertainty-validation experiments (unseen class; reduced training data).

Splits are stored by account identifier, not by row number, and are computed on
the sorted identifiers, so they do not depend on the row order of the label
table. Identifiers are lower-cased: Ethereum addresses are case-insensitive, and
two spellings of one address must never end up in different roles.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ethau.utils.hashing import canonical_json, sha256_file, sha256_ids, sha256_json
from ethau.utils.ids import Ids
from ethau.utils.ids import canonical_id as _canonical_id
from ethau.utils.ids import canonical_ids as _canonical_ids
from ethau.utils.seed import derive_seed, make_rng

__all__ = [
    "FIT_ROLES",
    "OOD_ROLE",
    "ROLES",
    "Split",
    "assert_cross_fitted",
    "class_counts",
    "leave_one_class_out",
    "load_splits",
    "make_kfold_splits",
    "make_temporal_split",
    "save_splits",
    "subsample_train",
]

#: The five roles, in chronological order for temporal splits.
ROLES: tuple[str, ...] = ("train", "val", "calib", "thresh", "test")
#: Roles used for any kind of fitting or selection (everything except ``test``).
FIT_ROLES: tuple[str, ...] = ROLES[:-1]
#: Extra role holding accounts of a class that was withheld from all fitting.
OOD_ROLE: str = "ood"

SCHEMA_VERSION: int = 1
_DEFAULT_INNER_PARTS: dict[str, int] = {"train": 5, "val": 1, "calib": 1, "thresh": 1}
_DEFAULT_FRACTIONS: dict[str, float] = {
    "train": 0.5,
    "val": 0.1,
    "calib": 0.1,
    "thresh": 0.1,
    "test": 0.2,
}


# --------------------------------------------------------------------------- #
# Split container
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Split:
    """An assignment of account identifiers to roles.

    The constructor enforces the central invariant: no identifier appears in two
    roles, and none appears twice within a role. A ``Split`` object that exists
    is therefore leakage-free by construction.

    Attributes:
        name: Unique name, for example ``"kfold_r0_f3"``.
        strategy: ``"kfold"``, ``"temporal"`` or a derived strategy.
        roles: Mapping from role name to a sorted tuple of identifiers.
        params: JSON-serialisable parameters that generated the split.
    """

    name: str
    strategy: str
    roles: Mapping[str, tuple[str, ...]]
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalised: dict[str, tuple[str, ...]] = {}
        owner: dict[str, str] = {}
        for role, members in self.roles.items():
            ids = tuple(sorted(_canonical_id(m) for m in members))
            for account in ids:
                if account in owner:
                    raise ValueError(
                        f"split '{self.name}': identifier {account!r} appears in both "
                        f"'{owner[account]}' and '{role}'"
                    )
                owner[account] = role
            normalised[str(role)] = ids
        missing = [role for role in ROLES if role not in normalised]
        if missing:
            raise ValueError(f"split '{self.name}': missing roles {missing}")
        unknown = [role for role in normalised if role not in (*ROLES, OOD_ROLE)]
        if unknown:
            raise ValueError(f"split '{self.name}': unknown roles {unknown}")
        if not self.name or not self.strategy:
            raise ValueError("split name and strategy must be non-empty")
        # Validate serialisability now, so that saving can never fail later.
        canonical_json(dict(self.params))
        ordered = {role: normalised[role] for role in (*ROLES, OOD_ROLE) if role in normalised}
        object.__setattr__(self, "roles", ordered)
        object.__setattr__(self, "params", dict(self.params))

    # -- access ------------------------------------------------------------- #

    def ids(self, role: str) -> tuple[str, ...]:
        """Return the sorted identifiers assigned to ``role``."""
        if role not in self.roles:
            raise KeyError(f"split '{self.name}' has no role '{role}'")
        return self.roles[role]

    def positions(self, role: str, id_order: Ids) -> np.ndarray:
        """Return the row positions of ``role`` within the table ordered as ``id_order``.

        Args:
            role: Role name.
            id_order: Identifiers in the row order of the caller's table.

        Returns:
            Sorted ``int64`` array of row positions.

        Raises:
            KeyError: If an identifier of the role is absent from ``id_order``.
            ValueError: If ``id_order`` contains duplicates.
        """
        lookup = {account: pos for pos, account in enumerate(_canonical_ids(id_order))}
        try:
            positions = [lookup[account] for account in self.ids(role)]
        except KeyError as err:
            raise KeyError(
                f"split '{self.name}': identifier {err.args[0]!r} of role '{role}' "
                "is not in id_order"
            ) from None
        return np.sort(np.asarray(positions, dtype=np.int64))

    def sizes(self) -> dict[str, int]:
        """Return the number of identifiers in each role."""
        return {role: len(members) for role, members in self.roles.items()}

    # -- provenance --------------------------------------------------------- #

    @property
    def fingerprint(self) -> str:
        """SHA-256 digest of the complete role assignment."""
        return sha256_json({role: list(members) for role, members in self.roles.items()})

    @property
    def test_fingerprint(self) -> str:
        """SHA-256 digest of the test membership; logged with every result."""
        return sha256_ids(self.roles["test"])

    # -- validation --------------------------------------------------------- #

    def check_universe(self, ids: Ids, *, exhaustive: bool = True) -> None:
        """Check the split against the full set of labelled identifiers.

        Args:
            ids: All labelled identifiers.
            exhaustive: If true, every identifier must be assigned to a role.

        Raises:
            ValueError: If the split uses an unknown identifier, or if
                ``exhaustive`` is set and an identifier is unassigned.
        """
        universe = set(_canonical_ids(ids))
        assigned = {account for members in self.roles.values() for account in members}
        extra = assigned - universe
        if extra:
            raise ValueError(
                f"split '{self.name}': {len(extra)} identifiers are not in the dataset, "
                f"e.g. {sorted(extra)[:3]}"
            )
        if exhaustive:
            unassigned = universe - assigned
            if unassigned:
                raise ValueError(
                    f"split '{self.name}': {len(unassigned)} identifiers are unassigned, "
                    f"e.g. {sorted(unassigned)[:3]}"
                )

    # -- serialisation ------------------------------------------------------ #

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation, including fingerprints."""
        return {
            "name": self.name,
            "strategy": self.strategy,
            "params": dict(self.params),
            "sizes": self.sizes(),
            "fingerprint": self.fingerprint,
            "test_fingerprint": self.test_fingerprint,
            "roles": {role: list(members) for role, members in self.roles.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Split:
        """Rebuild a split and verify its stored fingerprint, if present."""
        split = cls(
            name=str(data["name"]),
            strategy=str(data["strategy"]),
            roles={role: tuple(members) for role, members in data["roles"].items()},
            params=dict(data.get("params", {})),
        )
        stored = data.get("fingerprint")
        if stored is not None and stored != split.fingerprint:
            raise ValueError(
                f"split '{split.name}': stored fingerprint does not match its contents; "
                "the split file was modified after it was written"
            )
        return split


# --------------------------------------------------------------------------- #
# Input normalisation
# --------------------------------------------------------------------------- #


def _prepare(
    ids: Ids,
    labels: ArrayLike,
    *extra: ArrayLike | None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray | None]]:
    """Validate the inputs and return them sorted by canonical identifier."""
    canonical = np.asarray(_canonical_ids(ids), dtype=object)
    label_array = np.asarray(labels)
    if label_array.ndim != 1 or len(label_array) != len(canonical):
        raise ValueError("labels must be one-dimensional and aligned with ids")
    if len(canonical) == 0:
        raise ValueError("at least one identifier is required")
    order = np.argsort(canonical, kind="stable")
    extras: list[np.ndarray | None] = []
    for values in extra:
        if values is None:
            extras.append(None)
            continue
        array = np.asarray(values)
        if array.ndim != 1 or len(array) != len(canonical):
            raise ValueError("every per-account array must be one-dimensional and aligned with ids")
        extras.append(array[order])
    return canonical[order], label_array[order], extras


def _label_lookup(ids: Ids, labels: ArrayLike) -> dict[str, Any]:
    canonical, label_array, _ = _prepare(ids, labels)
    return dict(zip(canonical.tolist(), label_array.tolist(), strict=True))


def _fold_assignment(
    labels: np.ndarray,
    groups: np.ndarray | None,
    n_splits: int,
    seed: int,
    context: str,
) -> np.ndarray:
    """Assign every sample to one of ``n_splits`` stratified folds."""
    classes, counts = np.unique(labels, return_counts=True)
    if counts.min() < n_splits:
        smallest = _to_json_scalar(classes[int(np.argmin(counts))])
        raise ValueError(
            f"{context}: class {smallest!r} has {int(counts.min())} accounts, fewer than the "
            f"{n_splits} folds requested; reduce the number of folds/parts or merge the class"
        )
    placeholder = np.zeros((len(labels), 1))
    if groups is None:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iterator = splitter.split(placeholder, labels)
    else:
        if len(np.unique(groups)) < n_splits:
            raise ValueError(
                f"{context}: {len(np.unique(groups))} groups cannot fill {n_splits} folds"
            )
        grouped = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iterator = grouped.split(placeholder, labels, groups)
    fold = np.full(len(labels), -1, dtype=np.int64)
    for index, (_, held_out) in enumerate(iterator):
        fold[held_out] = index
    if (fold < 0).any():  # pragma: no cover - guards against a scikit-learn regression
        raise RuntimeError(f"{context}: fold assignment is incomplete")
    return fold


# --------------------------------------------------------------------------- #
# Protocol 1: stratified K-fold cross-fitting
# --------------------------------------------------------------------------- #


def make_kfold_splits(
    ids: Ids,
    labels: ArrayLike,
    *,
    n_folds: int = 5,
    n_repeats: int = 1,
    inner_parts: Mapping[str, int] | None = None,
    seed: int = 0,
    groups: ArrayLike | None = None,
) -> list[Split]:
    """Build repeated, stratified K-fold cross-fitting splits.

    In every repetition the accounts are partitioned into ``n_folds`` stratified
    folds. Each fold serves once as ``test``. The remaining accounts are
    partitioned again into ``sum(inner_parts.values())`` stratified parts, which
    are distributed over ``train``, ``val``, ``calib`` and ``thresh`` according to
    ``inner_parts``.

    With the defaults (5 folds; parts 5:1:1:1) the role proportions are
    50 % train, 10 % val, 10 % calib, 10 % thresh and 20 % test.

    Args:
        ids: Unique account identifiers.
        labels: Class label of each account.
        n_folds: Number of outer folds (at least 2).
        n_repeats: Number of repetitions with independent shuffles.
        inner_parts: Number of inner parts given to each fitting role; every
            role in :data:`FIT_ROLES` needs at least one part.
        seed: Base seed; outer and inner shuffles use streams derived from it.
        groups: Optional group label per account. Accounts sharing a group are
            always placed in the same role. Stratification is then approximate.

    Returns:
        ``n_repeats * n_folds`` splits named ``kfold_r{repeat}_f{fold}``.

    Raises:
        ValueError: On invalid arguments, or if a class is too small to be
            represented in every fold and part.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    parts = dict(_DEFAULT_INNER_PARTS if inner_parts is None else inner_parts)
    if set(parts) != set(FIT_ROLES):
        raise ValueError(f"inner_parts must have exactly the keys {FIT_ROLES}")
    for role, value in parts.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"inner_parts['{role}'] must be a positive integer")
    n_inner = sum(parts.values())

    sorted_ids, sorted_labels, (sorted_groups,) = _prepare(ids, labels, groups)
    role_of_part = np.asarray(
        [role for role in FIT_ROLES for _ in range(parts[role])], dtype=object
    )

    splits: list[Split] = []
    for repeat in range(n_repeats):
        outer = _fold_assignment(
            sorted_labels,
            sorted_groups,
            n_folds,
            derive_seed(seed, "kfold-outer", repeat),
            context=f"outer folds (repeat {repeat})",
        )
        for fold in range(n_folds):
            rest = np.flatnonzero(outer != fold)
            inner = _fold_assignment(
                sorted_labels[rest],
                None if sorted_groups is None else sorted_groups[rest],
                n_inner,
                derive_seed(seed, "kfold-inner", repeat, fold),
                context=f"inner parts (repeat {repeat}, fold {fold})",
            )
            roles: dict[str, tuple[str, ...]] = {"test": tuple(sorted_ids[outer == fold].tolist())}
            rest_roles = role_of_part[inner]
            for role in FIT_ROLES:
                roles[role] = tuple(sorted_ids[rest[rest_roles == role]].tolist())
            splits.append(
                Split(
                    name=f"kfold_r{repeat}_f{fold}",
                    strategy="kfold",
                    roles=roles,
                    params={
                        "seed": int(seed),
                        "n_folds": int(n_folds),
                        "n_repeats": int(n_repeats),
                        "inner_parts": {role: int(parts[role]) for role in FIT_ROLES},
                        "repeat": repeat,
                        "fold": fold,
                        "grouped": sorted_groups is not None,
                    },
                )
            )

    assert_cross_fitted(splits, sorted_ids.tolist())
    for split in splits:
        counts = class_counts(split, sorted_ids.tolist(), sorted_labels.tolist())
        absent = {
            role: [label for label, count in per_class.items() if count == 0]
            for role, per_class in counts.items()
        }
        absent = {role: classes for role, classes in absent.items() if classes}
        if absent:
            raise ValueError(
                f"split '{split.name}': classes missing from roles {absent}; "
                "the groups are too large for this number of folds/parts"
            )
    if sorted_groups is not None:
        group_of = dict(zip(sorted_ids.tolist(), sorted_groups.tolist(), strict=True))
        for split in splits:
            _assert_groups_intact(split, group_of)
    return splits


def assert_cross_fitted(splits: Sequence[Split], ids: Ids) -> None:
    """Check that K-fold splits form a valid cross-fitting scheme.

    Within every repetition, each identifier must be assigned in every split and
    must be a test identifier in exactly one of them.

    Raises:
        ValueError: If the check fails.
    """
    universe = sorted(_canonical_ids(ids))
    by_repeat: dict[int, list[Split]] = {}
    for split in splits:
        if split.strategy != "kfold":
            raise ValueError(f"split '{split.name}' is not a k-fold split")
        split.check_universe(universe, exhaustive=True)
        by_repeat.setdefault(int(split.params["repeat"]), []).append(split)
    for repeat, members in by_repeat.items():
        tested = sorted(account for split in members for account in split.ids("test"))
        if tested != universe:
            raise ValueError(
                f"repeat {repeat}: the test folds do not partition the dataset "
                f"({len(tested)} test assignments for {len(universe)} accounts)"
            )


def _assert_groups_intact(split: Split, group_of: Mapping[str, Any]) -> None:
    owner: dict[Any, str] = {}
    for role, members in split.roles.items():
        for account in members:
            group = group_of[account]
            if owner.setdefault(group, role) != role:
                raise ValueError(
                    f"split '{split.name}': group {group!r} is spread over "
                    f"'{owner[group]}' and '{role}'"
                )


# --------------------------------------------------------------------------- #
# Protocol 2: chronological split
# --------------------------------------------------------------------------- #


def make_temporal_split(
    ids: Ids,
    labels: ArrayLike,
    times: ArrayLike,
    *,
    fractions: Mapping[str, float] | None = None,
    min_per_class: int = 1,
    name: str = "temporal",
) -> Split:
    """Build one chronological split: train < val < calib < thresh < test.

    Accounts are ordered by their reference time (ties broken by identifier) and
    cut into consecutive blocks. Every account used for fitting or selection is
    therefore no later than every test account, which is the situation of a
    deployed system.

    The reference time must be available at prediction time and must not depend
    on the label (for example, the time of the account's first transaction).

    Args:
        ids: Unique account identifiers.
        labels: Class label of each account.
        times: Finite reference time of each account, in any monotone unit.
        fractions: Fraction of accounts per role; must sum to one. Defaults to
            50/10/10/10/20 %.
        min_per_class: Minimum number of accounts of every class required in
            every role. Set to 0 to accept roles in which a class is absent.
        name: Name of the split.

    Raises:
        ValueError: On invalid arguments, or if a role has fewer than
            ``min_per_class`` accounts of some class. The message lists the
            per-role class counts so the cut points can be adjusted.
    """
    shares = dict(_DEFAULT_FRACTIONS if fractions is None else fractions)
    if set(shares) != set(ROLES):
        raise ValueError(f"fractions must have exactly the keys {ROLES}")
    values = np.asarray([float(shares[role]) for role in ROLES])
    if not np.all(np.isfinite(values)) or (values <= 0).any():
        raise ValueError("fractions must be positive and finite")
    if not math.isclose(float(values.sum()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"fractions must sum to 1, got {float(values.sum()):.6f}")
    if min_per_class < 0:
        raise ValueError("min_per_class must be non-negative")

    sorted_ids, sorted_labels, (time_array,) = _prepare(ids, labels, times)
    assert time_array is not None
    # NaT converts to a large finite float and would silently sort first.
    if np.issubdtype(time_array.dtype, np.datetime64) and np.isnat(time_array).any():
        raise ValueError("times must not contain NaT")
    try:
        time_values = time_array.astype(np.float64)
    except (TypeError, ValueError) as err:
        raise ValueError("times must be numeric") from err
    if not np.all(np.isfinite(time_values)):
        raise ValueError("times must be finite")

    # Stable sort on time; the input is already sorted by identifier, so ties in
    # time are broken by identifier and the result is deterministic.
    order = np.argsort(time_values, kind="stable")
    n = len(order)
    edges = np.rint(np.cumsum(values) * n).astype(np.int64)
    edges[-1] = n
    starts = np.concatenate(([0], edges[:-1]))
    if (edges - starts <= 0).any():
        raise ValueError(f"{n} accounts are too few for the requested fractions")

    roles: dict[str, tuple[str, ...]] = {}
    boundaries: dict[str, list[float]] = {}
    for role, start, stop in zip(ROLES, starts.tolist(), edges.tolist(), strict=True):
        block = order[start:stop]
        roles[role] = tuple(sorted_ids[block].tolist())
        boundaries[role] = [float(time_values[block].min()), float(time_values[block].max())]

    split = Split(
        name=name,
        strategy="temporal",
        roles=roles,
        params={
            "fractions": {role: float(shares[role]) for role in ROLES},
            "min_per_class": int(min_per_class),
            "time_range": boundaries,
        },
    )

    counts = class_counts(split, sorted_ids.tolist(), sorted_labels.tolist())
    short = {
        role: {label: count for label, count in per_class.items() if count < min_per_class}
        for role, per_class in counts.items()
    }
    short = {role: per_class for role, per_class in short.items() if per_class}
    if short:
        raise ValueError(
            f"temporal split '{name}': classes below min_per_class={min_per_class}: {short}. "
            f"Per-role class counts: {counts}"
        )
    return split


# --------------------------------------------------------------------------- #
# Derived splits for the uncertainty-validation experiments
# --------------------------------------------------------------------------- #


def leave_one_class_out(
    split: Split,
    ids: Ids,
    labels: ArrayLike,
    held_out: Any,
) -> Split:
    """Withhold one class from all fitting and expose it as out-of-distribution.

    Every account of class ``held_out`` is removed from the five roles and placed
    in the role :data:`OOD_ROLE`. A model trained on the result has never seen the
    class, so its accounts are genuinely unknown at test time: epistemic
    uncertainty should separate them from the remaining ``test`` accounts.
    """
    lookup = _label_lookup(ids, labels)
    split.check_universe(list(lookup), exhaustive=False)
    if OOD_ROLE in split.roles:
        raise ValueError(f"split '{split.name}' already has a withheld class")
    withheld = tuple(sorted(account for account, label in lookup.items() if label == held_out))
    if not withheld:
        raise ValueError(f"class {held_out!r} does not occur in labels")
    roles = {
        role: tuple(account for account in split.ids(role) if lookup[account] != held_out)
        for role in ROLES
    }
    empty = [role for role, members in roles.items() if not members]
    if empty:
        raise ValueError(f"withholding class {held_out!r} leaves roles {empty} empty")
    roles[OOD_ROLE] = withheld
    return Split(
        name=f"{split.name}_loco_{held_out}",
        strategy=f"{split.strategy}+loco",
        roles=roles,
        params={
            **split.params,
            "held_out_class": _to_json_scalar(held_out),
            "parent_fingerprint": split.fingerprint,
        },
    )


def subsample_train(
    split: Split,
    ids: Ids,
    labels: ArrayLike,
    fraction: float,
    *,
    seed: int = 0,
) -> Split:
    """Keep a class-stratified fraction of the training accounts.

    All other roles are unchanged, so models trained on different fractions are
    evaluated on identical accounts. For a fixed ``seed`` the subsets are nested:
    the accounts kept at a smaller fraction are a subset of those kept at any
    larger fraction. At least one account per class is always kept.

    Args:
        split: Parent split.
        ids: All labelled identifiers.
        labels: Class label of each identifier.
        fraction: Fraction of each class's training accounts to keep, in (0, 1].
        seed: Base seed of the per-class permutations.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    lookup = _label_lookup(ids, labels)
    split.check_universe(list(lookup), exhaustive=False)

    by_class: dict[Any, list[str]] = {}
    for account in split.ids("train"):  # sorted, hence deterministic
        by_class.setdefault(lookup[account], []).append(account)

    kept: list[str] = []
    for label in sorted(by_class, key=str):
        members = by_class[label]
        rng = make_rng(seed, "subsample-train", split.fingerprint, str(label))
        permutation = rng.permutation(len(members))
        # The small epsilon stops binary rounding (0.07 * 100 = 7.000000000000001)
        # from keeping one account too many.
        n_keep = max(1, math.ceil(fraction * len(members) - 1e-9))
        kept.extend(members[index] for index in permutation[:n_keep].tolist())

    roles = {role: split.ids(role) for role in split.roles}
    roles["train"] = tuple(kept)
    return Split(
        name=f"{split.name}_trainfrac{fraction:g}",
        strategy=f"{split.strategy}+subsample",
        roles=roles,
        params={
            **split.params,
            "train_fraction": float(fraction),
            "subsample_seed": int(seed),
            "parent_fingerprint": split.fingerprint,
        },
    )


# --------------------------------------------------------------------------- #
# Reporting and persistence
# --------------------------------------------------------------------------- #


def class_counts(
    split: Split,
    ids: Ids,
    labels: ArrayLike,
) -> dict[str, dict[str, int]]:
    """Return the number of accounts of every class in every role.

    Classes are reported under ``str(label)``; classes absent from a role are
    listed with a count of zero.
    """
    lookup = _label_lookup(ids, labels)
    split.check_universe(list(lookup), exhaustive=False)
    names = sorted({str(label) for label in lookup.values()})
    table: dict[str, dict[str, int]] = {}
    for role, members in split.roles.items():
        row = dict.fromkeys(names, 0)
        for account in members:
            row[str(lookup[account])] += 1
        table[role] = row
    return table


def save_splits(splits: Sequence[Split], path: str | Path) -> str:
    """Write splits to a JSON file and return the SHA-256 digest of that file.

    The file is written to a temporary name and moved into place, so an
    interrupted run cannot leave a truncated split file behind.

    Raises:
        ValueError: If no split is given or two splits share a name.
    """
    if not splits:
        raise ValueError("at least one split is required")
    names = [split.name for split in splits]
    if len(set(names)) != len(names):
        raise ValueError("split names must be unique")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "splits": [split.to_dict() for split in splits],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return sha256_file(target)


def load_splits(path: str | Path) -> dict[str, Split]:
    """Load splits written by :func:`save_splits`, keyed by name.

    Every split is re-validated (disjoint roles) and its stored fingerprint is
    compared with its contents.

    Raises:
        ValueError: On an unsupported schema, duplicate names, overlapping
            roles, or a fingerprint mismatch.
    """
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    version = payload.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"unsupported split schema version {version!r}")
    loaded: dict[str, Split] = {}
    for entry in payload["splits"]:
        split = Split.from_dict(entry)
        if split.name in loaded:
            raise ValueError(f"duplicate split name '{split.name}' in {path}")
        loaded[split.name] = split
    return loaded


def _to_json_scalar(value: Any) -> Any:
    """Convert a NumPy scalar label to the matching Python scalar."""
    return value.item() if isinstance(value, np.generic) else value
