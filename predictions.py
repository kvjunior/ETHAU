"""Per-account prediction store.

Every evaluated model writes one :class:`PredictionSet` per split and role: the
raw logits of all stochastic forward passes for every account, together with the
true labels and the provenance of the run. All metrics, tables and figures of
the paper are computed from these files and from nothing else, so each reported
number can be recomputed, audited and bootstrapped without retraining.

Storing logits rather than probabilities keeps the files independent of the
calibration method: calibrators are fitted and applied afterwards, on the roles
that are allowed to see them.

The on-disk format is a NumPy ``.npz`` archive without pickled objects.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ethau.data.splits import OOD_ROLE, ROLES, Split
from ethau.uncertainty.decomposition import probs_from_logits
from ethau.utils.hashing import canonical_json, sha256_file, sha256_json
from ethau.utils.ids import Ids, canonical_ids

__all__ = [
    "FORMAT_VERSION",
    "OOD_LABEL",
    "REQUIRED_META",
    "PredictionSet",
    "combine_members",
    "load_predictions",
    "pool_predictions",
    "save_predictions",
]

FORMAT_VERSION: int = 1
#: Label of an account whose true class is not among the model's classes.
OOD_LABEL: int = -1
#: Provenance fields every prediction set must carry.
REQUIRED_META: tuple[str, ...] = ("experiment", "split", "split_fingerprint", "model_seed")


@dataclass(frozen=True)
class PredictionSet:
    """Predictions of one model for the accounts of one role of one split.

    Attributes:
        ids: Canonical account identifiers, shape ``[N]``.
        labels: True class index into ``class_names``, shape ``[N]``;
            :data:`OOD_LABEL` for accounts of a class the model was not trained on.
        logits: Raw class scores of every stochastic pass, shape ``[S, N, C]``.
            A deterministic model has ``S = 1``.
        class_names: Names of the ``C`` classes, in logit column order.
        role: Role of the accounts in the split (``"test"``, ``"calib"``, ...).
        meta: Provenance; must contain the keys in :data:`REQUIRED_META`.
    """

    ids: np.ndarray
    labels: np.ndarray
    logits: np.ndarray
    class_names: tuple[str, ...]
    role: str
    meta: Mapping[str, Any]

    def __post_init__(self) -> None:
        ids = np.asarray(canonical_ids(np.asarray(self.ids).ravel().tolist()), dtype=str)
        logits = np.asarray(self.logits)
        if logits.ndim != 3:
            raise ValueError(f"logits must have shape [S, N, C], got {logits.shape}")
        if not np.issubdtype(logits.dtype, np.floating):
            raise ValueError("logits must be floating point")
        n_passes, n_accounts, n_classes = logits.shape
        if n_passes < 1 or n_accounts < 1 or n_classes < 2:
            raise ValueError(f"logits need S >= 1, N >= 1 and C >= 2, got shape {logits.shape}")
        if not np.all(np.isfinite(logits)):
            raise ValueError("logits must be finite")

        class_names = tuple(str(name) for name in self.class_names)
        if len(class_names) != n_classes or len(set(class_names)) != n_classes:
            raise ValueError(f"class_names must be {n_classes} distinct names")

        raw_labels = np.asarray(self.labels)
        if raw_labels.shape != (n_accounts,) or len(ids) != n_accounts:
            raise ValueError("ids and labels must have one entry per account")
        if not np.issubdtype(raw_labels.dtype, np.integer):
            raise ValueError("labels must be integer class indices")
        labels = raw_labels.astype(np.int64)
        if labels.min() < OOD_LABEL or labels.max() >= n_classes:
            raise ValueError(f"labels must lie in [{OOD_LABEL}, {n_classes - 1}]")

        role = str(self.role)
        if role not in (*ROLES, OOD_ROLE):
            raise ValueError(f"unknown role '{role}'")
        meta = dict(self.meta)
        missing = [key for key in REQUIRED_META if key not in meta]
        if missing:
            raise ValueError(f"meta lacks the required keys {missing}")
        canonical_json(meta)  # must be serialisable

        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "logits", logits.astype(np.float32, copy=False))
        object.__setattr__(self, "class_names", class_names)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "meta", meta)

    # -- shape -------------------------------------------------------------- #

    @property
    def n_passes(self) -> int:
        """Number of stochastic forward passes ``S``."""
        return int(self.logits.shape[0])

    @property
    def n_accounts(self) -> int:
        """Number of accounts ``N``."""
        return int(self.logits.shape[1])

    @property
    def n_classes(self) -> int:
        """Number of classes ``C``."""
        return int(self.logits.shape[2])

    # -- views -------------------------------------------------------------- #

    def probs(self) -> np.ndarray:
        """Uncalibrated class probabilities, shape ``[S, N, C]``, in double precision."""
        return probs_from_logits(self.logits)

    @property
    def is_ood(self) -> np.ndarray:
        """Boolean mask of the accounts whose true class the model does not know."""
        return np.asarray(self.labels == OOD_LABEL)

    def subset(self, mask: np.ndarray) -> PredictionSet:
        """Return the prediction set restricted to the accounts selected by ``mask``."""
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != (self.n_accounts,):
            raise ValueError("mask must be a boolean array with one entry per account")
        if not mask.any():
            raise ValueError("mask selects no account")
        return PredictionSet(
            ids=self.ids[mask],
            labels=self.labels[mask],
            logits=self.logits[:, mask, :],
            class_names=self.class_names,
            role=self.role,
            meta=self.meta,
        )

    def reorder(self, ids: Ids) -> PredictionSet:
        """Return the prediction set with its accounts in the order of ``ids``.

        Raises:
            ValueError: If ``ids`` is not a permutation of the stored identifiers.
        """
        wanted = canonical_ids(ids)
        position = {account: index for index, account in enumerate(self.ids.tolist())}
        if set(wanted) != set(position):
            raise ValueError("ids must be a permutation of the stored identifiers")
        order = np.asarray([position[account] for account in wanted], dtype=np.int64)
        return PredictionSet(
            ids=self.ids[order],
            labels=self.labels[order],
            logits=self.logits[:, order, :],
            class_names=self.class_names,
            role=self.role,
            meta=self.meta,
        )

    # -- provenance --------------------------------------------------------- #

    def check_against_split(self, split: Split) -> None:
        """Verify that these predictions belong to ``split`` and cover its role exactly.

        Raises:
            ValueError: If the split name or fingerprint in ``meta`` differs from
                ``split``, or if the accounts are not exactly those of the role.
        """
        if self.meta["split"] != split.name:
            raise ValueError(
                f"predictions were made for split '{self.meta['split']}', not '{split.name}'"
            )
        if self.meta["split_fingerprint"] != split.fingerprint:
            raise ValueError(
                f"split '{split.name}' has changed since the predictions were made "
                "(fingerprint mismatch)"
            )
        expected = set(split.ids(self.role))
        actual = set(self.ids.tolist())
        if actual != expected:
            raise ValueError(
                f"role '{self.role}' of split '{split.name}': predictions cover "
                f"{len(actual & expected)} of {len(expected)} accounts and contain "
                f"{len(actual - expected)} accounts outside the role"
            )


def save_predictions(predictions: PredictionSet, path: str | Path) -> str:
    """Write a prediction set to ``path`` (``.npz``) and return the file's SHA-256 digest.

    The file is written under a temporary name and moved into place.
    """
    target = Path(path)
    if target.suffix != ".npz":
        raise ValueError("prediction files must have the suffix .npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            format_version=np.asarray(FORMAT_VERSION, dtype=np.int64),
            ids=predictions.ids,
            labels=predictions.labels,
            logits=predictions.logits,
            class_names=np.asarray(predictions.class_names, dtype=str),
            role=np.asarray(predictions.role, dtype=str),
            meta=np.asarray(canonical_json(dict(predictions.meta)), dtype=str),
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return sha256_file(target)


def load_predictions(path: str | Path) -> PredictionSet:
    """Load and re-validate a prediction set written by :func:`save_predictions`."""
    with np.load(Path(path), allow_pickle=False) as archive:
        version = int(archive["format_version"])
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported prediction format version {version}")
        return PredictionSet(
            ids=archive["ids"],
            labels=archive["labels"],
            logits=archive["logits"],
            class_names=tuple(archive["class_names"].tolist()),
            role=str(archive["role"]),
            meta=json.loads(str(archive["meta"])),
        )


def pool_predictions(sets: Sequence[PredictionSet]) -> PredictionSet:
    """Concatenate the predictions of several folds into one set.

    Used to pool the out-of-fold test predictions of one cross-fitting
    repetition, so that metrics are computed once over all accounts.

    All sets must share the experiment, model seed, role, class names and number
    of passes, and no account may occur twice. The pooled set records the pooled
    splits in ``meta["pooled_from"]``; its ``split`` is ``"pooled"`` and its
    ``split_fingerprint`` is the digest of the member fingerprints.
    """
    if not sets:
        raise ValueError("at least one prediction set is required")
    first = sets[0]
    for other in sets[1:]:
        if other.class_names != first.class_names:
            raise ValueError("cannot pool predictions with different class names")
        if other.n_passes != first.n_passes:
            raise ValueError("cannot pool predictions with different numbers of passes")
        if other.role != first.role:
            raise ValueError("cannot pool predictions of different roles")
        for key in ("experiment", "model_seed"):
            if other.meta[key] != first.meta[key]:
                raise ValueError(f"cannot pool predictions with different '{key}'")
    members = [
        {"split": item.meta["split"], "split_fingerprint": item.meta["split_fingerprint"]}
        for item in sets
    ]
    if len({member["split"] for member in members}) != len(members):
        raise ValueError("cannot pool two prediction sets of the same split")
    # The constructor rejects duplicated identifiers, i.e. overlapping folds.
    return PredictionSet(
        ids=np.concatenate([item.ids for item in sets]),
        labels=np.concatenate([item.labels for item in sets]),
        logits=np.concatenate([item.logits for item in sets], axis=1),
        class_names=first.class_names,
        role=first.role,
        meta={
            "experiment": first.meta["experiment"],
            "model_seed": first.meta["model_seed"],
            "split": "pooled",
            "split_fingerprint": sha256_json(
                sorted(member["split_fingerprint"] for member in members)
            ),
            "pooled_from": members,
        },
    )


def combine_members(sets: Sequence[PredictionSet], experiment: str | None = None) -> PredictionSet:
    """Combine the predictions of independently trained models into one ensemble.

    The passes of all members are stacked along the pass axis, so the ensemble's
    mean prediction is the average of the members' predictive distributions and
    :func:`ethau.uncertainty.decomposition.decompose` attributes the members'
    disagreement to epistemic uncertainty (Lakshminarayanan et al., NeurIPS
    2017). Members with several passes contribute in proportion to their number
    of passes; use members with equal numbers of passes.

    All members must cover the same accounts in the same order, for the same
    role of the same split, with the same classes and different model seeds.

    Args:
        sets: Predictions of the members (at least two).
        experiment: Name of the ensemble; by default ``<member experiment>-ensemble``.

    Returns:
        A prediction set whose ``model_seed`` is ``"ensemble:<s1>+<s2>+..."`` and
        whose ``meta["members"]`` lists the seeds and pass counts.
    """
    if len(sets) < 2:
        raise ValueError("an ensemble needs at least two members")
    first = sets[0]
    for other in sets[1:]:
        if not np.array_equal(other.ids, first.ids) or not np.array_equal(
            other.labels, first.labels
        ):
            raise ValueError("ensemble members must cover the same accounts in the same order")
        if other.class_names != first.class_names or other.role != first.role:
            raise ValueError("ensemble members must share classes and role")
        for key in ("experiment", "split", "split_fingerprint"):
            if other.meta[key] != first.meta[key]:
                raise ValueError(f"ensemble members must share '{key}'")
        if other.meta.get("dataset_hash") != first.meta.get("dataset_hash"):
            raise ValueError("ensemble members were trained on different datasets")
    seeds = [item.meta["model_seed"] for item in sets]
    if len(set(map(str, seeds))) != len(seeds):
        raise ValueError("ensemble members must have distinct model seeds")
    meta = dict(first.meta)
    meta["experiment"] = experiment or f"{first.meta['experiment']}-ensemble"
    meta["model_seed"] = "ensemble:" + "+".join(str(seed) for seed in seeds)
    meta["members"] = [
        {"model_seed": item.meta["model_seed"], "n_passes": item.n_passes} for item in sets
    ]
    return PredictionSet(
        ids=first.ids,
        labels=first.labels,
        logits=np.concatenate([item.logits for item in sets], axis=0),
        class_names=first.class_names,
        role=first.role,
        meta=meta,
    )
