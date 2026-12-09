"""Latency and throughput of trained models (Reviewer 1, comment 2.4).

Two quantities are measured on the accounts of a run's test role:

``latency``     wall-clock time to score one account on its own, as an analyst
                querying a single address would experience it. Split into
                *preparation* (feature scaling and tensor construction) and
                *inference* (``S`` stochastic forward passes, run one after the
                other), for each ``S`` in ``passes``. Reported as median, 95th
                percentile and mean in milliseconds, after warm-up.
``throughput``  accounts scored per second when the test role is processed in
                batches of ``batch_size`` with ``S`` passes, as in a periodic
                screening job.

Not included: retrieving transactions from a node or an indexer and building the
subgraph. The public benchmark ships pre-built subgraphs, so that step cannot be
measured here; it dominates in deployment and must be reported separately when
the system runs on live chain data.

Command line::

    python -m ethau.efficiency --run-dir results/ethau_static/grouped/kfold_r0_f0/seed0 \\
        --dataset data/public/dataset.npz --splits data/public/splits_grouped.json \\
        --passes 1 5 10 30 --out results/latency_ethau.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Batch

from ethau.data.graphs import GraphDataset, load_dataset
from ethau.data.splits import Split, load_splits
from ethau.models.data import make_loader, to_data
from ethau.models.inference import predict_logits
from ethau.reinfer import LoadedRun, load_run

__all__ = ["benchmark", "environment"]


def environment(device: torch.device) -> dict[str, Any]:
    """Hardware and software description to store with the timings."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "device": str(device),
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def _stats(milliseconds: list[float]) -> dict[str, float]:
    values = np.asarray(milliseconds)
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "mean_ms": float(values.mean()),
    }


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark(
    run: LoadedRun,
    dataset: GraphDataset,
    split: Split,
    *,
    passes: Sequence[int] = (1, 5, 10, 30),
    n_accounts: int = 200,
    n_warmup: int = 10,
    batch_size: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure single-account latency and batch throughput of a restored run.

    Args:
        run: The restored model (see :func:`ethau.reinfer.load_run`).
        dataset: Its dataset.
        split: Its split; the ``test`` role is used.
        passes: Numbers of stochastic passes to time. With no source of
            randomness configured, every pass count runs one deterministic pass.
        n_accounts: Accounts timed for the latency (the first of the test role).
        n_warmup: Untimed accounts processed first.
        batch_size: Batch size of the throughput measurement.
        seed: Seed of the random numbers of the passes.

    Returns:
        ``latency`` and ``throughput`` per number of passes, the sources of
        randomness, the number of parameters and the environment.
    """
    if not passes or min(passes) < 1 or n_accounts < 1 or n_warmup < 0 or batch_size < 1:
        raise ValueError(
            "passes, n_accounts and batch_size must be positive; n_warmup non-negative"
        )
    graphs = list(dataset.select(split.ids("test")))
    timed = graphs[:n_accounts]
    model, device, sources = run.model, run.device, run.config.mc.sources
    torch.manual_seed(seed)

    def score(graph: Any, n_passes: int) -> tuple[float, float]:
        started = time.perf_counter()
        batch = Batch.from_data_list([to_data(graph, run.scaler, run.class_index)]).to(device)
        _synchronise(device)
        prepared = time.perf_counter()
        model.eval()
        model.set_mc_sources(sources)
        for _ in range(n_passes if sources else 1):
            model(batch)
        _synchronise(device)
        finished = time.perf_counter()
        return 1000 * (prepared - started), 1000 * (finished - prepared)

    for graph in graphs[:n_warmup]:
        score(graph, max(passes))

    latency: dict[str, Any] = {}
    throughput: dict[str, Any] = {}
    for n_passes in passes:
        preparation, inference = [], []
        for graph in timed:
            prepare_ms, infer_ms = score(graph, n_passes)
            preparation.append(prepare_ms)
            inference.append(infer_ms)
        total = [a + b for a, b in zip(preparation, inference, strict=True)]
        latency[str(n_passes)] = {
            "preparation": _stats(preparation),
            "inference": _stats(inference),
            "total": _stats(total),
            "n_accounts": len(timed),
        }
        started = time.perf_counter()
        loader = make_loader(graphs, run.scaler, run.class_index, batch_size)
        predict_logits(model, loader, n_passes=n_passes, sources=sources, seed=seed, device=device)
        _synchronise(device)
        seconds = time.perf_counter() - started
        throughput[str(n_passes)] = {
            "accounts_per_second": len(graphs) / seconds,
            "seconds": seconds,
            "n_accounts": len(graphs),
            "batch_size": batch_size,
        }
    model.set_mc_sources(())
    return {
        "experiment": run.info["experiment"],
        "split": split.name,
        "mc_sources": list(sources),
        "n_parameters": model.n_parameters(),
        "latency": latency,
        "throughput": throughput,
        "environment": environment(device),
        "excluded": "transaction retrieval and subgraph construction",
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Latency and throughput of a trained run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--passes", type=int, nargs="+", default=[1, 5, 10, 30])
    parser.add_argument("--n-accounts", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    split = load_splits(args.splits)[args.run_dir.parent.name]
    run = load_run(args.run_dir, dataset, split, device=args.device)
    report = benchmark(
        run,
        dataset,
        split,
        passes=args.passes,
        n_accounts=args.n_accounts,
        batch_size=args.batch_size,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.out)
    for n_passes in args.passes:
        row = report["latency"][str(n_passes)]["total"]
        rate = report["throughput"][str(n_passes)]["accounts_per_second"]
        print(
            f"S={n_passes:3d}: single account median {row['median_ms']:.1f} ms "
            f"(p95 {row['p95_ms']:.1f} ms); batch throughput {rate:.0f} accounts/s"
        )


if __name__ == "__main__":
    main()
