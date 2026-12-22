"""Generate one immutable offline ConsMGGPO trajectory per study cell and seed."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import multiprocessing as mp
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gotacc.configs.schema import BackendConfig, MetaConfig, OptimizerConfig, RuntimeConfig, TaskConfig
from gotacc.runners.task_runner import run_task

PROBLEMS = ("zdt1", "zdt2", "dtlz2", "constrained")
DIMENSIONS = (4, 8, 12, 16)
BATCHES = (4, 8, 16, 32)
DEFAULT_ROOT = Path("runs/movement_v11")


@dataclass(frozen=True)
class Case:
    problem: str
    dim: int
    batch: int
    seed: int
    generations: int = 20

    @property
    def key(self):
        return f"{self.problem}_d{self.dim}_b{self.batch}_s{self.seed}_g{self.generations}"

    @property
    def reference(self):
        if self.problem.startswith("zdt"):
            return [1.1, 11.]
        if self.problem == "dtlz2":
            return [5., 5.]
        return [1., 1.]

    def evaluate(self, x):
        """Two minimized objectives on the unit box. Only the last task has constraints."""
        x = np.atleast_2d(x)
        a = x[:, 0]
        if self.problem in ("zdt1", "zdt2"):
            g = 1 + 9 * x[:, 1:].mean(axis=1)
            ratio = a / g
            h = np.sqrt(ratio) if self.problem == "zdt1" else ratio**2
            return np.column_stack((a, g * (1 - h)))
        if self.problem == "dtlz2":
            r = 1 + ((x[:, 1:] - 0.5) ** 2).sum(axis=1)
            return np.column_stack((r * np.cos(a * np.pi / 2), r * np.sin(a * np.pi / 2)))
        if self.problem != "constrained":
            raise ValueError(self.problem)
        y = np.column_stack([((x - center) ** 2).mean(axis=1) for center in (0.2, 0.8)])
        c = np.column_stack((x.mean(axis=1) - 0.6, x[:, 0] - x[:, 1] - 0.2))
        return y, c


def task_config(case: Case) -> TaskConfig:
    return TaskConfig(
        meta=MetaConfig(case.key),
        backend=BackendConfig("offline", [[0., 1.]] * case.dim, "absolute", {
            "func": case.evaluate, "combine_mode": "vector", "x0": [0.5] * case.dim,
        }),
        optimizer=OptimizerConfig("consmggpo", {
            "n_objectives": 2, "maximize": False, "device": "cpu", "random_state": case.seed,
            "constraint_bounds": [(None, 0.)] * 2 if case.problem == "constrained" else None,
            "ref_point": case.reference, "pop_size": case.batch, "evals_per_gen": case.batch,
            "n_generations": case.generations, "gp_history_max": 8, "gp_restarts": 1,
            "m1": 2, "m2": 2, "verbose": False,
        }),
        runtime=RuntimeConfig(save_history=False, set_best=False, verbose=False,
                              restore_initial_on_error=False, restore_initial_on_keyboard_interrupt=False),
    )


def cases(seeds=30, generations=20):
    return [Case(p, d, b, s, generations) for s, b, d, p in
            itertools.product(range(seeds), reversed(BATCHES), reversed(DIMENSIONS), PROBLEMS)]


def generate(job):
    case, root, stamp = job
    path = root / (case.key + ".npz")
    if path.exists():
        with np.load(path) as cache:
            if cache["stamp"].item() != stamp:
                raise ValueError(f"Source or environment changed. Use a new --root for {case.key}")
        return 0.
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from botorch.exceptions.errors import ModelFittingError
        for restarts in (1, 2, 4):
            cfg = task_config(case)
            cfg.optimizer.kwargs["gp_restarts"] = restarts
            try:
                opt = run_task(cfg).optimizer
                break
            except ModelFittingError:
                if restarts == 4:
                    raise
                print(f"Retrying {case.key} after {restarts} GP attempt(s)", flush=True)
    n = case.batch * (case.generations + 1)
    x, y = opt.history_X, -opt.history_Y
    c = opt.history_C if opt.has_constraints else np.empty((n, 0))
    if x.shape != (n, case.dim) or y.shape != (n, 2) or c.shape[0] != n:
        raise ValueError(f"Unexpected optimizer shapes for {case.key}")
    hv = np.asarray(opt.hypervolume_history)
    if len(hv) != case.generations + 1 or not all(np.isfinite(z).all() for z in (x, y, c, hv)):
        raise ValueError(f"Invalid trajectory for {case.key}")
    counts = Counter(w.category.__name__ for w in caught)
    elapsed = time.perf_counter() - started
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, stamp=stamp, x=x, y=y, c=c, feasible=opt.history_feasible,
                        status=opt.history_status, hv=hv, seconds=elapsed, restarts=restarts,
                        warning_types=list(counts), warning_counts=list(counts.values()))
    tmp.replace(path)
    return elapsed


def checked_generate(job):
    try:
        return generate(job)
    except Exception as exc:
        print(f"FAILED {job[0].key}: {exc!r}", flush=True)
        return None


def fingerprint():
    import botorch
    import gpytorch
    import scipy
    import torch
    from gotacc.algorithms.multi_objective import consmggpo
    from gotacc.interfaces import factory
    from gotacc.runners import task_runner

    versions = (sys.version, np.__version__, scipy.__version__, torch.__version__,
                botorch.__version__, gpytorch.__version__)
    digest = hashlib.sha256(repr(versions).encode())
    for path in (__file__, consmggpo.__file__, factory.__file__, task_runner.__file__):
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--generations", type=int, default=20)
    args = parser.parse_args()
    if min(args.workers, args.seeds, args.generations) < 1:
        parser.error("workers, seeds and generations must be positive")
    return args


def main():
    args = arguments()
    stamp = fingerprint()
    root = args.root / "trajectories"
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(case, root, stamp) for case in cases(args.seeds, args.generations)]
    t0 = time.monotonic()
    skipped = failed = 0
    ctx = mp.get_context("fork" if sys.platform == "linux" else "spawn")
    with ctx.Pool(args.workers) as pool:
        for i, seconds in enumerate(pool.imap_unordered(checked_generate, jobs), 1):
            failed += seconds is None
            skipped += seconds == 0.
            if i == 1 or i % 16 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} trajectories ({skipped} cached) in {time.monotonic()-t0:.1f}s",
                      flush=True)

    if failed:
        raise SystemExit(f"{failed} trajectories failed")


if __name__ == "__main__":
    main()
