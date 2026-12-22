"""Keep append-only movement events separate from files rewritten by a task."""

from datetime import datetime
from pathlib import Path

from gotacc.configs.schema import TaskConfig
from gotacc.interfaces.optimizer_capabilities import OPTIMIZER_CAPABILITIES


_DISPLAY_ONLY = {"mopso", "nsga2"}


def _optimizer_name(task: TaskConfig) -> str:
    name = task.optimizer.name.lower()
    return next((key for key, spec in OPTIMIZER_CAPABILITIES.items() if name in spec.aliases), name)


def default_plot_path(task: TaskConfig) -> str | None:
    """Use the optimizer's filename convention, fixed before the first evaluation."""
    name = _optimizer_name(task)
    if name in _DISPLAY_ONLY:
        return None
    prefix = {"consbo": "bo", "consmobo": "mobo", "consmggpo": "mggpo"}.get(name, name)
    return f"save/{prefix}_{datetime.now():%Y%m%d%H%M}.png"


def _history_suffixes(task: TaskConfig):
    # Mirror the extra files written by the built-in save_history methods.
    name = _optimizer_name(task)
    if name in {"bo", "consbo", "turbo", "consmggpo_so", "mobo", "consmobo", "consmggpo"}:
        yield "_meta.txt"
    if name in {"mggpo_so", "consmggpo_so"}:
        yield "_best.dat"
    if name in {"mobo", "consmobo", "consmggpo", "mopso", "nsga2", "mggpo"}:
        yield "_pareto.dat"
        yield "_hv.dat" if name == "mggpo" else "_hypervolume.dat"
    if name == "mggpo" and int(task.optimizer.kwargs.get("n_constraints", 0)) > 0:
        yield "_constraints.dat"


def check_movement_log(task: TaskConfig, movement_log: Path, *, sample_log=None) -> None:
    """Check configured outputs before opening a backend or touching the log."""
    resolved = movement_log.resolve()
    if resolved.is_dir():
        raise ValueError(f"movement_log must be a file: {movement_log}")

    def check(field, path):
        other = Path(path).resolve()
        # Neither output file can serve as the other's parent directory.
        if (
            resolved.is_relative_to(other)
            or other.is_relative_to(resolved)
            or (resolved.exists() and other.exists() and resolved.samefile(other))
        ):
            raise ValueError(
                f"movement_log conflicts with {field} at {path}. "
                f"Choose separate output files (current movement_log: {movement_log})."
            )

    if sample_log is not None:
        check("backend.kwargs.log_path", sample_log)
    runtime = task.runtime
    if runtime.save_history and runtime.history_path:
        history = str(runtime.history_path)
        check("runtime.history_path", history)
        for suffix in _history_suffixes(task):
            check("runtime.history_path output", history.replace(".dat", suffix))
    if runtime.plot_convergence and runtime.plot_path and _optimizer_name(task) not in _DISPLAY_ONLY:
        check("runtime.plot_path", runtime.plot_path)
        if not Path(runtime.plot_path).suffix:
            from matplotlib import rcParams

            check("runtime.plot_path", f"{str(runtime.plot_path).rstrip('.')}.{rcParams['savefig.format']}")
