from __future__ import annotations

"""
Backend factory for GOTAcc.

当前只保留两条主链：
    1. EPICS backend
    2. offline backend

设计原则
--------
1. 不再支持 class_path 这种过渡期动态入口
2. backend 的选择只由 backend.type 决定
3. policy 由 backend.kwargs 中的显式字段控制
4. offline 保留最小可用封装，方便 benchmark / test function / 仿真目标
"""

import importlib
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from gotacc.configs.schema import TaskConfig
from gotacc.interfaces.base import ObjectiveBackend
from gotacc.interfaces.movement import MovementSession, check_batch_support
from gotacc.interfaces.movement_outputs import check_movement_log
from gotacc.interfaces.movement_planning import build_movement_policy
from gotacc.interfaces.epics_movement import MovementEpicsObjective, online_policy
from gotacc.interfaces.epics import (
    BaseConstraintPolicy,
    BaseObjectivePolicy,
    BaseWritePolicy,
    CompositeConstraintPolicy,
    CompositeObjectivePolicy,
    DeltaLinkWritePolicy,
    EpicsObjective,
)
from gotacc.interfaces.policies import POLICY_REGISTRY


# =============================================================================
# small utility
# =============================================================================
def import_string(path: str) -> Any:
    """
    Import object from a dotted path.

    支持两种写法：
        "package.module:object"
        "package.module.object"

    当前主要用于 offline backend 的 callable_path。
    """
    if ":" in path:
        module_name, attr_name = path.split(":", 1)
    else:
        module_name, attr_name = path.rsplit(".", 1)

    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


# =============================================================================
# offline backend: minimal callable wrapper
# =============================================================================
class CallableObjectiveBackend(ObjectiveBackend):
    """
    用普通 Python callable 构造一个最小 offline backend。

    适用场景
    --------
    - benchmark function
    - 离线测试函数
    - 简单仿真目标
    """

    def __init__(
        self,
        func: Callable[[np.ndarray], Any],
        x0: np.ndarray | Sequence[float] | None = None,
        movement_policy: dict | None = None,
        movement_log: str = "offline.movement.jsonl",
        variable_names: Sequence[str] | None = None,
    ) -> None:
        self.func = func
        self._x0 = None if x0 is None else np.asarray(x0, dtype=float)
        self.movement = None
        if movement_policy is not None:
            start = self.init_knob_value()
            names = [f"x{i}" for i in range(start.size)] if variable_names is None else variable_names
            policy = build_movement_policy(names, movement_policy)
            self._position = policy.point(start)
            self.movement = MovementSession(policy, lambda: self._position, np.asarray, movement_log)

    def init_knob_value(self) -> np.ndarray:
        """
        返回 offline 初始点。

        注意：
        若 backend.bounds_mode == "relative"，则必须提供 x0。
        若 bounds_mode == "absolute"，runner 即便不用 x0，也可能会调用这里；
        所以建议 offline 任务尽量都提供 x0，减少歧义。
        """
        if self._x0 is None:
            raise ValueError(
                "Offline backend requires x0 when initial point is needed."
            )
        return self._x0.copy()

    def _evaluate_one(self, x: np.ndarray) -> Any:
        if self.movement is not None:
            with self.movement.move(x, "evaluate"):
                self._position = x.copy()
        return self.func(x)

    def evaluate(self, x: np.ndarray | Sequence[float]) -> Any:
        x = np.asarray(x, dtype=float)
        if self.movement is None:
            return self.func(x)
        if x.ndim == 2:
            return self.movement.evaluate_batch(x, self.evaluate)
        result = self._evaluate_one(x)
        # An unconstrained tuple/list represents a single objective vector.
        return np.asarray(result, dtype=float) if isinstance(result, (tuple, list)) else result

    def evaluate_with_constraints(self, x: np.ndarray | Sequence[float]) -> Any:
        x = np.asarray(x, dtype=float)
        if self.movement is None:
            return self.func(x)
        if x.ndim == 2:
            return self.movement.evaluate_batch(x, self.evaluate_with_constraints)
        result = self._evaluate_one(x)
        if isinstance(result, dict):
            return result
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise ValueError("Expected (objectives, constraints) or a structured result")
        return tuple(result)

    def evaluate_func(self, x: np.ndarray | Sequence[float]) -> Any:
        """
        兼容某些地方仍可能调用 evaluate_func() 的习惯。
        """
        return self.evaluate(x)


# =============================================================================
# write policy builder
# =============================================================================
def build_write_policy(
    name: str | None,
    kwargs: dict[str, Any] | None = None,
) -> BaseWritePolicy | None:
    """
    根据字符串名字构造写入策略。

    当前内置支持：
        None / "none"        -> 不启用特殊写入策略
        "equal"              -> 让某个指定pv与某指定knob相等
        "delta_link"         -> 让目标 PV 相对运行初值按比例跟随 knob 变化
    """
    if kwargs is None:
        kwargs = {}

    if name is None:
        return None

    name = str(name).lower()

    if name in {"none"}:
        return None

    return POLICY_REGISTRY.build("write", name, kwargs)


# =============================================================================
# objective policy builder
# =============================================================================
def _normalize_policy_names(x: str | Sequence[str] | None) -> list[str]:
    """
    把 objective_policy 配置统一转成字符串列表。
    """
    if x is None:
        return []

    if isinstance(x, str):
        return [x]

    if isinstance(x, (list, tuple)):
        return [str(v) for v in x]

    raise TypeError(
        f"objective_policy must be str / list / tuple / None, got {type(x).__name__}"
    )

def _build_one_objective_policy(name: str, kwargs: dict[str, Any]) -> BaseObjectivePolicy:
    return POLICY_REGISTRY.build("objective", name, kwargs)

def build_objective_policies(policy_specs):
    if policy_specs is None:
        return None

    if not isinstance(policy_specs, list):
        raise TypeError("objective_policies must be a list")

    built = []
    for i, spec in enumerate(policy_specs):
        if not isinstance(spec, dict):
            raise TypeError(f"objective_policies[{i}] must be a dict")

        name = spec.get("name")
        kwargs = spec.get("kwargs", {})

        if not isinstance(kwargs, dict):
            raise TypeError(f"objective_policies[{i}]['kwargs'] must be a dict")

        built.append(_build_one_objective_policy(name, kwargs))

    if len(built) == 0:
        return None
    if len(built) == 1:
        return built[0]
    return CompositeObjectivePolicy(built)


# =============================================================================
# constraint policy builder
# =============================================================================
def _build_one_constraint_policy(name: str, kwargs: dict[str, Any]) -> BaseConstraintPolicy:
    return POLICY_REGISTRY.build("constraint", name, kwargs)


def build_constraint_policies(policy_specs):
    if policy_specs is None:
        return None

    if not isinstance(policy_specs, list):
        raise TypeError("constraint_policies must be a list")

    built = []
    for i, spec in enumerate(policy_specs):
        if not isinstance(spec, dict):
            raise TypeError(f"constraint_policies[{i}] must be a dict")

        name = spec.get("name")
        kwargs = spec.get("kwargs", {})

        if not isinstance(kwargs, dict):
            raise TypeError(f"constraint_policies[{i}]['kwargs'] must be a dict")

        built.append(_build_one_constraint_policy(name, kwargs))

    if len(built) == 0:
        return None
    if len(built) == 1:
        return built[0]
    return CompositeConstraintPolicy(built)


def build_constraint_policy(
    names: str | Sequence[str] | None,
    kwargs: dict[str, Any] | None = None,
) -> BaseConstraintPolicy | None:
    """
    根据字符串名字构造约束策略。

    当前内置支持：
        None / "none"
        "bpm_guard"
        "bpm_zero_guard"
    """
    if kwargs is None:
        kwargs = {}

    name_list = _normalize_policy_names(names)
    if len(name_list) == 0:
        return None

    built: list[BaseConstraintPolicy] = []

    for name in name_list:
        lname = str(name).lower()

        if lname in {"none"}:
            continue

        built.append(_build_one_constraint_policy(lname, kwargs))

    if len(built) == 0:
        return None

    if len(built) == 1:
        return built[0]

    return CompositeConstraintPolicy(built)

def build_objective_policy(
    names: str | Sequence[str] | None,
    kwargs: dict[str, Any] | None = None,
) -> BaseObjectivePolicy | None:
    """
    根据字符串名字构造目标策略。

    当前内置支持：
        None / "none"
        "fel_energy_guard"
        "zero_guard"

    若 names 是列表，则按顺序组合成 CompositeObjectivePolicy。
    """
    if kwargs is None:
        kwargs = {}

    name_list = _normalize_policy_names(names)
    if len(name_list) == 0:
        return None

    built: list[BaseObjectivePolicy] = []

    for name in name_list:
        lname = str(name).lower()

        if lname in {"none"}:
            continue

        built.append(_build_one_objective_policy(lname, kwargs))

    if len(built) == 0:
        return None

    if len(built) == 1:
        return built[0]

    return CompositeObjectivePolicy(built)


# =============================================================================
# main factory entry
# =============================================================================
def build_backend(task_cfg: TaskConfig) -> ObjectiveBackend:
    """
    对外统一入口。

    当前只支持：
        backend.type == "epics"
        backend.type == "offline"
    """
    backend_type = str(task_cfg.backend.type).lower()
    movement = task_cfg.backend.kwargs.get("movement_policy")
    if movement is not None and backend_type == "offline":
        check_batch_support(task_cfg.optimizer.name, movement)

    if backend_type == "epics":
        return _build_epics_backend(task_cfg)

    if backend_type == "offline":
        return _build_offline_backend(task_cfg)

    raise ValueError(
        f"Unknown backend type: {task_cfg.backend.type!r}. "
        "Supported backend types are: 'epics', 'offline'."
    )


# =============================================================================
# epics builder
# =============================================================================
def _build_epics_backend(task_cfg: TaskConfig) -> ObjectiveBackend:
    """
    构造统一的 EPICS backend。

    约定：
    ----
    由 task_cfg.backend.kwargs 显式提供以下字段：

    必需字段：
        knobs_pvnames
        obj_pvnames
        obj_weights
        obj_samples
        obj_math
        set_interval
        sample_interval

    常用可选字段：
        log_path
        readback_check
        readback_tol
        combine_mode
        write_policy
        write_policy_kwargs
        objective_policy
        objective_policy_kwargs
        best_selector_mode
    """
    kwargs = dict(task_cfg.backend.kwargs)

    # -------------------------------------------------------------------------
    # policy config
    # -------------------------------------------------------------------------
    write_policy_name = kwargs.pop("write_policy", None)
    write_policy_kwargs = kwargs.pop("write_policy_kwargs", {})
    write_policy = build_write_policy(write_policy_name, write_policy_kwargs)

    objective_policy_specs = kwargs.pop("objective_policies", None)

    if objective_policy_specs is not None:
        objective_policy = build_objective_policies(objective_policy_specs)
    else:
        objective_policy_names = kwargs.pop("objective_policy", None)
        objective_policy_kwargs = kwargs.pop("objective_policy_kwargs", {})
        objective_policy = build_objective_policy(objective_policy_names, objective_policy_kwargs)

    constraint_policy_specs = kwargs.pop("constraint_policies", None)

    if constraint_policy_specs is not None:
        constraint_policy = build_constraint_policies(constraint_policy_specs)
    else:
        constraint_policy_names = kwargs.pop("constraint_policy", None)
        constraint_policy_kwargs = kwargs.pop("constraint_policy_kwargs", {})
        constraint_policy = build_constraint_policy(constraint_policy_names, constraint_policy_kwargs)

    # -------------------------------------------------------------------------
    # backend core config
    # -------------------------------------------------------------------------
    try:
        knobs_pvnames = kwargs.pop("knobs_pvnames")
        knob_readback_pvnames = kwargs.pop("knob_readback_pvnames", None)
        obj_pvnames = kwargs.pop("obj_pvnames")
        objective_names = kwargs.pop("objective_names", None)
        obj_weights = kwargs.pop("obj_weights")
        obj_samples = kwargs.pop("obj_samples")
        obj_math = kwargs.pop("obj_math")
        constraint_pvnames = kwargs.pop("constraint_pvnames", [])
        constraint_names = kwargs.pop("constraint_names", None)
        constraint_math = kwargs.pop("constraint_math", [])
        constraint_bounds = kwargs.pop("constraint_bounds", [])
        set_interval = kwargs.pop("set_interval")
        sample_interval = kwargs.pop("sample_interval")
    except KeyError as exc:
        raise KeyError(
            f"Missing required EPICS backend kwarg: {exc.args[0]!r}"
        ) from exc

    log_path = kwargs.pop("log_path", "template.opt")
    readback_check = kwargs.pop("readback_check", False)
    readback_tol = kwargs.pop("readback_tol", None)
    combine_mode = kwargs.pop("combine_mode", "weighted_sum")
    best_selector_mode = kwargs.pop("best_selector_mode", None)

    backend_class = EpicsObjective
    extra = {}
    movement = kwargs.pop("movement_policy", None)
    if movement is not None:
        if task_cfg.runtime.set_best:
            raise ValueError("Online movement requires runtime.set_best=False.")
        links = write_policy.rules if isinstance(write_policy, DeltaLinkWritePolicy) else []
        if any(not 0 <= link.source_index < len(knobs_pvnames) for link in links):
            raise ValueError("Invalid delta_link source index for movement.")
        reads = knobs_pvnames if knob_readback_pvnames is None else knob_readback_pvnames
        policy = online_policy(
            task_cfg.optimizer.name, movement, write_policy=write_policy_name,
            setpoints=[*knobs_pvnames, *(link.target_pv for link in links)],
            readbacks=[*reads, *(link.target_readback_pv for link in links)],
            knob_count=len(knobs_pvnames), readback_check=readback_check, readback_tol=readback_tol,
        )
        movement_log = Path(kwargs.pop("movement_log", Path(log_path).with_suffix(".movement.jsonl")))
        check_movement_log(task_cfg, movement_log, sample_log=log_path)
        backend_class = MovementEpicsObjective
        extra = dict(movement_policy=policy, movement_log=movement_log)

    backend = backend_class(
        knobs_pvnames=knobs_pvnames,
        knob_readback_pvnames=knob_readback_pvnames,
        obj_pvnames=obj_pvnames,
        objective_names=objective_names,
        obj_weights=obj_weights,
        obj_samples=obj_samples,
        obj_math=obj_math,
        constraint_pvnames=constraint_pvnames,
        constraint_names=constraint_names,
        constraint_math=constraint_math,
        constraint_bounds=constraint_bounds,
        set_interval=set_interval,
        sample_interval=sample_interval,
        log_path=log_path,
        readback_check=readback_check,
        readback_tol=readback_tol,
        combine_mode=combine_mode,
        write_policy=write_policy,
        objective_policy=objective_policy,
        constraint_policy=constraint_policy,
        best_selector_mode=best_selector_mode,
        **extra,
    )

    # 若还有未消费字段，直接报错，避免“悄悄写错字段名但没人发现”
    if len(kwargs) > 0:
        raise ValueError(
            f"Unused EPICS backend kwargs: {list(kwargs.keys())}"
        )

    return backend


# =============================================================================
# offline builder
# =============================================================================
def _build_offline_backend(task_cfg: TaskConfig) -> ObjectiveBackend:
    """
    构造 offline backend。

    当前只支持两种声明方式：
    1. backend.kwargs["func"] 是直接传入的 Python callable
    2. backend.kwargs["callable_path"] 是函数导入路径

    可选字段：
        x0
        initial_point   （与 x0 等价，二选一）
        callable_kwargs 绑定到 callable_path 指向的函数
    """
    kwargs = dict(task_cfg.backend.kwargs)

    movement = kwargs.pop("movement_policy", None)
    movement_log = kwargs.pop("movement_log", "offline.movement.jsonl")
    if movement is not None:
        check_movement_log(task_cfg, Path(movement_log))
    names = kwargs.pop("variable_names", None) if movement is not None else None
    # The runner validates this field for both online and offline vector tasks.
    kwargs.pop("combine_mode", None)

    if "func" in kwargs:
        func = kwargs.pop("func")
        if not callable(func):
            raise TypeError("backend.kwargs['func'] must be callable")
    elif "callable_path" in kwargs:
        callable_path = kwargs.pop("callable_path")
        func = import_string(callable_path)
        if not callable(func):
            raise TypeError(
                f"Imported object from {callable_path!r} is not callable"
            )
        if "callable_kwargs" in kwargs:
            func = partial(func, **kwargs.pop("callable_kwargs"))
    else:
        raise ValueError("Offline backend requires either 'func' or 'callable_path'")

    x0 = kwargs.pop("x0", kwargs.pop("initial_point", None))
    if kwargs:
        raise ValueError(f"Unused offline backend kwargs: {list(kwargs.keys())}")
    return CallableObjectiveBackend(func, x0, movement, movement_log, names)
