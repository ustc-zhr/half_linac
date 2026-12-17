from __future__ import annotations

import fcntl
import json
import math
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

import numpy as np
import sdds

from half_linac.src.shared.elegant_backend import ElegantParser
from half_linac.src.shared.elegant_runtime import run_elegant_input

from .models import AppContext, MachineProfileError, ModelBackendConfig


LatticeOverrides = Mapping[str, Mapping[str, float | int | str]]
_MODEL_WORKSPACE_LOCK_TIMEOUT_S = 30.0
_MODEL_WORKSPACE_LOCK_POLL_S = 0.1
_ELECTRON_MASS_MEV = 0.51099895
_ACCELERATING_ELEMENT_TYPES = frozenset(("RFCA", "RFCW", "MODRF"))
_WAKE_FIELDS = frozenset(("ZWAKEFILE", "TRWAKEFILE", "WAKEFILE"))


@dataclass(frozen=True)
class EnergyOpticsResult:
    beta_x_m: float
    alpha_x: float
    dispersion_x_m: float


@dataclass(frozen=True)
class TwissProfileResult:
    matrix: np.ndarray
    rows: tuple[Mapping[str, Any], ...]
    entrance_energy_mev: float | None = None
    entrance_element: str | None = None


@dataclass(frozen=True)
class ModelLine:
    name: str
    elements: frozenset[str]

    @property
    def display_name(self) -> str:
        return {"ALL_MAIN": "Design", "ALL_ESA": "ESA-line", "ALL_DUMP": "Dump"}.get(
            self.name, self.name
        )


@dataclass(frozen=True)
class EnergyModelPaths:
    working_dir: Path
    ini_ele: Path
    json: Path
    lte: Path
    ele: Path
    mat: Path
    twi: Path
    log: str

    @property
    def generated_outputs(self) -> tuple[Path, ...]:
        return (self.json, self.lte, self.ele, self.mat, self.twi)


def prepare_elegant_model_workdir(
    working_dir: str | Path,
    *,
    output_paths: Iterable[str | Path] = (),
) -> Path:
    workdir = Path(working_dir)
    workdir.mkdir(parents=True, exist_ok=True)
    for output_path in output_paths:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    return workdir


@contextmanager
def _exclusive_model_workspace(
    working_dir: str | Path,
    *,
    timeout_s: float = _MODEL_WORKSPACE_LOCK_TIMEOUT_S,
):
    workdir = Path(working_dir)
    workdir.mkdir(parents=True, exist_ok=True)
    lock_path = workdir / ".model_backend.lock"
    deadline = time.monotonic() + timeout_s

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        while True:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining_s = deadline - time.monotonic()
                if remaining_s <= 0:
                    raise RuntimeError(
                        f"Model backend workspace is busy after {timeout_s:.1f}s: {workdir}"
                    ) from None
                time.sleep(min(_MODEL_WORKSPACE_LOCK_POLL_S, remaining_s))

        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


class BeamModelBackend(Protocol):
    def get_model_lines(self) -> tuple[ModelLine, ...]: ...

    def get_measurement_model_lines(self) -> tuple[ModelLine, ...]: ...

    def get_measurement_model_line(self, elem1: str, elem2: str) -> ModelLine: ...

    def get_element_model_lines(self, element_id: str) -> tuple[ModelLine, ...]: ...

    def get_element_model_line(self, element_id: str) -> ModelLine | None: ...

    def get_map(
        self,
        elem1: str,
        elem2: str,
        k1: float | None = None,
        element_overrides: Mapping[str, float] | None = None,
        lattice_overrides: LatticeOverrides | None = None,
        seq: str = "exit2exit",
        twiss_only: bool = False,
    ) -> np.ndarray: ...

    def get_matrix_element(
        self,
        elem1: str,
        elem2: str,
        row: int,
        col: int,
        *,
        k1: float | None = None,
        element_overrides: Mapping[str, float] | None = None,
        lattice_overrides: LatticeOverrides | None = None,
        seq: str = "exit2exit",
    ) -> float: ...

    def get_twiss1(
        self,
        quad1: str,
        quad2: str,
        twiss0: Mapping[str, float],
        plane: str = "xplane",
        inverse: bool = False,
        lattice_overrides: LatticeOverrides | None = None,
    ) -> Mapping[str, float]: ...

    def get_twiss_profile(
        self,
        elem1: str,
        elem2: str,
        twiss0: Mapping[str, float],
        plane: str = "xplane",
        inverse: bool = False,
        lattice_overrides: LatticeOverrides | None = None,
    ) -> TwissProfileResult: ...

    def get_full_twiss_profile(
        self,
        source_element: str,
        twiss0: Mapping[str, float],
        plane: str = "xplane",
        lattice_overrides: LatticeOverrides | None = None,
        *, edge: str = "entrance",
    ) -> TwissProfileResult: ...

    def get_design_twiss_profile(self, plane: str = "xplane") -> TwissProfileResult: ...

    def get_line_elements(
        self,
        elem1: str,
        elem2: str,
        *,
        include_endpoints: bool = True,
    ) -> tuple[Mapping[str, str], ...]: ...

    def get_lattice_element(self, element_id: str) -> Mapping[str, str]: ...

    def get_optics_profile(
        self,
        elem1: str,
        elem2: str,
        *,
        lattice_overrides: LatticeOverrides | None = None,
        seq: str = "exit2exit",
    ) -> tuple[Mapping[str, Any], ...]: ...


class EnergyModelBackend(Protocol):
    def validate_energy_capability(self) -> None: ...

    def get_energy_dispersion(
        self,
        line_name: str,
        *,
        lattice_overrides: LatticeOverrides | None = None,
    ) -> float: ...

    def get_energy_optics(
        self,
        line_name: str,
        start_element: str,
        target_element: str,
        *,
        beta_x_m: float,
        alpha_x: float,
        lattice_overrides: LatticeOverrides | None = None,
    ) -> EnergyOpticsResult: ...


class ElegantModelBackend:
    def __init__(
        self,
        model_config: ModelBackendConfig,
        energy_mev: float | None = None,
        line_name: str | None = None,
    ):
        if model_config.engine != "elegant":
            raise MachineProfileError(
                f"ElegantModelBackend requires engine='elegant', got {model_config.engine!r}."
            )

        self.model_config = model_config
        config = dict(model_config.config)
        self.config = config
        self.energy_mev = energy_mev
        self.source_lattice = Path(_require_config(config, "source_lattice"))
        self.optics_ini_ele = Path(_require_config_alias(config, "optics_ini_ele", "emit_ini_ele"))
        self.optics_lte = Path(_require_config_alias(config, "optics_lte", "emit_lte"))
        self.optics_ele = Path(_require_config_alias(config, "optics_ele", "emit_ele"))
        self.optics_json = Path(_require_config_alias(config, "optics_json", "emit_json"))
        self.optics_mat = Path(_require_config_alias(config, "optics_mat", "emit_mat"))
        self.optics_log = _require_config_alias(config, "optics_log", "emit_log")
        self.line_name = line_name or _require_config(config, "line_name")
        working_dir = (
            config.get("optics_working_dir")
            or config.get("emit_working_dir")
            or config.get("working_dir")
        )
        self.working_dir = Path(str(working_dir)) if working_dir is not None else self.optics_ele.parent
        self._model_lines: tuple[ModelLine, ...] | None = None

    def get_model_lines(self) -> tuple[ModelLine, ...]:
        if self._model_lines is None:
            base_parser = self._new_parser()
            lattice = base_parser.build_runtime_state()["lattice"]
            line_names = sorted(
                name
                for name, entry in lattice.items()
                if name.startswith("ALL_") and str(entry.get("TYPE", "")).upper() == "LINE"
            )
            lines = []
            for name in line_names:
                parser = ElegantParser(
                    self.source_lattice,
                    self.optics_ini_ele,
                    name,
                    elegant_dir=self.working_dir,
                )
                lines.append(ModelLine(name, frozenset(parser.build_runtime_state()["usedline"])))
            self._model_lines = tuple(lines)
        return self._model_lines

    def get_measurement_model_lines(self) -> tuple[ModelLine, ...]:
        base_parser = self._new_parser()
        lattice = base_parser.build_runtime_state()["lattice"]
        lines = []
        for name, entry in sorted(lattice.items()):
            if not name.lower().startswith("emit_") or str(entry.get("TYPE", "")).upper() != "LINE":
                continue
            parser = ElegantParser(
                self.source_lattice,
                self.optics_ini_ele,
                name,
                elegant_dir=self.working_dir,
            )
            lines.append(ModelLine(name, frozenset(parser.build_runtime_state()["usedline"])))
        return tuple(lines) + self.get_model_lines()

    def get_measurement_model_line(self, elem1: str, elem2: str) -> ModelLine:
        candidates = [
            line
            for line in self.get_measurement_model_lines()
            if elem1 in line.elements and elem2 in line.elements
        ]
        if not candidates:
            raise MachineProfileError(
                f"No model line contains both {elem1} and {elem2}."
            )

        selected = min(candidates, key=lambda line: (len(line.elements), line.name))
        line_backend = ElegantModelBackend(
            self.model_config,
            energy_mev=self.energy_mev,
            line_name=selected.name,
        )
        path = line_backend.get_line_elements(elem1, elem2)
        if not path or str(path[0]["NAME"]) != elem1:
            raise MachineProfileError(
                f"Select a downstream element: {elem2} is upstream of {elem1}."
            )
        return selected

    def get_element_model_lines(self, element_id: str) -> tuple[ModelLine, ...]:
        return tuple(line for line in self.get_model_lines() if element_id in line.elements)

    def get_element_model_line(self, element_id: str) -> ModelLine | None:
        candidates = self.get_element_model_lines(element_id)
        return min(candidates, key=lambda line: (len(line.elements), line.name)) if candidates else None

    def get_lattice_element(self, element_id: str) -> Mapping[str, str]:
        parser = self._new_parser()
        runtime_state = parser.build_runtime_state()
        try:
            return dict(runtime_state["lattice"][element_id])
        except KeyError as exc:
            raise MachineProfileError(
                f"Model backend lattice does not define element {element_id!r}."
            ) from exc

    def get_line_endpoints(self) -> tuple[str, str]:
        """Return the first and last element of the configured model line."""
        runtime_state = self._new_parser().build_runtime_state()
        usedline = runtime_state.get("usedline", ())
        if len(usedline) < 2:
            raise MachineProfileError(
                f"Model backend line {self.line_name!r} must contain at least two elements."
            )
        return str(usedline[0]), str(usedline[-1])

    def get_line_elements(
        self,
        elem1: str,
        elem2: str,
        *,
        include_endpoints: bool = True,
    ) -> tuple[Mapping[str, str], ...]:
        parser = self._new_parser()
        runtime_state = parser.build_runtime_state()
        usedline = runtime_state["usedline"]
        lattice = runtime_state["lattice"]
        id1, id2 = self._usedline_index_pair_from_usedline(usedline, elem1, elem2)
        if id2 < id1:
            id1, id2 = id2, id1
        if include_endpoints:
            element_ids = usedline[id1 : id2 + 1]
        else:
            element_ids = usedline[id1 + 1 : id2]
        return tuple(dict(lattice[element_id]) for element_id in element_ids)

    def get_twiss1(
        self,
        quad1: str,
        quad2: str,
        twiss0: Mapping[str, float],
        plane: str = "xplane",
        inverse: bool = False,
        lattice_overrides: LatticeOverrides | None = None,
    ) -> Mapping[str, float]:
        id1, id2 = self._usedline_index_pair(quad1, quad2)
        if inverse:
            if id1 < id2:
                raise MachineProfileError(
                    "Backward Twiss transport requires From to be downstream of To. "
                    "Choose Forward or swap From/To."
                )
            mat = np.linalg.inv(
                self.get_map(
                    quad2,
                    quad1,
                    lattice_overrides=lattice_overrides,
                    seq="ent2exit",
                    twiss_only=True,
                )
            )
        else:
            if id2 < id1:
                raise MachineProfileError(
                    "Forward Twiss transport requires To to be downstream of From. "
                    "Choose Backward or swap From/To."
                )
            mat = self.get_map(
                quad1,
                quad2,
                lattice_overrides=lattice_overrides,
                seq="ent2exit",
                twiss_only=True,
            )

        if plane == "xplane":
            m11 = mat[0, 0]
            m12 = mat[0, 1]
            m21 = mat[1, 0]
            m22 = mat[1, 1]
        else:
            m11 = mat[2, 2]
            m12 = mat[2, 3]
            m21 = mat[3, 2]
            m22 = mat[3, 3]

        return _transport_twiss(
            np.array([[m11, m12], [m21, m22]]),
            twiss0,
        )

    def get_twiss_profile(
        self,
        elem1: str,
        elem2: str,
        twiss0: Mapping[str, float],
        plane: str = "xplane",
        inverse: bool = False,
        lattice_overrides: LatticeOverrides | None = None,
    ) -> TwissProfileResult:
        twiss0 = _normalize_initial_twiss(twiss0)
        id1, id2 = self._usedline_index_pair(elem1, elem2)
        if inverse:
            if id1 < id2:
                raise MachineProfileError(
                    "Backward Twiss transport requires From to be downstream of To. "
                    "Choose Forward or swap From/To."
                )
            forward_matrix, _ = self._run_optics_profile(
                elem2,
                elem1,
                lattice_overrides=lattice_overrides,
                seq="ent2exit",
                twiss_only=True,
            )
            matrix = np.linalg.inv(forward_matrix)
            transported = _transport_twiss(_plane_matrix(matrix, plane), twiss0)
            upstream_twiss = {
                "beta0": transported["beta"],
                "alpha0": transported["alpha"],
                "gamma0": transported["gamma"],
            }
            _, forward_rows = self._run_optics_profile(
                elem2,
                elem1,
                lattice_overrides=lattice_overrides,
                seq="ent2exit",
                initial_twiss=upstream_twiss,
                plane=plane,
                twiss_only=True,
            )
            return TwissProfileResult(
                matrix=matrix,
                rows=_select_twiss_profile_rows(
                    reversed(forward_rows),
                    plane=plane,
                    reverse_distance=True,
                    initial_element=elem1,
                    final_element=elem2,
                ),
            )

        if id2 < id1:
            raise MachineProfileError(
                "Forward Twiss transport requires To to be downstream of From. "
                "Choose Backward or swap From/To."
            )
        matrix, rows = self._run_optics_profile(
            elem1,
            elem2,
            lattice_overrides=lattice_overrides,
            seq="ent2exit",
            initial_twiss=twiss0,
            plane=plane,
            twiss_only=True,
        )
        return TwissProfileResult(
            matrix=matrix,
            rows=_select_twiss_profile_rows(
                rows,
                plane=plane,
                initial_element=elem1,
                final_element=elem2,
            ),
        )

    def get_full_twiss_profile(
        self,
        source_element: str,
        twiss0: Mapping[str, float],
        plane: str = "xplane",
        lattice_overrides: LatticeOverrides | None = None,
        *, edge: str = "entrance",
    ) -> TwissProfileResult:
        line_start, line_end = self.get_line_endpoints()
        if edge not in ("entrance", "exit"):
            raise MachineProfileError("Select an entrance or exit reference.")
        upstream_twiss = _normalize_initial_twiss(twiss0)
        original_energy = self.energy_mev
        try:
            if source_element != line_start or edge == "exit":
                self.energy_mev = self._entrance_energy_for_measurement(
                    line_start, source_element, lattice_overrides=lattice_overrides, edge=edge
                )
                entrance_matrix = self.get_map(
                    line_start, source_element, lattice_overrides=lattice_overrides,
                    seq="ent2exit" if edge == "exit" else "ent2ent", twiss_only=True,
                )
                transported = _transport_twiss(
                    np.linalg.inv(_plane_matrix(entrance_matrix, plane)), upstream_twiss
                )
                upstream_twiss = {"beta0": transported["beta"], "alpha0": transported["alpha"], "gamma0": transported["gamma"]}
            profile = self.get_twiss_profile(line_start, line_end, upstream_twiss,
                                             plane=plane, lattice_overrides=lattice_overrides)
            return TwissProfileResult(profile.matrix, profile.rows,
                                      self.energy_mev, line_start)
        finally:
            self.energy_mev = original_energy

    def _entrance_energy_for_measurement(self, line_start, source_element, *, lattice_overrides=None, edge="entrance"):
        if self.energy_mev is None:
            raise MachineProfileError("Full-line Twiss requires measurement-point kinetic energy.")
        kinetic = float(self.energy_mev)
        state = self._new_parser().build_runtime_state()
        _apply_lattice_overrides(state["lattice"], _normalize_lattice_overrides(
            lattice_overrides, element_overrides=None, k1_element=None, k1=None,
        ))
        usedline = state["usedline"]
        start, source = self._usedline_index_pair_from_usedline(usedline, line_start, source_element)
        for element_name in usedline[start:source + (edge == "exit")]:
            element = state["lattice"][element_name]
            if str(element.get("TYPE", "")).upper() not in _ACCELERATING_ELEMENT_TYPES:
                continue
            voltage_mv = float(element.get("VOLT", 0.0)) / 1e6
            phase = math.radians(float(element.get("PHASE", 0.0)))
            kinetic -= voltage_mv * math.sin(phase)
        if not math.isfinite(kinetic) or kinetic <= 0:
            raise MachineProfileError("RF energy back-propagation produced a non-positive entrance energy.")
        return kinetic

    def get_design_twiss_profile(self, plane: str = "xplane") -> TwissProfileResult:
        line_start, line_end = self.get_line_endpoints()
        matrix, rows = self._run_optics_profile(
            line_start,
            line_end,
            seq="ent2exit",
            plane=plane,
            twiss_only=True,
            use_template_energy=True,
        )
        return TwissProfileResult(
            matrix=matrix,
            rows=_select_twiss_profile_rows(
                rows,
                plane=plane,
                initial_element=line_start,
                final_element=line_end,
            ),
        )

    def get_map(
        self,
        elem1: str,
        elem2: str,
        k1: float | None = None,
        element_overrides: Mapping[str, float] | None = None,
        lattice_overrides: LatticeOverrides | None = None,
        seq: str = "exit2exit",
        initial_twiss: Mapping[str, float] | None = None,
        twiss_plane: str = "xplane",
        twiss_only: bool = False,
    ) -> np.ndarray:
        with _exclusive_model_workspace(self.working_dir):
            return self._get_map_unlocked(
                elem1,
                elem2,
                k1=k1,
                element_overrides=element_overrides,
                lattice_overrides=lattice_overrides,
                seq=seq,
                initial_twiss=initial_twiss,
                twiss_plane=twiss_plane,
                twiss_only=twiss_only,
            )

    def _get_map_unlocked(
        self,
        elem1: str,
        elem2: str,
        k1: float | None = None,
        element_overrides: Mapping[str, float] | None = None,
        lattice_overrides: LatticeOverrides | None = None,
        seq: str = "exit2exit",
        initial_twiss: Mapping[str, float] | None = None,
        twiss_plane: str = "xplane",
        twiss_only: bool = False,
        use_template_energy: bool = False,
        indices: tuple[int, int] | None = None,
    ) -> np.ndarray:
        prepare_elegant_model_workdir(
            self.working_dir,
            output_paths=(self.optics_json, self.optics_lte, self.optics_ele, self.optics_mat),
        )
        parser = self._new_parser()
        parser.dump_runtime_state()
        with self.optics_json.open("r", encoding="utf-8") as handle:
            lte = json.load(handle)

        control = lte["control"]
        lattice = lte["lattice"]
        usedline = lte["usedline"]

        try:
            if indices is None:
                id1, id2 = usedline.index(elem1), usedline.index(elem2)
            else:
                id1, id2 = indices
                if not 0 <= id1 <= id2 < len(usedline) or (usedline[id1], usedline[id2]) != (elem1, elem2):
                    raise MachineProfileError("Model line changed during calculation.")
        except ValueError as exc:
            missing = elem1 if elem1 not in usedline else elem2
            raise MachineProfileError(
                f"Model backend line {self.line_name!r} does not contain element {missing!r}."
            ) from exc
        if id2 < id1:
            raise MachineProfileError(
                f"Model backend cannot build a forward map from {elem1!r} to {elem2!r}: "
                f"{elem2!r} is upstream of {elem1!r}."
            )

        if seq == "exit2exit":
            scanline = usedline[id1 + 1 : id2 + 1]
        elif seq == "ent2exit":
            scanline = usedline[id1 : id2 + 1]
        elif seq == "ent2ent":
            scanline = usedline[id1:id2]
        elif seq == "exit2ent":
            scanline = usedline[id1 + 1:id2]
        else:
            raise ValueError(f"Unsupported transfer sequence: {seq}")
        if not scanline:
            raise MachineProfileError(
                f"Model backend generated an empty map line from {elem1!r} to {elem2!r}."
            )

        if not use_template_energy and self.energy_mev is not None and any(
            str(lattice[element]["TYPE"]).upper() in _ACCELERATING_ELEMENT_TYPES
            for element in scanline
        ):
            kinetic_energy = float(self.energy_mev)
            if not math.isfinite(kinetic_energy) or kinetic_energy <= 0:
                raise MachineProfileError("Accelerating optics requires positive finite kinetic energy.")
            total_energy = kinetic_energy + _ELECTRON_MASS_MEV
            control["run_setup"]["p_central"] = math.sqrt(
                total_energy * total_energy - _ELECTRON_MASS_MEV * _ELECTRON_MASS_MEV
            ) / _ELECTRON_MASS_MEV

        for elem in usedline:
            if "DX" in lattice[elem] or "DY" in lattice[elem]:
                lattice[elem]["DX"] = "0.0"
                lattice[elem]["DY"] = "0.0"
                lattice[elem]["ROTATE_X"] = "0.0"
                lattice[elem]["ROTATE_Y"] = "0.0"
                lattice[elem]["ROTATE_Z"] = "0.0"

            if "KICK" in lattice[elem]:
                lattice[elem]["KICK"] = "0.0"

            if (
                lattice[elem]["TYPE"] == "WATCH"
                and lattice[elem]["MODE"].lower() == "coord"
                and lattice[elem]["DISABLE"] == "0"
            ):
                lattice[elem]["DISABLE"] = "1"

        if twiss_only:
            for element in lattice.values():
                if str(element.get("TYPE", "")).upper() in _ACCELERATING_ELEMENT_TYPES:
                    for field in _WAKE_FIELDS:
                        element.pop(field, None)

        normalized_overrides = _normalize_lattice_overrides(
            lattice_overrides,
            element_overrides=element_overrides,
            k1_element=elem1 if k1 is not None else None,
            k1=k1,
        )
        _apply_lattice_overrides(lattice, normalized_overrides)

        control["run_setup"]["lattice"] = self.optics_lte.name
        if initial_twiss is not None:
            _apply_initial_twiss(control, initial_twiss, twiss_plane)
        if twiss_only:
            control.pop("bunched_beam", None)
            control.pop("track", None)
        lte["control"] = control
        lte["lattice"] = lattice
        lte["usedline"] = scanline

        with self.optics_json.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(lte, indent=4))

        parser.json_to_lte_ele(
            self.optics_lte,
            self.optics_ele,
            include_track=not twiss_only,
        )
        run_elegant_input(
            self.optics_ele.name,
            self.optics_log,
            workdir=self.working_dir,
        )

        return _load_matrix(self.optics_mat)

    def get_matrix_element(
        self,
        elem1: str,
        elem2: str,
        row: int,
        col: int,
        *,
        k1: float | None = None,
        element_overrides: Mapping[str, float] | None = None,
        lattice_overrides: LatticeOverrides | None = None,
        seq: str = "exit2exit",
    ) -> float:
        matrix = self.get_map(
            elem1,
            elem2,
            k1=k1,
            element_overrides=element_overrides,
            lattice_overrides=lattice_overrides,
            seq=seq,
        )
        return float(matrix[row, col])

    def get_optics_profile(
        self,
        elem1: str,
        elem2: str,
        *,
        lattice_overrides: LatticeOverrides | None = None,
        seq: str = "exit2exit",
        initial_twiss: Mapping[str, float] | None = None,
        plane: str = "xplane",
        twiss_only: bool = False,
    ) -> tuple[Mapping[str, Any], ...]:
        """Return one Elegant Twiss/dispersion row per element in a model segment."""

        _, rows = self._run_optics_profile(
            elem1,
            elem2,
            lattice_overrides=lattice_overrides,
            seq=seq,
            initial_twiss=initial_twiss,
            plane=plane,
            twiss_only=twiss_only,
        )
        return rows

    def get_twiss_segment(self, names, start, stop, reference, twiss0, *, plane, lattice_overrides, energy_mev):
        """Reconstruct [start, stop) by occurrence. Energies refer to the segment entrance."""
        if not 0 <= start <= reference <= stop <= len(names) or start == stop:
            raise MachineProfileError("No continuous transport interval around the reference.")
        initial = _normalize_initial_twiss(twiss0)
        original = self.energy_mev
        try:
            self.energy_mev = energy_mev
            with _exclusive_model_workspace(self.working_dir):
                def forward(end, seed=None):
                    return self._get_map_unlocked(
                        names[start], names[end - 1], indices=(start, end - 1),
                        seq="ent2exit", lattice_overrides=lattice_overrides, twiss_only=True,
                        initial_twiss=seed, twiss_plane=plane,
                    )

                if reference > start:
                    inverse = np.linalg.inv(_plane_matrix(forward(reference), plane))
                    inferred = _transport_twiss(inverse, initial)
                    initial = {key + "0": value for key, value in inferred.items()}
                matrix = forward(stop, initial)
                rows = _select_twiss_profile_rows(
                    self._load_optics_profile_rows(), plane=plane,
                    initial_element=names[start], final_element=names[stop - 1],
                )
                if [r["element_name"] for r in rows[1:]] != list(names[start:stop]):
                    raise MachineProfileError("Elegant rows do not match the requested element sequence.")
                return TwissProfileResult(matrix, rows, energy_mev, names[start])
        finally:
            self.energy_mev = original

    def _run_optics_profile(
        self,
        elem1: str,
        elem2: str,
        *,
        lattice_overrides: LatticeOverrides | None = None,
        seq: str = "exit2exit",
        initial_twiss: Mapping[str, float] | None = None,
        plane: str = "xplane",
        twiss_only: bool = False,
        use_template_energy: bool = False,
    ) -> tuple[np.ndarray, tuple[Mapping[str, Any], ...]]:
        with _exclusive_model_workspace(self.working_dir):
            matrix = self._get_map_unlocked(
                elem1,
                elem2,
                lattice_overrides=lattice_overrides,
                seq=seq,
                initial_twiss=initial_twiss,
                twiss_plane=plane,
                twiss_only=twiss_only,
                use_template_energy=use_template_energy,
            )
            rows = self._load_optics_profile_rows()
        return matrix, rows

    def _load_optics_profile_rows(self) -> tuple[Mapping[str, Any], ...]:
        twiss_path = self.optics_ele.with_suffix(".twi")
        with self.optics_json.open("r", encoding="utf-8") as handle:
            emitted_lattice = json.load(handle).get("lattice", {})
        required = (
            "ElementName",
            "ElementOccurence",
            "ElementType",
            "s",
            "etax",
            "etaxp",
            "etay",
            "etayp",
            "betax",
            "alphax",
            "betay",
            "alphay",
        )
        columns = _load_sdds_columns(twiss_path, required)
        row_count = len(columns["s"])
        rows = []
        for index in range(row_count):
            element_name = str(columns["ElementName"][index])
            element = emitted_lattice.get(element_name, {})
            rows.append(
                {
                    "element_name": element_name,
                    "element_occurrence": int(columns["ElementOccurence"][index]),
                    "element_type": str(columns["ElementType"][index]),
                    "element_length_m": _optional_float(element.get("L"), default=0.0),
                    "element_k1_m2": _optional_float(element.get("K1")),
                    "element_angle_rad": _optional_float(element.get("ANGLE")),
                    "element_tilt_rad": _optional_float(element.get("TILT"), default=0.0),
                    "s_m": float(columns["s"][index]),
                    "dx_m": float(columns["etax"][index]),
                    "dxp_rad": float(columns["etaxp"][index]),
                    "dy_m": float(columns["etay"][index]),
                    "dyp_rad": float(columns["etayp"][index]),
                    "beta_x_m": float(columns["betax"][index]),
                    "alpha_x": float(columns["alphax"][index]),
                    "beta_y_m": float(columns["betay"][index]),
                    "alpha_y": float(columns["alphay"][index]),
                }
            )
        return tuple(rows)

    def validate_energy_capability(self) -> None:
        self.energy_paths()

    def get_energy_dispersion(
        self,
        line_name: str,
        *,
        lattice_overrides: LatticeOverrides | None = None,
    ) -> float:
        with _exclusive_model_workspace(self.energy_paths().working_dir):
            paths, parser, state = self._prepare_energy_state(line_name, lattice_overrides)
            state["control"]["run_setup"]["lattice"] = paths.lte.name
            self._run_energy_state(paths, parser, state)
            matrix = _load_matrix(paths.mat)
            return float(matrix[0, 5])

    def get_energy_optics(
        self,
        line_name: str,
        start_element: str,
        target_element: str,
        *,
        beta_x_m: float,
        alpha_x: float,
        lattice_overrides: LatticeOverrides | None = None,
    ) -> EnergyOpticsResult:
        if beta_x_m <= 0:
            raise MachineProfileError("Energy optics beta_x_m must be positive.")
        with _exclusive_model_workspace(self.energy_paths().working_dir):
            return self._get_energy_optics_unlocked(
                line_name,
                start_element,
                target_element,
                beta_x_m=beta_x_m,
                alpha_x=alpha_x,
                lattice_overrides=lattice_overrides,
            )

    def _get_energy_optics_unlocked(
        self,
        line_name: str,
        start_element: str,
        target_element: str,
        *,
        beta_x_m: float,
        alpha_x: float,
        lattice_overrides: LatticeOverrides | None = None,
    ) -> EnergyOpticsResult:
        paths, parser, state = self._prepare_energy_state(line_name, lattice_overrides)
        usedline = state["usedline"]
        try:
            start_index = usedline.index(start_element)
            target_index = usedline.index(target_element)
        except ValueError as exc:
            missing = start_element if start_element not in usedline else target_element
            raise MachineProfileError(
                f"Energy model line {line_name!r} does not contain element {missing!r}."
            ) from exc
        if target_index < start_index:
            raise MachineProfileError(
                f"Twiss target {target_element!r} is upstream of start element {start_element!r}."
            )

        control = state["control"]
        control["run_setup"]["lattice"] = paths.lte.name
        control["twiss_output"]["beta_x"] = str(beta_x_m)
        control["twiss_output"]["alpha_x"] = str(alpha_x)
        state["usedline"] = usedline[start_index : target_index + 1]
        self._run_energy_state(paths, parser, state)

        columns = _load_sdds_columns(paths.twi, ("betax", "alphax", "etax"))
        return EnergyOpticsResult(
            beta_x_m=float(columns["betax"][-1]),
            alpha_x=float(columns["alphax"][-1]),
            dispersion_x_m=float(columns["etax"][-1]),
        )

    def energy_paths(self) -> EnergyModelPaths:
        config = self.config
        working_dir = _require_config_alias(
            config,
            "energy_working_dir",
            "working_dir",
        )
        return EnergyModelPaths(
            working_dir=Path(working_dir),
            ini_ele=Path(_require_config_alias(config, "energy_ini_ele", "energy_ini_ele_file")),
            json=Path(_require_config_alias(config, "energy_json", "energy_json_path")),
            lte=Path(_require_config_alias(config, "energy_lte", "energy_lte_file")),
            ele=Path(_require_config_alias(config, "energy_ele", "energy_ele_file")),
            mat=Path(_require_config_alias(config, "energy_mat", "energy_mat_file")),
            twi=Path(_require_config_alias(config, "energy_twi", "energy_twi_file")),
            log=_require_config(config, "energy_log"),
        )

    def _prepare_energy_state(
        self,
        line_name: str,
        lattice_overrides: LatticeOverrides | None,
    ) -> tuple[EnergyModelPaths, ElegantParser, dict[str, Any]]:
        paths = self.energy_paths()
        prepare_elegant_model_workdir(
            paths.working_dir,
            output_paths=paths.generated_outputs,
        )
        parser = ElegantParser(
            self.source_lattice,
            paths.ini_ele,
            line_name,
            runtime_json_path=paths.json,
            elegant_dir=paths.working_dir,
        )
        state = parser.build_runtime_state()
        _apply_lattice_overrides(state["lattice"], lattice_overrides or {})
        return paths, parser, state

    @staticmethod
    def _run_energy_state(
        paths: EnergyModelPaths,
        parser: ElegantParser,
        state: Mapping[str, Any],
    ) -> None:
        with paths.json.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=4)
        parser.json_to_lte_ele(paths.lte, paths.ele, paths.json)
        run_elegant_input(paths.ele.name, paths.log, workdir=paths.working_dir)

    def _new_parser(self) -> ElegantParser:
        return ElegantParser(
            self.source_lattice,
            self.optics_ini_ele,
            self.line_name,
            runtime_json_path=self.optics_json,
            elegant_dir=self.working_dir,
        )

    def _usedline_index_pair(self, elem1: str, elem2: str) -> tuple[int, int]:
        parser = self._new_parser()
        runtime_state = parser.build_runtime_state()
        return self._usedline_index_pair_from_usedline(runtime_state["usedline"], elem1, elem2)

    def _usedline_index_pair_from_usedline(
        self,
        usedline: list[str],
        elem1: str,
        elem2: str,
    ) -> tuple[int, int]:
        try:
            return usedline.index(elem1), usedline.index(elem2)
        except ValueError as exc:
            missing = elem1 if elem1 not in usedline else elem2
            raise MachineProfileError(
                f"Model backend line {self.line_name!r} does not contain element {missing!r}."
            ) from exc


def build_model_backend(
    app_context: AppContext,
    *,
    energy_mev: float | None = None,
    line_name: str | None = None,
) -> BeamModelBackend:
    if app_context.model_backend is None:
        raise MachineProfileError(
            f"AppContext for {app_context.app_name!r} does not define a model backend."
        )

    if app_context.model_backend.engine == "elegant":
        return ElegantModelBackend(
            app_context.model_backend,
            energy_mev=energy_mev,
            line_name=line_name,
        )

    raise MachineProfileError(
        f"Unsupported model backend engine: {app_context.model_backend.engine!r}."
    )


def _apply_initial_twiss(
    control: dict[str, Any],
    twiss0: Mapping[str, float],
    plane: str,
) -> None:
    twiss_output = control.get("twiss_output")
    if not isinstance(twiss_output, dict):
        raise MachineProfileError("Elegant model input does not define &twiss_output.")
    beta_key, alpha_key = (
        ("beta_x", "alpha_x") if plane == "xplane" else ("beta_y", "alpha_y")
    )
    twiss_output[beta_key] = str(float(twiss0["beta0"]))
    twiss_output[alpha_key] = str(float(twiss0["alpha0"]))


def _normalize_initial_twiss(twiss0: Mapping[str, float]) -> dict[str, float]:
    try:
        beta = float(twiss0["beta0"])
        alpha = float(twiss0["alpha0"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MachineProfileError("Initial Twiss requires numeric beta0 and alpha0 values.") from exc
    if not np.isfinite(beta) or beta <= 0 or not np.isfinite(alpha):
        raise MachineProfileError("Initial Twiss beta must be positive and beta/alpha must be finite.")
    return {
        "beta0": beta,
        "alpha0": alpha,
        "gamma0": float((1.0 + alpha**2) / beta),
    }


def _plane_matrix(matrix: np.ndarray, plane: str) -> np.ndarray:
    if plane == "xplane":
        return np.asarray(matrix[np.ix_((0, 1), (0, 1))], dtype=float)
    if plane == "yplane":
        return np.asarray(matrix[np.ix_((2, 3), (2, 3))], dtype=float)
    raise MachineProfileError(f"Unsupported Twiss plane: {plane!r}.")


def _transport_twiss(
    matrix: np.ndarray,
    twiss0: Mapping[str, float],
) -> dict[str, float]:
    m11, m12 = matrix[0]
    m21, m22 = matrix[1]
    beta0 = float(twiss0["beta0"])
    alpha0 = float(twiss0["alpha0"])
    gamma0 = float(twiss0["gamma0"])
    beta = float(m11**2 * beta0 - 2 * m11 * m12 * alpha0 + m12**2 * gamma0)
    alpha = float(
            -m11 * m21 * beta0
            + (m11 * m22 + m12 * m21) * alpha0
            - m12 * m22 * gamma0
        )
    gamma = float(
            m21**2 * beta0 - 2 * m21 * m22 * alpha0 + m22**2 * gamma0
        )
    determinant = beta * gamma - alpha**2
    if not np.isfinite(determinant) or determinant <= 0:
        raise MachineProfileError("Twiss transport produced a non-positive beam matrix determinant.")
    normalization = math.sqrt(determinant)
    return {
        "beta": beta / normalization,
        "alpha": alpha / normalization,
        "gamma": gamma / normalization,
    }


def _select_twiss_profile_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    plane: str,
    initial_element: str,
    final_element: str,
    reverse_distance: bool = False,
) -> tuple[Mapping[str, Any], ...]:
    source_rows = tuple(rows)
    if not source_rows:
        raise MachineProfileError("Elegant returned an empty Twiss profile.")
    beta_key, alpha_key = (
        ("beta_x_m", "alpha_x") if plane == "xplane" else ("beta_y_m", "alpha_y")
    )
    origin_s = float(source_rows[0]["s_m"])
    selected = []
    for index, row in enumerate(source_rows):
        beta = float(row[beta_key])
        alpha = float(row[alpha_key])
        if beta <= 0:
            raise MachineProfileError(
                f"Elegant returned non-positive beta at {row['element_name']!r}: {beta}."
            )
        element_name = str(row["element_name"])
        if element_name == "_BEG_":
            element_name = initial_element if index == 0 else final_element
        s_m = float(row["s_m"])
        distance_m = origin_s - s_m if reverse_distance else s_m - origin_s
        selected.append(
            {
                "element_name": element_name,
                "element_type": str(row["element_type"]),
                "element_length_m": float(row.get("element_length_m", 0.0)),
                "element_k1_m2": float(row.get("element_k1_m2", float("nan"))),
                "element_angle_rad": float(
                    row.get("element_angle_rad", float("nan"))
                ),
                "element_tilt_rad": float(row.get("element_tilt_rad", 0.0)),
                "distance_m": float(max(0.0, distance_m)),
                "beta": beta,
                "alpha": alpha,
                "gamma": float((1.0 + alpha**2) / beta),
            }
        )
    return tuple(selected)


def _require_config(config: Mapping[str, object], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise MachineProfileError(f"Model backend config is missing {key!r}.")
    return value.strip()


def _require_config_alias(
    config: Mapping[str, object],
    key: str,
    legacy_key: str,
) -> str:
    value = config.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return _require_config(config, legacy_key)


def _load_matrix(path: Path | str) -> np.ndarray:
    required = [f"R{row}{column}" for row in range(1, 7) for column in range(1, 7)]
    columns = _load_sdds_columns(path, required)
    values = [columns[name][0] for name in required]
    return np.asarray(values, dtype=float).reshape(6, 6)


def _load_sdds_columns(
    path: Path | str,
    column_names: Iterable[str],
) -> dict[str, list[Any]]:
    """Read the first SDDS page through the legacy binding or Elegant CLI."""

    path = Path(path)
    names = tuple(str(name) for name in column_names)
    if not names:
        return {}

    dataset_factory = getattr(sdds, "SDDS", None)
    if dataset_factory is not None:
        dataset = dataset_factory(0)
        dataset.load(str(path))
        missing = [name for name in names if name not in dataset.columnName]
        if missing:
            raise MachineProfileError(
                f"SDDS output {path} is missing columns: {', '.join(missing)}"
            )
        columns = {}
        for name in names:
            pages = dataset.columnData[dataset.columnName.index(name)]
            if not pages:
                raise MachineProfileError(f"SDDS output {path} column {name!r} has no pages.")
            values = np.asarray(pages[0], dtype=object).reshape(-1).tolist()
            if not values:
                raise MachineProfileError(f"SDDS output {path} column {name!r} has no rows.")
            columns[name] = values
        return columns

    executable = shutil.which("sdds2stream")
    if executable is None:
        raise MachineProfileError(
            "Reading Elegant SDDS output requires either the legacy Python SDDS "
            "binding or the sdds2stream executable."
        )
    completed = subprocess.run(
        [
            executable,
            str(path),
            f"-columns={','.join(names)}",
            "-page=1",
            "-delimiter=|",
            "-noquotes",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown error"
        raise MachineProfileError(f"Failed to read SDDS output {path}: {detail}")

    rows = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        values = [value.strip() for value in line.split("|")]
        if len(values) != len(names):
            raise MachineProfileError(
                f"SDDS output {path} returned {len(values)} values for "
                f"{len(names)} requested columns."
            )
        rows.append(values)
    if not rows:
        raise MachineProfileError(f"SDDS output {path} has no rows on its first page.")
    return {
        name: [row[index] for row in rows]
        for index, name in enumerate(names)
    }


def _optional_float(value: object, *, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_lattice_overrides(
    lattice_overrides: LatticeOverrides | None,
    *,
    element_overrides: Mapping[str, float] | None,
    k1_element: str | None,
    k1: float | None,
) -> dict[str, dict[str, float | int | str]]:
    normalized: dict[str, dict[str, float | int | str]] = {
        str(element_id): {str(field_name): value for field_name, value in fields.items()}
        for element_id, fields in (lattice_overrides or {}).items()
    }

    for element_id, override in (element_overrides or {}).items():
        normalized.setdefault(str(element_id), {})["K1"] = override

    if k1_element is not None and k1 is not None:
        normalized.setdefault(k1_element, {})["K1"] = k1

    return normalized


def _apply_lattice_overrides(
    lattice: dict[str, dict[str, str]],
    overrides: Mapping[str, Mapping[str, float | int | str]],
) -> None:
    for element_id, field_overrides in overrides.items():
        try:
            element = lattice[element_id]
        except KeyError as exc:
            raise MachineProfileError(
                f"Model backend override references unknown element {element_id!r}."
            ) from exc

        for field_name, value in field_overrides.items():
            if field_name not in element:
                raise MachineProfileError(
                    f"Element {element_id!r} does not support {field_name!r} override "
                    "in the model backend."
                )
            element[field_name] = str(float(value))
