from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import epics.ca
from epics import caput, caput_many

from half_linac.src.shared.machine_profile.models import MachineProfile, MachineProfileError
from half_linac.src.shared.machine_profile.energy_spectrum import (
    resolve_default_energy_spectrum_station,
)
from half_linac.src.shared.machine_profile.pixel_geometry import resolve_element_image_geometry
from half_linac.src.shared.machine_profile.resolver import (
    get_workflow,
    list_elements,
    resolve_channel,
)

from .parser import (
    _load_bpm_centroids_from_sdds,
    _load_watch_image_from_sdds,
    _load_watch_scalar_from_sdds,
    _load_watch_rms_from_sdds,
)


EPICS_CONNECTION_TIMEOUT_S = 0.5
EPICS_PUT_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class VmBpmPublishSpec:
    element_id: str
    x_pv: str
    y_pv: str


@dataclass(frozen=True)
class VmWatchImagePublishSpec:
    source_watch_id: str
    target_element_id: str
    logical_channel: str
    pv_name: str
    pixel_shape: tuple[int, int]
    pixel_width_mm: float


@dataclass(frozen=True)
class VmWatchScalarPublishSpec:
    source_watch_id: str
    target_element_id: str
    logical_channel: str
    pv_name: str
    sdds_column: str


@dataclass(frozen=True)
class VmWatchRmsPublishSpec:
    source_watch_id: str
    x_pv: str | None
    y_pv: str | None


@dataclass(frozen=True)
class VmPublishPlan:
    bpm_specs: tuple[VmBpmPublishSpec, ...] = ()
    watch_image_specs: tuple[VmWatchImagePublishSpec, ...] = ()
    watch_scalar_specs: tuple[VmWatchScalarPublishSpec, ...] = field(default_factory=tuple)
    watch_rms_specs: tuple[VmWatchRmsPublishSpec, ...] = ()


def build_vm_publish_plan(profile: MachineProfile) -> VmPublishPlan:
    bpm_specs: list[VmBpmPublishSpec] = []
    for element in list_elements(profile, kind="bpm"):
        bpm_specs.append(
            VmBpmPublishSpec(
                element_id=element.id,
                x_pv=resolve_channel(profile, element.id, "x", "vm"),
                y_pv=resolve_channel(profile, element.id, "y", "vm"),
            )
        )

    watch_specs: list[VmWatchImagePublishSpec] = []
    if "beam_monitor" in profile.workflows:
        watch_specs.extend(_build_beam_monitor_watch_specs(profile))
    if "energy_spectrum" in profile.workflows:
        energy_spec = _build_energy_spectrum_watch_spec(profile)
        if energy_spec not in watch_specs:
            watch_specs.append(energy_spec)

    scalar_specs = [
        VmWatchScalarPublishSpec(
            source_watch_id=element.id,
            target_element_id=element.id,
            logical_channel="charge",
            pv_name=resolve_channel(profile, element.id, "charge", "vm"),
            sdds_column="Charge",
        )
        for element in list_elements(
            profile,
            kind="ct",
            logical_channel="charge",
            control_backend="vm",
        )
    ]

    rms_specs = []
    for element in list_elements(profile, kind="flag"):
        channels = []
        for channel in ("sigx", "sigy"):
            try:
                channels.append(resolve_channel(profile, element.id, channel, "vm"))
            except MachineProfileError:
                channels.append(None)
        if any(channels):
            rms_specs.append(VmWatchRmsPublishSpec(element.id, *channels))

    return VmPublishPlan(
        bpm_specs=tuple(bpm_specs),
        watch_image_specs=tuple(watch_specs),
        watch_scalar_specs=tuple(scalar_specs),
        watch_rms_specs=tuple(rms_specs),
    )


def reconcile_watch_scalar_sources(
    runtime_state: dict[str, Any],
    bootstrap_lattice: Mapping[str, Mapping[str, Any]],
    specs: Sequence[VmWatchScalarPublishSpec],
) -> bool:
    """Refresh diagnostic WATCH definitions without replacing operator lattice settings."""

    lattice = runtime_state.get("lattice")
    if not isinstance(lattice, dict):
        raise MachineProfileError("VM runtime state lattice must be a mapping.")
    usedline = runtime_state.get("usedline")
    if not isinstance(usedline, list):
        raise MachineProfileError("VM runtime state usedline must be a list.")

    changed = False
    for spec in specs:
        source_id = spec.source_watch_id
        source_definition = bootstrap_lattice.get(source_id)
        if source_definition is None:
            raise MachineProfileError(
                f"VM bootstrap lattice is missing scalar watch source {source_id}."
            )

        legacy_id = f"{source_id}S"
        if source_id not in lattice and legacy_id in lattice:
            lattice.pop(legacy_id)
            usedline[:] = [source_id if item == legacy_id else item for item in usedline]
            for element in lattice.values():
                if not isinstance(element, dict) or element.get("TYPE") != "LINE":
                    continue
                tokens = [token.strip() for token in str(element.get("LINE", "")).split(",")]
                replaced = [source_id if token == legacy_id else token for token in tokens]
                if replaced != tokens:
                    element["LINE"] = ",".join(replaced)
            context = runtime_state.get("usedline_context")
            if isinstance(context, dict):
                for key, value in tuple(context.items()):
                    if value == legacy_id:
                        context[key] = source_id
            changed = True

        desired = dict(source_definition)
        if lattice.get(source_id) != desired:
            lattice[source_id] = desired
            changed = True

    return changed


class VmPublisher:
    def publish_value(self, pv_name, value, *, label):
        """Confirm a prepared VM diagnostic before its input version becomes Ready."""
        return self._publish_one_best_effort(label=label, pv_name=pv_name, value=value, wait=True)

    def publish_bpms(self, plan: VmPublishPlan, bpmcen_path: str | Path) -> bool:
        bpm = _load_bpm_centroids_from_sdds(Path(bpmcen_path))
        spec_by_id = {spec.element_id: spec for spec in plan.bpm_specs}

        x_channels: list[str] = []
        y_channels: list[str] = []
        x_values: list[float] = []
        y_values: list[float] = []
        for element_id, data in bpm.items():
            spec = spec_by_id.get(element_id)
            if spec is None:
                continue
            x_channels.append(spec.x_pv)
            y_channels.append(spec.y_pv)
            x_values.append(data["Cx"])
            y_values.append(data["Cy"])

        x_ok = self._publish_many_best_effort("BPM X", x_channels, x_values)
        y_ok = self._publish_many_best_effort("BPM Y", y_channels, y_values)
        return x_ok and y_ok

    def publish_watch_images(
        self,
        plan: VmPublishPlan,
        *,
        lattice: Mapping[str, Mapping[str, Any]],
        usedline: Sequence[str],
        elegant_dir: str | Path,
    ) -> bool:
        elegant_dir = Path(elegant_dir)
        usedline_set = set(usedline)
        all_ok = True

        for spec in plan.watch_image_specs:
            element = lattice.get(spec.source_watch_id)
            if element is None:
                print(
                    "flag publish skipped for "
                    f"{spec.target_element_id}/{spec.logical_channel}: "
                    f"watch {spec.source_watch_id} not found in runtime lattice."
                )
                all_ok = False
                continue

            if spec.source_watch_id not in usedline_set:
                continue

            if element.get("TYPE") != "WATCH":
                print(
                    "flag publish skipped for "
                    f"{spec.target_element_id}/{spec.logical_channel}: "
                    f"{spec.source_watch_id} is not a WATCH element."
                )
                all_ok = False
                continue

            if str(element.get("MODE", "")).lower() != "coord":
                continue
            if str(element.get("DISABLE", "0")) != "0":
                continue

            watch_output_path = _resolve_watch_output_path(
                elegant_dir,
                spec.source_watch_id,
                element,
            )
            if not watch_output_path.is_file():
                print(
                    "flag publish skipped for "
                    f"{spec.target_element_id}/{spec.logical_channel}: "
                    f"missing watch output {watch_output_path.name}."
                )
                all_ok = False
                continue

            try:
                image = _load_watch_image_from_sdds(
                    watch_output_path,
                    pixel_shape=spec.pixel_shape,
                    pixel_width_mm=spec.pixel_width_mm,
                )
            except Exception as exc:
                print(
                    "flag publish skipped for "
                    f"{spec.target_element_id}/{spec.logical_channel}: {exc}"
                )
                all_ok = False
                continue

            if not self._publish_one_best_effort(
                label=f"flag {spec.target_element_id}/{spec.logical_channel}",
                pv_name=spec.pv_name,
                value=image,
            ):
                all_ok = False

        return all_ok

    def publish_watch_rms(self, plan, *, lattice, usedline, elegant_dir) -> bool:
        """Refresh existing VM width channels; invalidate unusable output."""
        all_ok = True
        for spec in plan.watch_rms_specs:
            if spec.source_watch_id not in usedline:
                continue
            widths = (float("nan"), float("nan"))
            try:
                element = lattice[spec.source_watch_id]
                mode = str(element.get("MODE", "")).strip("\"'").lower()
                if element.get("TYPE") != "WATCH" or mode not in {"coord", "coordinate", "coordinates"}:
                    raise RuntimeError("RMS source is not a coordinate WATCH")
                if float(element.get("DISABLE", 0)) != 0:
                    raise RuntimeError("RMS source WATCH is disabled")
                widths = _load_watch_rms_from_sdds(_resolve_watch_output_path(
                    Path(elegant_dir), spec.source_watch_id, element))
            except Exception as exc:
                print(f"RMS publication invalidated for {spec.source_watch_id}: {exc}")
                all_ok = False
            for pv_name, value in zip((spec.x_pv, spec.y_pv), widths):
                if pv_name and not self._publish_one_best_effort(
                    label=f"RMS {spec.source_watch_id}", pv_name=pv_name, value=value, wait=True,
                ):
                    all_ok = False
        return all_ok

    def publish_watch_scalars(
        self,
        plan: VmPublishPlan,
        *,
        lattice: Mapping[str, Mapping[str, Any]],
        usedline: Sequence[str],
        elegant_dir: str | Path,
    ) -> bool:
        elegant_dir = Path(elegant_dir)
        usedline_set = set(usedline)
        all_ok = True

        for spec in plan.watch_scalar_specs:
            element = lattice.get(spec.source_watch_id)
            error: str | None = None
            value = float("nan")

            if element is None:
                error = f"watch {spec.source_watch_id} not found in runtime lattice"
            elif spec.source_watch_id not in usedline_set:
                error = None
            elif element.get("TYPE") != "WATCH":
                error = f"{spec.source_watch_id} is not a WATCH element"
            elif str(element.get("MODE", "")).lower() not in {"parameter", "parameters"}:
                error = f"{spec.source_watch_id} is not in parameter mode"
            elif str(element.get("DISABLE", "0")) != "0":
                error = f"{spec.source_watch_id} is disabled"
            else:
                output_path = _resolve_watch_output_path(
                    elegant_dir,
                    spec.source_watch_id,
                    element,
                )
                if not output_path.is_file():
                    error = f"missing watch output {output_path.name}"
                else:
                    try:
                        value = _load_watch_scalar_from_sdds(
                            output_path,
                            spec.sdds_column,
                        )
                    except Exception as exc:
                        error = str(exc)

            if error is not None:
                print(
                    "scalar publish invalidated for "
                    f"{spec.target_element_id}/{spec.logical_channel}: {error}."
                )
                all_ok = False

            if not self._publish_one_best_effort(
                label=f"scalar {spec.target_element_id}/{spec.logical_channel}",
                pv_name=spec.pv_name,
                value=value,
            ):
                all_ok = False

        return all_ok

    def _publish_many_best_effort(self, label: str, pv_names, values) -> bool:
        if not pv_names:
            return True

        try:
            results = caput_many(
                pv_names,
                values,
                wait=False,
                connection_timeout=EPICS_CONNECTION_TIMEOUT_S,
                put_timeout=EPICS_PUT_TIMEOUT_S,
            )
        except epics.ca.ChannelAccessException as exc:
            print(f"{label} publish skipped: {exc}")
            return False
        except Exception as exc:
            print(f"{label} publish skipped: {exc}")
            return False

        failures = 0
        if results is not None:
            failures = sum(1 for result in results if result in (None, False))

        if failures:
            print(f"{label} publish incomplete: {failures}/{len(pv_names)} PV writes were not confirmed.")
            return False

        return True

    def _publish_one_best_effort(self, *, label: str, pv_name: str, value, wait: bool = False) -> bool:
        try:
            result = caput(
                pv_name,
                value,
                wait=wait,
                connection_timeout=EPICS_CONNECTION_TIMEOUT_S,
                timeout=EPICS_PUT_TIMEOUT_S,
            )
        except epics.ca.ChannelAccessException as exc:
            print(f"{label} publish skipped: {exc}")
            return False
        except Exception as exc:
            print(f"{label} publish skipped: {exc}")
            return False

        if result != 1:
            print(f"{label} publish incomplete: PV write was not confirmed for {pv_name}.")
            return False
        return True


def _build_beam_monitor_watch_specs(profile: MachineProfile) -> list[VmWatchImagePublishSpec]:
    specs: list[VmWatchImagePublishSpec] = []
    for element in list_elements(
        profile,
        kind="flag",
        logical_channel="image",
        control_backend="vm",
    ):
        pixel_geometry = resolve_element_image_geometry(
            profile,
            element.id,
            "vm",
        )
        specs.append(
            VmWatchImagePublishSpec(
                source_watch_id=element.id,
                target_element_id=element.id,
                logical_channel="image",
                pv_name=resolve_channel(profile, element.id, "image", "vm"),
                pixel_shape=pixel_geometry.shape,
                pixel_width_mm=pixel_geometry.pixel_width_mm,
            )
        )
    return specs


def _resolve_watch_output_path(
    elegant_dir: Path,
    source_watch_id: str,
    element: Mapping[str, Any],
) -> Path:
    filename = str(element.get("FILENAME") or f"{source_watch_id}.out").strip()
    filename = filename.strip("\"'")
    if not filename:
        filename = f"{source_watch_id}.out"

    output_path = Path(filename)
    if not output_path.is_absolute():
        output_path = elegant_dir / output_path
    return output_path


def _build_energy_spectrum_watch_spec(profile: MachineProfile) -> VmWatchImagePublishSpec:
    workflow = resolve_default_energy_spectrum_station(
        get_workflow(profile, "energy_spectrum")
    )
    flag_element = _require_non_empty_string(
        workflow.get("flag_element"),
        "workflows.energy_spectrum.flag_element",
    )
    logical_channel = _require_non_empty_string(
        workflow.get("flag_image_channel"),
        "workflows.energy_spectrum.flag_image_channel",
    )
    pixel_geometry = resolve_element_image_geometry(profile, flag_element, "vm")
    return VmWatchImagePublishSpec(
        source_watch_id=flag_element,
        target_element_id=flag_element,
        logical_channel=logical_channel,
        pv_name=resolve_channel(profile, flag_element, logical_channel, "vm"),
        pixel_shape=pixel_geometry.shape,
        pixel_width_mm=pixel_geometry.pixel_width_mm,
    )


def _require_non_empty_string(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MachineProfileError(f"{path} must be a non-empty string.")
    return value.strip()


__all__ = [
    "VmBpmPublishSpec",
    "VmPublisher",
    "VmPublishPlan",
    "VmWatchImagePublishSpec",
    "VmWatchScalarPublishSpec",
    "VmWatchRmsPublishSpec",
    "build_vm_publish_plan",
    "reconcile_watch_scalar_sources",
]
