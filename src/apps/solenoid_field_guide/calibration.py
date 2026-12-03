"""Solenoid Field Guide recommendations using the shared HALF excitation data."""

from dataclasses import dataclass

from half_linac.src.shared.solenoid_calibration import (
    CalibrationCatalog, CalibrationError, MagnetCalibration, default_calibration_path, load_calibrations,
)

__all__ = [
    "CalibrationCatalog", "CalibrationError", "MagnetCalibration", "MagnetRecommendation",
    "default_calibration_path", "load_calibrations", "recommend_single",
]


@dataclass(frozen=True)
class MagnetRecommendation:
    element_id: str
    current: float
    peak_field: float
    integral_field: float


def recommend_single(calibration: MagnetCalibration, target: float, quantity: str) -> MagnetRecommendation:
    if target <= 0:
        raise CalibrationError("Target field must be greater than zero.")
    if quantity == "integral":
        current = calibration.current_from_integral(target)
    elif quantity == "peak":
        current = calibration.current_from_peak(target)
    else:
        raise CalibrationError(f"Unknown target quantity: {quantity}")
    if not calibration.machine_current_limit.contains(current):
        raise CalibrationError(
            f"Recommended current {current:g} A is outside machine limit "
            f"{calibration.machine_current_limit.describe()}."
        )
    peak = calibration.peak_from_current(current)
    return MagnetRecommendation(calibration.element_id, current, peak, calibration.integral_from_current(current))
