from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import peak_widths

from .background_store import subtract_background, validate_background_image


WINDOWED_RMS = {f"Windowed RMS ±{n}σ": n for n in (3, 4, 5, 6)}


def _windowed_method(method):
    key = str(method).strip().lower()
    if key == "windowed rms":
        return "Windowed RMS ±4σ"
    return next((name for name in WINDOWED_RMS if name.lower() == key), None)


def gaussian(x_value, amplitude, center, sigma, offset):
    return amplitude * np.exp(-((x_value - center) ** 2) / (2 * sigma**2)) + offset


def reshape_beam_image(raw_image, pixel_shape, *, flip_y=False) -> np.ndarray:
    """Validate and reshape a flattened camera frame using ``(width, height)``."""
    width, height = (int(pixel_shape[0]), int(pixel_shape[1]))
    array = np.asarray(raw_image, dtype=float)
    expected = width * height
    if array.size != expected:
        raise ValueError(f"image size {array.size} does not match {(width, height)}")
    image = array.reshape((height, width))
    return np.flipud(image) if flip_y else image


@dataclass(frozen=True)
class GaussianProjectionFit:
    axis: np.ndarray
    projection: np.ndarray
    normalized_projection: np.ndarray | None = None
    fitted_projection: np.ndarray | None = None
    amplitude: float | None = None
    center: float | None = None
    sigma: float | None = None
    offset: float | None = None
    residual_rms: float | None = None
    error: str | None = None
    raw_projection: np.ndarray | None = None
    outlier_mask: np.ndarray | None = None
    window_diagnostics: dict | None = None

    @property
    def valid(self) -> bool:
        return self.sigma is not None and self.error is None

    @property
    def sigma_abs(self) -> float | None:
        if self.sigma is None:
            return None
        return abs(float(self.sigma))


@dataclass(frozen=True)
class BeamImageFitResult:
    x_axis: np.ndarray
    y_axis: np.ndarray
    cropped_image: np.ndarray
    x_projection: GaussianProjectionFit
    y_projection: GaussianProjectionFit
    status: str
    method: str = "Gaussian fit"
    message: str = ""

    @property
    def has_signal(self) -> bool:
        return self.status != "low_signal" and self.status != "empty_window"

    @property
    def valid(self) -> bool:
        return self.status == "valid" and self.x_projection.valid and self.y_projection.valid

    @property
    def sigx_mm(self) -> float | None:
        return self.x_projection.sigma_abs if self.valid else None

    @property
    def sigy_mm(self) -> float | None:
        return self.y_projection.sigma_abs if self.valid else None


def assess_projection_quality(
    projection: GaussianProjectionFit,
    *,
    min_sigma_pixels: float = 1.5,
    min_containment_sigma: float = 2.8,
    warning_containment_sigma: float = 3.0,
    max_edge_ratio: float = 0.05,
    max_fit_residual: float = 0.15,
) -> dict:
    """Classify whether a fitted projection is suitable for a size sample."""
    payload = {
        "status": "fit_failed",
        "usable": False,
        "sigma_pixels": None,
        "containment_sigma": None,
        "edge_ratio": None,
        "fit_residual": projection.residual_rms,
    }
    if getattr(projection, "window_diagnostics", None):
        payload["windowed_rms"] = projection.window_diagnostics
    if not projection.valid or projection.center is None or projection.sigma_abs is None:
        return payload

    axis = np.asarray(projection.axis, dtype=float)
    values = np.asarray(projection.projection, dtype=float)
    if axis.size < 2 or values.size != axis.size:
        return payload
    pixel_width = float(np.median(np.abs(np.diff(axis))))
    sigma = float(projection.sigma_abs)
    center = float(projection.center)
    sigma_pixels = sigma / pixel_width if pixel_width > 0 else 0.0
    margin = min(center - float(axis[0]), float(axis[-1]) - center)
    containment = margin / sigma if sigma > 0 else 0.0

    baseline = float(projection.offset or 0.0) * float(np.max(values))
    signal = np.clip(values - baseline, 0.0, None)
    peak = float(np.max(signal)) if signal.size else 0.0
    edge_bins = max(2, min(5, signal.size // 20))
    edge_level = max(float(np.mean(signal[:edge_bins])), float(np.mean(signal[-edge_bins:])))
    edge_ratio = edge_level / peak if peak > 0 else 1.0
    residual = projection.residual_rms

    if containment < min_containment_sigma or edge_ratio > max_edge_ratio:
        status = "clipped"
    elif sigma_pixels < min_sigma_pixels:
        status = "underresolved"
    elif residual is not None and residual > max_fit_residual:
        status = "poor_fit"
    elif containment < warning_containment_sigma:
        status = "containment_warning"
    else:
        status = "usable"
    payload.update(
        {
            "status": status,
            "usable": status in {"usable", "containment_warning"},
            "sigma_pixels": sigma_pixels,
            "containment_sigma": containment,
            "edge_ratio": edge_ratio,
        }
    )
    return payload


def fit_beam_image(
    image,
    *,
    extent: Sequence[float],
    xlim: Sequence[float] | None = None,
    ylim: Sequence[float] | None = None,
    method: str = "Gaussian fit",
    pixel_centers: bool = False,
) -> BeamImageFitResult:
    normalized_method = str(method).strip().lower()
    windowed = _windowed_method(method)
    if windowed:
        resolved_method = windowed
        pixel_centers = True
    elif normalized_method in {"gaussian", "gaussian fit", "gauss", "gauss fit"}:
        resolved_method = "Gaussian fit"
    elif normalized_method in {"rms", "rms moments", "moments"}:
        resolved_method = "RMS moments"
    elif normalized_method in {
        "robust rms",
        "robust rms moments",
        "robust projection rms",
        "despiked rms",
    }:
        resolved_method = "Robust RMS moments"
    else:
        raise ValueError(f"Unsupported beam profile method: {method!r}.")

    image_array = np.asarray(image, dtype=float)
    if image_array.ndim != 2:
        raise ValueError(f"beam image must be 2D, got shape {image_array.shape}")
    if windowed and not np.isfinite(image_array).all():
        raise ValueError("Windowed RMS needs finite image pixels")
    if len(extent) != 4:
        raise ValueError("extent must contain xmin, xmax, ymin, ymax")

    xmin, xmax, ymin, ymax = [float(value) for value in extent]
    x_bounds = tuple(float(value) for value in (xlim or (xmin, xmax)))
    y_bounds = tuple(float(value) for value in (ylim or (ymin, ymax)))

    if pixel_centers:
        x_axis_full = xmin + (np.arange(image_array.shape[1]) + 0.5) * (xmax - xmin) / image_array.shape[1]
        y_axis_full = ymin + (np.arange(image_array.shape[0]) + 0.5) * (ymax - ymin) / image_array.shape[0]
    else:
        x_axis_full = np.linspace(xmin, xmax, image_array.shape[1])
        y_axis_full = np.linspace(ymin, ymax, image_array.shape[0])
    x_mask = np.logical_and(x_axis_full > x_bounds[0], x_axis_full < x_bounds[1])
    y_mask = np.logical_and(y_axis_full > y_bounds[0], y_axis_full < y_bounds[1])

    x_axis = x_axis_full[x_mask]
    y_axis = y_axis_full[y_mask]
    cropped_image = image_array[y_mask, :][:, x_mask]

    if cropped_image.size == 0 or x_axis.size == 0 or y_axis.size == 0:
        empty_x = GaussianProjectionFit(axis=x_axis, projection=np.array([], dtype=float))
        empty_y = GaussianProjectionFit(axis=y_axis, projection=np.array([], dtype=float))
        return BeamImageFitResult(
            x_axis=x_axis,
            y_axis=y_axis,
            cropped_image=cropped_image,
            x_projection=empty_x,
            y_projection=empty_y,
            status="empty_window",
            method=resolved_method,
            message="selected image window does not contain any pixels",
        )

    x_projection = np.sum(cropped_image, axis=0)
    y_projection = np.sum(cropped_image, axis=1)
    max_x = float(np.max(x_projection)) if x_projection.size else 0.0
    max_y = float(np.max(y_projection)) if y_projection.size else 0.0

    if max_x <= 0.0 or max_y <= 0.0:
        return BeamImageFitResult(
            x_axis=x_axis,
            y_axis=y_axis,
            cropped_image=cropped_image,
            x_projection=GaussianProjectionFit(axis=x_axis, projection=x_projection),
            y_projection=GaussianProjectionFit(axis=y_axis, projection=y_projection),
            status="low_signal",
            method=resolved_method,
            message="beam image projections do not contain positive signal",
        )

    if windowed:
        def projection_handler(axis, values):
            return _windowed_projection(axis, values, WINDOWED_RMS[windowed])
    else:
        projection_handler = {
            "Gaussian fit": _fit_projection,
            "RMS moments": _moment_projection,
            "Robust RMS moments": _robust_moment_projection,
        }[resolved_method]
    x_fit = projection_handler(x_axis, x_projection)
    y_fit = projection_handler(y_axis, y_projection)
    errors = [fit.error for fit in (x_fit, y_fit) if fit.error]
    if errors:
        return BeamImageFitResult(
            x_axis=x_axis,
            y_axis=y_axis,
            cropped_image=cropped_image,
            x_projection=x_fit,
            y_projection=y_fit,
            status="fit_failed",
            method=resolved_method,
            message="; ".join(errors),
        )

    return BeamImageFitResult(
        x_axis=x_axis,
        y_axis=y_axis,
        cropped_image=cropped_image,
        x_projection=x_fit,
        y_projection=y_fit,
        status="valid",
        method=resolved_method,
    )


def analyze_beam_image(
    image,
    *,
    extent: Sequence[float],
    background=None,
    xlim: Sequence[float] | None = None,
    ylim: Sequence[float] | None = None,
    method: str = "Gaussian fit",
    roi=None,
    fit_vmin: float | None = None,
) -> tuple[np.ndarray, BeamImageFitResult]:
    """Prepare one camera frame and run the shared beam-profile analysis."""
    image_array = np.asarray(image, dtype=float)
    windowed = _windowed_method(method)
    if windowed and fit_vmin is not None:
        raise ValueError("Windowed RMS requires signed residuals. Disable vmin for fit.")
    if background is not None:
        if windowed:
            image_array = image_array - validate_background_image(background, image_array.shape)
        else:
            image_array = subtract_background(image_array, background)
    if roi is not None:
        from .roi import crop_image, roi_extent
        image_array, selected, _warnings = crop_image(image_array, roi)
        extent = roi_extent(extent, selected, np.asarray(image).shape)
    fit_image = image_array
    if fit_vmin is not None:
        if not np.isfinite(fit_vmin):
            raise ValueError("fit vmin must be finite")
        fit_image = np.where(image_array >= fit_vmin, image_array, 0.0)
    result = fit_beam_image(
        fit_image,
        extent=extent,
        xlim=xlim,
        ylim=ylim,
        method=method,
    )
    if windowed and background is not None:
        # Preserve the display convention, independently of the signed fit input.
        image_array = np.maximum(image_array, 0.)
    return image_array, result


def analyze_raw_beam_image(
    raw_image,
    *,
    pixel_shape,
    extent,
    background=None,
    roi=None,
    flip_y=False,
    full_frame_for_roi=False,
    analyzer=None,
):
    """Prepare a raw camera frame and run the standard beam-image analysis.

    When ``full_frame_for_roi`` is true, return the oriented, background-
    subtracted full frame for display while the fit result still comes from
    the selected ROI. Fit thresholds remain analysis-only.
    """
    image = reshape_beam_image(raw_image, pixel_shape, flip_y=flip_y)
    if flip_y and background is not None:
        background = np.flipud(np.asarray(background))
    display_image = (
        subtract_background(image, background)
        if background is not None
        else image
    )
    analyze = analyze_beam_image if analyzer is None else analyzer
    analysis = analyze(
        image,
        extent=extent,
        background=background,
        roi=roi,
    )
    if full_frame_for_roi:
        return display_image, analysis[1]
    return analysis


def _windowed_projection(axis, projection, selected):
    """Estimate a linear pedestal from the margins and integrate signed moments."""
    def invalid(message, diagnostics=None):
        return GaussianProjectionFit(axis, projection, error=message, window_diagnostics=diagnostics)

    if axis.size < 12 or not np.isfinite(projection).all():
        return invalid("Windowed RMS needs a finite projection with background on both sides")
    guide = _fit_projection(axis, projection)
    if not guide.valid:
        return invalid(f"Windowed RMS Gaussian guide failed: {guide.error}")
    center, sigma = guide.center, guide.sigma_abs
    pitch = float(axis[1] - axis[0])
    left = center - axis[0] + pitch/2
    right = axis[-1] - center + pitch/2
    # Reserve at least five independent background bins on each side of
    # the widest complete window. All smaller windows use that same pedestal.
    margin = min(left, right)
    covered = [n for n in WINDOWED_RMS.values() if margin >= n*sigma + 5*pitch]
    if not covered:
        return invalid("Windowed RMS needs more background outside ±3σ. Enlarge the ROI.")
    count = min(max(5, axis.size // 10), int((margin - max(covered)*sigma) / pitch))
    ends = (slice(None, count), slice(-count, None))
    x0, x1 = (float(np.median(axis[s])) for s in ends)
    y0, y1 = (float(np.median(projection[s])) for s in ends)
    pedestal = y0 + (axis-x0) * ((y1-y0)/(x1-x0))
    signal = projection - pedestal
    noise = float(1.4826 * np.median(np.abs(np.r_[signal[:count], signal[-count:]])))
    # An unresolved fluctuation can produce a very high fitted peak between
    # pixels. Require the peak to be visible in the data as well.
    observed = float(signal[np.argmin(np.abs(axis-center))])
    amplitude = min(observed, float(guide.amplitude * np.max(projection)))
    if amplitude <= max(5*noise, 1e-12*np.max(np.abs(projection))):
        return invalid("Windowed RMS Gaussian peak is too weak relative to the background")

    values = {}
    centers = {}
    for n in covered:
        half = n*sigma
        # Fractional boundary bins keep the integration continuous as the spot moves.
        overlap = np.clip((half - np.abs(axis-center))/pitch + .5, 0., 1.)
        weights = signal * overlap
        total = float(weights.sum())
        if total <= 0 or np.count_nonzero(overlap) < 3:
            continue
        mean = float(np.dot(weights, axis) / total)
        variance = float(np.dot(weights, (axis-mean)**2) / total)
        if not (abs(mean-center) < half and 0 < variance <= half**2):
            continue
        centers[n] = mean
        values[str(n)] = float(np.sqrt(variance))
    diag = dict(selected=selected, gaussian_center_mm=center, gaussian_sigma_mm=sigma,
                background_left=y0, background_right=y1, background_noise=noise, background_bins=count,
                widths_mm=values)
    if str(selected) not in values:
        message = ("enlarge ROI to contain window and background" if selected not in covered
                   else "invalid signed moments")
        return invalid(f"Windowed RMS ±{selected}σ: {message}", diag)
    return GaussianProjectionFit(
        axis, signal, normalized_projection=signal / np.max(signal),
        raw_projection=projection, center=centers[selected], sigma=values[str(selected)],
        window_diagnostics=diag,
    )


def _moment_projection(axis: np.ndarray, projection: np.ndarray) -> GaussianProjectionFit:
    if axis.size == 0 or projection.size == 0:
        return GaussianProjectionFit(
            axis=axis,
            projection=projection,
            error="projection is empty",
        )

    weights = np.clip(np.asarray(projection, dtype=float), 0.0, None)
    total = float(np.sum(weights))
    peak = float(np.max(weights)) if weights.size else 0.0
    if not np.isfinite(total) or total <= 0.0 or not np.isfinite(peak) or peak <= 0.0:
        return GaussianProjectionFit(
            axis=axis,
            projection=projection,
            error="projection does not contain positive signal",
        )

    center = float(np.sum(axis * weights) / total)
    variance = float(np.sum(weights * (axis - center) ** 2) / total)
    normalized = weights / peak
    return GaussianProjectionFit(
        axis=axis,
        projection=projection,
        normalized_projection=normalized,
        center=center,
        sigma=float(np.sqrt(max(variance, 0.0))),
    )


def _robust_moment_projection(
    axis: np.ndarray,
    projection: np.ndarray,
    *,
    half_window: int = 4,
    threshold_sigma: float = 6.0,
    max_spike_width: int = 3,
) -> GaussianProjectionFit:
    """Calculate RMS moments after replacing only narrow positive outliers.

    A local median supplies the smooth trend and the local MAD supplies the
    noise scale. Runs wider than ``max_spike_width`` are retained so that
    broad, potentially physical beam structure is not silently removed.
    """
    if axis.size == 0 or projection.size == 0:
        return GaussianProjectionFit(
            axis=axis,
            projection=projection,
            error="projection is empty",
        )

    raw = np.clip(np.asarray(projection, dtype=float), 0.0, None)
    total = float(np.sum(raw))
    peak = float(np.max(raw)) if raw.size else 0.0
    if not np.isfinite(total) or total <= 0.0 or not np.isfinite(peak) or peak <= 0.0:
        return GaussianProjectionFit(
            axis=axis,
            projection=projection,
            error="projection does not contain positive signal",
        )

    trend = np.empty_like(raw)
    local_scale = np.empty_like(raw)
    for index in range(raw.size):
        start = max(0, index - half_window)
        stop = min(raw.size, index + half_window + 1)
        window = raw[start:stop]
        median = float(np.median(window))
        trend[index] = median
        local_scale[index] = 1.4826 * float(np.median(np.abs(window - median)))

    numerical_floor = max(
        np.finfo(float).eps * max(peak, 1.0) * 32.0,
        1.0e-12 * max(peak, 1.0),
    )
    candidate = (raw - trend) > np.maximum(
        threshold_sigma * local_scale,
        numerical_floor,
    )
    outlier_mask = np.zeros(raw.shape, dtype=bool)
    candidate_indices = np.flatnonzero(candidate)
    if candidate_indices.size:
        run_starts = np.r_[0, np.flatnonzero(np.diff(candidate_indices) > 1) + 1]
        run_stops = np.r_[run_starts[1:], candidate_indices.size]
        for start, stop in zip(run_starts, run_stops):
            run = candidate_indices[start:stop]
            if run.size <= max_spike_width:
                outlier_mask[run] = True

    cleaned = raw.copy()
    cleaned[outlier_mask] = trend[outlier_mask]
    cleaned_total = float(np.sum(cleaned))
    if not np.isfinite(cleaned_total) or cleaned_total <= 0.0:
        return GaussianProjectionFit(
            axis=axis,
            projection=cleaned,
            raw_projection=np.asarray(projection, dtype=float),
            outlier_mask=outlier_mask,
            error="despiked projection does not contain positive signal",
        )

    center = float(np.sum(axis * cleaned) / cleaned_total)
    variance = float(np.sum(cleaned * (axis - center) ** 2) / cleaned_total)
    raw_normalized = raw / peak
    cleaned_normalized = cleaned / peak
    residual_rms = float(np.sqrt(np.mean((raw_normalized - cleaned_normalized) ** 2)))
    return GaussianProjectionFit(
        axis=axis,
        projection=cleaned,
        normalized_projection=raw_normalized,
        fitted_projection=cleaned_normalized,
        center=center,
        sigma=float(np.sqrt(max(variance, 0.0))),
        residual_rms=residual_rms,
        raw_projection=np.asarray(projection, dtype=float),
        outlier_mask=outlier_mask,
    )


def _gaussian_peak_guess(axis, normalized, pixel_step):
    peak = int(np.argmax(normalized))
    peak_height = normalized[peak]
    if peak_height <= max(normalized[0], normalized[-1]):
        return None

    # Measure the width at half the peak height above its prominence baseline.
    _, half_heights, left_edges, right_edges = peak_widths(normalized, [peak], rel_height=0.5)
    left, right = left_edges[0], right_edges[0]
    if not 0 < left < peak < right < axis.size - 1:
        return None

    left_position, right_position = np.interp([left, right], np.arange(axis.size), axis)
    fwhm = abs(right_position - left_position)
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    offset = 2 * half_heights[0] - peak_height
    return [float(peak_height - offset), float(axis[peak]), max(sigma, pixel_step), float(offset)]


def _fit_projection(axis: np.ndarray, projection: np.ndarray) -> GaussianProjectionFit:
    if axis.size == 0 or projection.size == 0:
        return GaussianProjectionFit(
            axis=axis,
            projection=projection,
            error="projection is empty",
        )

    max_projection = float(np.max(projection))
    if max_projection <= 0.0:
        return GaussianProjectionFit(
            axis=axis,
            projection=projection,
            error="projection does not contain positive signal",
        )

    normalized = projection / max_projection
    if axis.size < 4 or projection.size < 4:
        return GaussianProjectionFit(
            axis=axis,
            projection=projection,
            normalized_projection=normalized,
            error="projection has too few points for Gaussian fitting",
        )

    offset = float(np.min(normalized))
    signal = normalized - offset
    total = float(np.sum(signal))
    if not np.isfinite(total) or total <= 0.0:
        return GaussianProjectionFit(
            axis=axis,
            projection=projection,
            normalized_projection=normalized,
            error="projection does not contain finite beam contrast",
        )
    center = float(np.sum(axis * signal) / total)
    sigma = float(np.sqrt(np.sum(signal * (axis - center) ** 2) / total))
    pixel_step = float(np.min(np.abs(np.diff(axis))))
    moment_guess = [float(np.max(signal)), center, max(sigma, pixel_step), offset]
    peak_guess = _gaussian_peak_guess(axis, normalized, pixel_step)
    initial_guesses = [moment_guess] if peak_guess is None else [peak_guess, moment_guess]

    for initial_guess in initial_guesses:
        try:
            popt, _pcov = curve_fit(gaussian, axis, normalized, p0=initial_guess, maxfev=5000)
            if not np.all(np.isfinite(popt)) or popt[0] <= 0 or abs(popt[2]) <= 0:
                raise ValueError("Gaussian fit returned invalid beam parameters")
        except (RuntimeError, ValueError, ZeroDivisionError, FloatingPointError) as exc:
            error = str(exc)
        else:
            break
    else:
        return GaussianProjectionFit(
            axis=axis,
            projection=projection,
            normalized_projection=normalized,
            error=error,
        )

    fitted = gaussian(axis, popt[0], popt[1], popt[2], popt[3])
    residual_rms = float(np.sqrt(np.mean((fitted - normalized) ** 2)))
    return GaussianProjectionFit(
        axis=axis,
        projection=projection,
        normalized_projection=normalized,
        fitted_projection=fitted,
        amplitude=float(popt[0]),
        center=float(popt[1]),
        sigma=float(popt[2]),
        offset=float(popt[3]),
        residual_rms=residual_rms,
    )
