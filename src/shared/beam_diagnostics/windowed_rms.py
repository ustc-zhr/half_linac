"""Windowed image moments with a planar local background."""
import numpy as np


def local_window_rms(image, fit):
    """Return x/y RMS in the fitted 4σ ellipse using signed background residuals."""
    x, y = fit.x_axis, fit.y_axis
    # The projection fitter excludes the two endpoint pixels of the supplied ROI.
    cropped = image[1:-1, 1:-1]
    widths = np.array([fit.sigx_mm, fit.sigy_mm])
    center = np.array([fit.x_projection.center, fit.y_projection.center])
    if (cropped.shape != (len(y), len(x))
            or np.any(center - 5 * widths <= [x[0], y[0]])
            or np.any(center + 5 * widths >= [x[-1], y[-1]])):
        raise ValueError("Beam or background margin reaches the image ROI edge")

    u, v = (x - center[0]) / widths[0], (y - center[1]) / widths[1]
    ix, iy = abs(u) <= 7, abs(v) <= 7
    u, v = np.meshgrid(u[ix], v[iy])
    cropped = cropped[np.ix_(iy, ix)]
    radius_squared = u**2 + v**2
    annulus = (radius_squared >= 5.5**2) & (radius_squared <= 7**2)
    sky = cropped[annulus]
    if sky.size < 3:
        raise ValueError("Insufficient local background pixels")
    low, high = np.quantile(sky, (0.005, 0.95))
    side = annulus & (cropped >= low) & (cropped <= high)
    design = np.column_stack((np.ones(side.sum()), u[side], v[side]))
    coefficients, _, rank, _ = np.linalg.lstsq(design, cropped[side], rcond=None)
    if rank != 3:
        raise ValueError("Local background plane is underdetermined")
    b0, bx, by = coefficients
    inside = radius_squared <= 4**2
    weights = (cropped - (b0 + bx * u + by * v))[inside]
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("No positive net beam signal")
    coordinates = np.stack((u[inside], v[inside]))
    shifted = coordinates - ((coordinates @ weights) / total)[:, None]
    variance = (shifted**2 @ weights) / total
    if not np.isfinite(variance).all() or np.any(variance <= 0):
        raise ValueError("Invalid beam moment after background subtraction")
    return np.sqrt(variance) * widths
