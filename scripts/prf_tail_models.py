"""Transport-constrained comparison of centered, normalized 1D PRF profiles."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


MODELS = ("A", "B", "B2", "C0", "C")
# Linear near zero (including negative residuals), logarithmic for bright bins.
SOFT_SCALE = 2e-4


@dataclass
class Profiles:
    k: np.ndarray
    transfer: np.ndarray  # R11, R12 or R33, R34 in m/rad convention
    axis: np.ndarray      # mm, relative to the measured Gaussian center
    signal: np.ndarray    # signed mass per bin, one mean profile per K1
    guide: np.ndarray     # measured Gaussian sigma, diagnostic only


def folds(k, scheme, count=5):
    """Never split repeats of a K1 between training and evaluation."""
    unique, ids = np.unique(k, return_inverse=True)
    if len(unique) < 2*count:
        raise ValueError("Need at least twice as many distinct K1 settings as folds")
    if scheme == "blocked":
        groups = np.array_split(np.arange(len(unique)), count)
    elif scheme == "interleaved":
        groups = [np.arange(i, len(unique), count) for i in range(count)]
    else:
        raise ValueError(scheme)
    for group in groups:
        yield np.isin(ids, group)


def covariance(par):
    # Cholesky factor in a well-scaled basis of the transport rows.
    l = np.array([[par[0], 0.], [par[1], par[2]]])
    return l @ l.T


def components(model, par, rows):
    """Return (weight, variance vector) after convolution with a common PSF."""
    def variance(p):
        return np.sum((rows @ covariance(p)) * rows, axis=1)

    core = variance(par[:3])
    if model == "B2":
        a, s, b, t = par[3:]
        return [(1.-a-b, core), (a, core+s*s), (b, core+t*t)]
    beams = [(1., core)]
    if model in ("C0", "C"):
        beams = [(1.-par[3], core), (par[3], variance(par[4:7]))]
    if model in ("B", "C"):
        fraction, width = par[-2:]
        return [(w*(1.-fraction), v) for w, v in beams] + [
            (w*fraction, v + width**2) for w, v in beams]
    return beams


def predict(model, par, rows, axis):
    # Gaussian densities at the same relative bin centers. Normalize the
    # mixture once over the finite field, not each component separately.
    x2 = axis[None, :]**2
    density = sum(w * np.exp(-.5*x2/v[:, None])/np.sqrt(v[:, None])
                  for w, v in components(model, par, rows))
    return density / density.sum(axis=1, keepdims=True)


def blur_equivalence(rows, fixed_blur):
    """Can a second beam covariance mimic model B's fixed variance over this scan?"""
    a, b = rows.T
    design = np.column_stack([a*a, 2*a*b, b*b])
    v, _, rank, _ = np.linalg.lstsq(design, np.ones(len(rows)), rcond=None)
    if rank != 3:
        raise ValueError("Optics scan cannot identify three second moments")
    delta = np.array([[v[0], v[1]], [v[1], v[2]]]) * fixed_blur["psf_sigma_mm"]**2
    core = np.asarray(fixed_blur["core_cov"])
    second = core + delta
    equivalent = core + fixed_blur["psf_fraction"]*delta
    physical = bool(np.linalg.eigvalsh(second).min() > 0)
    return dict(max_relative_variance_residual=float(np.max(np.abs(design @ v - 1.))),
                alternative_second_cov=second.tolist(), positive_definite=physical,
                alternative_epsilon_mm_mrad=float(np.sqrt(np.linalg.det(equivalent))) if physical else None)


def fit_profiles(data, model, train, soft_scale=SOFT_SCALE):
    if model not in MODELS:
        raise ValueError(model)
    matrix = data.transfer[train]
    if np.linalg.matrix_rank(np.column_stack((matrix**2, matrix[:, 0]*matrix[:, 1]))) < 3:
        raise ValueError("Optics scan cannot identify three second moments")
    # Whiten using training optics only. Transform fitted covariance back to
    # the quad entrance for reporting (mm, mrad).
    basis = np.linalg.inv(np.linalg.cholesky(matrix.T @ matrix/len(matrix)).T)
    rows = data.transfer @ basis
    x, y = rows[train].T
    coeff = np.linalg.lstsq(np.column_stack([x*x, 2*x*y, y*y]),
                            data.guide[train]**2, rcond=None)[0]
    mat = np.array([[coeff[0], coeff[1]], [coeff[1], coeff[2]]])
    eig, rot = np.linalg.eigh(mat)
    seed = np.linalg.cholesky((rot * np.maximum(eig, .001**2)) @ rot.T)
    base = np.array([seed[0, 0], seed[1, 0], seed[1, 1]])
    scale = np.median(data.guide[train])
    fov = data.axis[-1]
    lower, upper = [.001, -fov, .001], [fov]*3
    seeds = [list(base)]
    if model == "B2":
        lower += [0., .001]*2
        upper += [.45, fov]*2
        seeds = [[*base, .2, scale, .03, scale*4], [*base, .1, scale*2, .02, scale*6]]
    if model in ("C0", "C"):
        lower += [0., *lower]
        upper += [.45, *upper]
        seeds = [[*base, .12, *(base*2.5)], [*base, .05, scale*2, 0., scale*2]]
    if model in ("B", "C"):
        lower += [0., .001]
        upper += [.45, fov]
        seeds = [s + [.1, scale*1.7] for s in seeds] + [seeds[0] + [.03, scale*4]]
    observed = np.arcsinh(data.signal[train]/soft_scale)

    def residual(p):
        return (np.arcsinh(predict(model, p, rows[train], data.axis)/soft_scale) - observed).ravel()

    results = [least_squares(residual, np.clip(s, lower, upper), bounds=(lower, upper),
                             x_scale="jac", max_nfev=300) for s in seeds]
    ok = [r for r in results if r.success and np.isfinite(r.cost)]
    if not ok:
        raise RuntimeError(f"No converged {model} fit")
    fit = min(ok, key=lambda r: r.cost)
    p = fit.x
    core = basis @ covariance(p) @ basis.T
    info = dict(core_cov=core.tolist(), parameters=len(p), loss=float(fit.cost),
                converged_starts=len(ok), starts=len(results),
                at_bound=bool(np.any(np.isclose(p, lower, atol=1e-5) | np.isclose(p, upper, atol=1e-5))))
    if model in ("C0", "C"):
        halo = basis @ covariance(p[4:7]) @ basis.T
        info.update(second_fraction=p[3], second_cov=halo.tolist())
    if model == "B2":
        info.update(psf_terms=sorted([[p[3], p[4]], [p[5], p[6]]], key=lambda pair: pair[1]))
    if model in ("B", "C"):
        info.update(psf_fraction=p[-2], psf_sigma_mm=p[-1])
    beam = (1.-p[3])*core+p[3]*halo if model in ("C0", "C") else core
    eps = np.sqrt(np.linalg.det(beam))
    info.update(implied_epsilon_mm_mrad=eps, implied_beta_m=beam[0, 0]/eps, implied_alpha=-beam[0, 1]/eps)
    return predict(model, p, rows, data.axis), info


def score(data, predicted):
    """Independent of training loss. One error per unique held-out K1."""
    diff = predicted - data.signal
    radius = np.abs(data.axis[None, :])/data.guide[:, None]
    tail = (radius >= 3) & (radius < 6)
    core = radius < 3
    measured = (data.signal*tail).sum(1)/(data.signal*core).sum(1)
    estimate = (predicted*tail).sum(1)/(predicted*core).sum(1)
    return dict(l1_pct=100*np.abs(diff).sum(1),
                tail_l1_pct=100*(np.abs(diff)*tail).sum(1),
                tail_error_pp=100*np.abs(estimate-measured),
                observed_tail_pct=100*measured, predicted_tail_pct=100*estimate)


def validate(data, scheme, soft_scale=SOFT_SCALE):
    results, predictions = {}, {}
    for model in MODELS:
        prediction = np.empty_like(data.signal)
        fits = []
        for test in folds(data.k, scheme):
            pred, info = fit_profiles(data, model, ~test, soft_scale)
            prediction[test] = pred[test]
            fits.append(dict(test_k1=data.k[test].tolist(), **info))
        scores = score(data, prediction)
        results[model] = dict(means={key: float(np.mean(v)) for key, v in scores.items()},
                              folds=fits, scores={key: v.tolist() for key, v in scores.items()})
        predictions[model] = prediction
    return results, predictions
