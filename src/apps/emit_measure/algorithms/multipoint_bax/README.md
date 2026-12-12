# Offline Multipoint-BAX

This coordinate-domain ordinary-GP baseline is separate from the neighboring
`infobax/` fixed-pool engine and its historical checkpoints. No GUI starts this
engine; it performs no device I/O. ICT constraints and transport-consistent
model priors are not implemented here. The existing engine retains its features.

## Interface

```python
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import (
    Config, Domain, MultipointBAX, Observation, ScanObjective,
)

domain = Domain((3.3, 3.8, 39.8), (3.9, 4.6, 47.8), (1.61, 1.67), 2224., "x")
# Supply transport(k1_array, plane) -> frozen lattice rows [r11, r12_in_m].
objective = ScanObjective(domain, transport, transport_id="frozen-lattice-fingerprint")
core = MultipointBAX(domain, objective, Config(noise_std_mm=0.01))
suggestion = core.propose()
# An external OFFLINE evaluator supplies widths, not an emittance oracle.
core.observe(Observation("measurement-1", suggestion.current_a, suggestion.k1,
                         {"x": measured_width_mm}))
recommendation = core.recommend()
checkpoint = core.to_checkpoint()
restored = MultipointBAX.from_checkpoint(objective, checkpoint)
```

`Domain` defines physical current bounds, continuous K1 bounds, kinetic energy
in MeV and target `x`, `y` or `xy` (geometric mean of normalized projected
emittances). Both required widths are observed at the same query. Widths/errors
are in mm; emittances are mm mrad. Repeated coordinates are allowed; measurement
identifiers are unique. `record_failure` records unsuccessful attempts and
consumes budget. Observations are copied on submission.

Noise means the standard error of the submitted width, not necessarily
shot-to-shot jitter. Defaults are benchmark settings, **not** a HALF calibration.
`Observation.errors_mm` overrides the configured training error; information
gain for future queries uses the configured noise. This does not yet model an
unknown location-dependent future noise level.

Checkpoints contain engine version, domain, virtual-scan fingerprint, ordered
observations, failures, trained GP parameters, search seeds/minima and pending
suggestion. Streams derive deterministically from seed and attempt number.
Recovery requires the same frozen transport. Bitwise reproducibility assumes
the same Python/NumPy/SciPy/BLAS environment. Old checkpoints are rejected.

## Method and explicit approximations

Method reference: Miskovich et al., *Multipoint-BAX: A New Approach for Efficiently
Tuning Particle Accelerator Emittance via Virtual Objectives*, Algorithm 1:
https://arxiv.org/html/2209.04587v5#S3.

- Each plane uses a float64 ARD RBF GP on **width**, with empirical constant mean,
  marginal-likelihood trained kernel parameters and fixed known observation errors.
- Consistent posterior functions use random Fourier prior features plus an
  exact-kernel Matheron correction, including the training-noise draw. Finite
  features approximate the prior covariance. Functions remain fixed inside a search.
- Inner optimization minimizes virtual emittance over continuous currents.
  Reconstruction is the vectorized equivalent of the shared unweighted scaled
  beam-matrix solve. Analytic sample/objective gradients accelerate local searches.
- Outer optimization maximizes output-information over currents **and** K1.
  Every search uses fresh Sobol points, faces/corners and bounded local searches.
  Previous minima are extra starts, not the allowable domain.

Output-information uses the output-neighborhood Gaussian moment approximation
from the author's **general BAX** implementation:
https://github.com/willieneis/bayesian-algorithm-execution/blob/main/bax/acq/acquisition.py
(`BaxAcqFunction.acq_out_normal`, inspected blob
`b796d14afabcd219d7bb2532cc0c8fd3326ad001`). The mathematical operations are
implemented locally; that repository is not a runtime dependency. This does
not claim to reproduce the complete original LCLS implementation.

Deliberate local approximations requiring sensitivity checks:

1. The virtual scan uses 21 points spanning the specified range, rather than the
   paper's adaptive virtual scan. Actual queries remain continuous. The range
   must permit reconstruction; automatic waist finding is not implemented.
2. Execution paths are compressed to a deterministic space-filling subset
   (`path_support`) plus the full scan at each sample minimizer. Latent path
   values condition the GP with numerical jitter, not measured-data noise.
3. Nearest minimizers in normalized current space define output neighborhoods
   (`output_neighbors`, including all ties at the neighborhood radius); invalid algorithm outputs form a separate group.
   Conditional mixtures use Gaussian moment matching, including cross-plane
   covariance of their means. Scores can be negative because this is approximate.
4. Local optimization, Fourier features, sample counts and neighborhood/support
   sizes do not certify a global optimum. Reports retain configuration and source
   hashes so comparisons can account for these choices.
5. Recommendation minimizes conditional mean emittance subject to a minimum
   valid sample fraction (default 0.75), and reports that fraction plus a
   conditional 95% interval. Invalid samples are counted. A prediction is never
   labeled verified improvement or certain physical validity.

There is no calibrated convergence detector. Near-zero/negative information or
insufficient valid outputs triggers one independently seeded review with doubled
samples, support and search coverage; persistent problems return explicit status.
Nonfinite covariance failures also produce diagnostics. No fallback silently
switches to EI, random search or ascending-index selection.

## Offline validation

Use the repository environment; neither command starts IOC, elegant or a GUI:

```bash
python scripts/benchmark_emit_multipoint_bax.py --profile smoke --jobs 4 \
  --output-dir runs/multipoint-bax/smoke
python scripts/benchmark_emit_multipoint_bax.py --profile full --jobs 4 \
  --output-dir runs/multipoint-bax/full
python scripts/diagnose_emit_multipoint_bax.py \
  --output runs/multipoint-bax/sensitivity.json
```

Full defaults: 20 seeds, 200 width queries, three analytic cases, two noise levels,
BAX/random/full-scan BO. `--config` accepts JSON Config overrides; `--target xy`
tests both planes. Smoke reduces numerical effort, virtual scan points, seeds
and budget and must not be presented as a full benchmark.

Cases have known interior, boundary or multimodal minima. They are **analytic
thin-lens examples, not original LCLS or validated HALF simulations**. The core
receives no ground-truth evaluator. Evaluator-only truth checks are never trained
on. A final independent full scan is reserved inside the query budget; failed
measurements also count. BO can leave a remainder smaller than one scan.
Virtual queries and evaluator-only truth checks do not consume the measurement
budget; reported runtime includes model computation. BAX/random share initial joint-domain samples; BO needs full
scans and its different initialization is charged to the same total budget.

Each task, including failures, produces JSON. Results report availability,
independent verification, conditional regret, target hits, runtime, query histories
and checkpoints. A low reference regret without usable verification is not a
verification success. No test requires a published speedup or universal superiority
over BO. Numerical tests compare GP moments, function samples, entropy formulas,
objective reconstruction, gradients, search, failure handling and checkpoint replay.

The sensitivity audit holds the history and query locations fixed and changes
feature/sample count, neighborhood size, path support and search effort. It also
includes an independently seeded baseline. Rank changes mix finite-sample
variation with approximation effects; a single audit is not a convergence proof.

Repository validation results and migration notes:
[offline validation](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_VALIDATION.md).
