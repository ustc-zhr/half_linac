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

Initialization defaults to `initial_design="paired_scans"`: ten measurements are
two space-filling current settings, each scanned at five K1 values
including both limits. This is a measurement design, not a physical GP prior or
an allowable-current pool. Subsequent searches remain continuous. Each initial
curve needs at least three points; budgets of three to five initial queries use
one curve. Failed initial measurements are billed and retried at the same design
point. `stratified` joint sampling and the previous `random` policy remain available
for controlled comparisons. BAX and the random-query comparator share the policy.

Noise means the standard error of the submitted width, not necessarily
shot-to-shot jitter. Defaults are benchmark settings, **not** a HALF calibration.
`Observation.errors_mm` overrides the configured training error; information
gain for future queries uses the configured noise. This does not yet model an
unknown location-dependent future noise level.

Checkpoints contain engine version, domain, virtual-scan fingerprint, ordered
observations, failures, trained GP parameters, search seeds/minima and pending
suggestion. Streams derive deterministically from seed, initial-design progress
and attempt number.
Recovery requires the same frozen transport. Bitwise reproducibility assumes
the same Python/NumPy/SciPy/BLAS environment. Fixed-pool checkpoints are rejected.
Version-v2 continuous checkpoints retain their original random initialization;
version-v3 checkpoints store the policy explicitly. Both retain the legacy
`analytic_marginal` information estimator. Version v4 saves the estimator and
quadrature order; new runs default to `mixture_marginal` with order 16.
Version v5 adds a selectable scan backend; v2–v4 checkpoints retain the fixed
scan and their original information estimator.
Version v6 adds bounded scan controls and retains v5 two-stage replay.

Two experimental options are available for controlled offline comparisons:

- `information_estimator="gaussian_neighborhood"` replaces each output's path
  mixture by its full-covariance Gaussian moments, then integrates MI against
  the mixture of those Gaussians. It retains cross-plane covariance and the
  finite-output entropy bound, but discards within-neighborhood mixture shape.
- `max_relative_emittance_error=0.7` rejects reconstructed scans whose residual
  least-squares emittance error exceeds 70%, separately for each required plane.
  Set the same limit on `Config` and `ScanObjective`; the benchmark CLI does this
  automatically. The default `None` preserves unscreened v4 comparisons.
  At least four virtual scan points are required. This is a reconstruction
  quality estimate, not a calibrated posterior uncertainty or a GP physics prior.
  The paper also filters uncertain emittance calculations, but uses a different
  scan/fitting procedure; this option is not an exact PyEmittance reproduction.

Both options are stored in checkpoints; the quality limit also enters the
objective fingerprint. They are not promoted to baseline defaults.

An experimental scan backend is selected independently:

```python
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import make_scan_objective
config = Config(scan_backend="adaptive_pyemittance")
objective = make_scan_objective(domain, transport,
    transport_id="frozen-lattice-fingerprint", config=config)
core = MultipointBAX(domain, objective, config)
```

It uses ten coarse points, then ten fine points per plane around the fitted
waist, and PyEmittance-style weighted reconstruction. Virtual scans return both
required widths at each query; execution support includes the coarse and fine
queries. The inner local search uses finite differences because the scan range
changes with the function path. GP and information-estimator defaults are unchanged.
`scan_backend="fixed"` remains the default. `virtual_scan_points` controls the
fixed baseline scan and the common actual verification scan (21 by default);
adaptive virtual counts are separately fixed at 10 + 10 per required plane.
The adaptive weighting convention assumes 1.5% relative width error; this is
distinct from observation noise. Its optional quality gate uses the weighted
fit covariance; actual validation continues using the shared unweighted solver.
See [scope, numerical checks and remaining differences](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_SCAN_ALIGNMENT.md).

`scan_backend="adaptive_controlled"` additionally balances samples around the
waist, retains the connected convex region, and replenishes that region by
midpoint bisection. It allows at most 12 extra unique queries per plane and two
replenishment rounds; unresolved scans fail explicitly. All queries, including
discarded points, enter the execution trace. Values at repeated normalized K1
coordinates (rounded to 12 decimal places) are reused. Trace caching is scoped
to one inner search on an immutable posterior path and cleared on exit.

These controls adapt PyEmittance's general routines; the exact switch settings
used for the paper's virtual scans are not established. In particular this
backend can exceed the paper's nominal 30 virtual queries. The original
`adaptive_pyemittance` remains available for the two-stage comparison. Actual
independent verification remains the same fixed scan for every backend.
See [scan controls and 200-query validation](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_SCAN_CONTROL.md).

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
  The fixed backend reconstructs through the vectorized shared unweighted scaled
  beam-matrix solve, with analytic gradients. The adaptive backend uses the
  two-stage scan and weighted solve described above.
- Outer optimization maximizes output-information over currents **and** K1.
  Every search uses fresh Sobol points, faces/corners and bounded local searches.
  Previous minima are extra starts, not the allowable domain.

The legacy output-neighborhood Gaussian moment approximation follows the
author's **general BAX** implementation:
https://github.com/willieneis/bayesian-algorithm-execution/blob/main/bax/acq/acquisition.py
(`BaxAcqFunction.acq_out_normal`, inspected blob
`b796d14afabcd219d7bb2532cc0c8fd3326ad001`). The mathematical operations are
implemented locally; that repository is not a runtime dependency. This does
not claim to reproduce the complete original LCLS implementation.

The current estimator directly integrates the finite mixture of path-conditional
Gaussians. Every output neighborhood defines a conditional mixture; the marginal
averages those same mixtures, including the path weights induced by overlapping
neighborhoods. Positive Gauss-Hermite quadrature evaluates the expected KL from
the output posterior to its empirical prior. This avoids mixing an analytic GP
marginal with finite-sample conditional moments. Constant outputs have zero
information, and scores lie between zero and the log sample count, up to rounding,
without clipping. Shared mixture components retain cross-plane dependence.
This is a locally implemented finite-surrogate MI, **not** the exact continuous
GP/output MI or the authors' original entropy approximation. Increasing numerical
accuracy does not remove finite-sample or path-compression bias.

Deliberate local approximations requiring sensitivity checks:

1. The default virtual scan uses 21 points spanning the specified range. The
   experimental two-stage backend finds a waist and adjusts the range. The
   controlled backend adds bounded symmetry/convexity recovery with explicitly
   local rules. Neither is the full PyEmittance hardware controller. Actual
   queries remain continuous.
2. Execution paths are compressed to a deterministic space-filling subset
   (`path_support`) plus the full scan at each sample minimizer. Latent path
   values condition the GP with numerical jitter, not measured-data noise.
3. Nearest minimizers in normalized current space define output neighborhoods
   (`output_neighbors`, including all ties at the neighborhood radius); invalid algorithm outputs form a separate group.
   The finite-mixture estimator uses the empirical distribution of those outputs.
   Its integral uses `entropy_quadrature_order` nodes per observed plane (the
   product rule for `xy`). The old `analytic_marginal` option remains for replay
   and controlled comparisons; its approximate entropy differences can be negative.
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
python scripts/benchmark_emit_multipoint_bax.py --profile full --jobs 3 \
  --methods bax --budget 60 --seeds 2 --seed-start 2000 --noise-levels 0.01 \
  --config src/apps/emit_measure/configs/multipoint_bax_adaptive.json \
  --output-dir runs/multipoint-bax/adaptive-check
python scripts/diagnose_emit_multipoint_bax.py \
  --output runs/multipoint-bax/sensitivity.json
python scripts/audit_emit_multipoint_bax.py initialization \
  --archive-dir runs/multipoint-bax/full --output-dir runs/multipoint-bax/init-audit
python scripts/audit_emit_multipoint_bax.py failures \
  --archive-dir runs/multipoint-bax/full --output-dir runs/multipoint-bax/failure-audit
python scripts/audit_emit_multipoint_bax.py stability \
  --archive-dir runs/multipoint-bax/full --output-dir runs/multipoint-bax/precision-audit
python scripts/diagnose_emit_multipoint_bax_information.py analytic --repeats 32 \
  --jobs 4 --output-dir runs/multipoint-bax/information-analytic
python scripts/diagnose_emit_multipoint_bax_information.py history \
  --archive-dir runs/multipoint-bax/full --output-dir runs/multipoint-bax/information-history
python scripts/diagnose_emit_multipoint_bax_information.py quadrature \
  --input-dir runs/multipoint-bax/information-history --output-dir runs/multipoint-bax/quadrature
python scripts/trace_emit_multipoint_bax_bias.py \
  --archives runs/multipoint-bax/validation_paired_v3_20261212 \
             runs/multipoint-bax/validation_mixture_v4_20261212 \
  --refit --jobs 4 --output-dir runs/multipoint-bax/bias-trace
```

Full defaults: 20 seeds, 200 width queries, three analytic cases, two noise levels,
BAX/random/full-scan BO. `--config` accepts JSON Config overrides; `--target xy`
tests both planes; `--noise-levels 0.01` restricts a paired experiment to high noise.
`--seed-start 1000 --seeds 20` selects consecutive fresh seeds 1000–1019.
To recover an interrupted batch, repeat its command with `--resume`. Saved tasks
are preserved; only missing tasks run again. Recovery rejects changed experiment
settings, source hashes or Python/NumPy/SciPy versions. Worker count may change.
Results are written atomically, and new batches archive their source files in
`source_snapshot/`. Exceptions remain recorded failures rather than being silently
retried. Use one writer per output directory.
Smoke reduces numerical effort, virtual scan points, seeds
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
The initialization follow-up and precision audit are described in
[stability checks](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_STABILITY.md).
The v4 entropy correction and remaining approximation errors are described in
[information-estimator checks](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_INFORMATION.md).
The subsequent history interventions and experimental options are described in
[posterior-bias checks](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_BIAS.md).
The quality-screening confirmation with fresh seeds and batch recovery is described
in [quality validation](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_QUALITY_VALIDATION.md).
Its explicit CLI override is `src/apps/emit_measure/configs/multipoint_bax_quality70.json`.
