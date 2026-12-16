# Multipoint-BAX

This coordinate-domain ordinary-GP baseline is separate from the neighboring
`infobax/` fixed-pool engine and its historical checkpoints. The numerical package
performs no device I/O. Continuous ICT1 and optional ICT2 constraints
are available in the numerical core, along with an opt-in frozen physics mean
prior. The parent app supplies the shared-measurement workflow and device adapter
in `multipoint_workflow.py` and `multipoint_machine.py`, frozen application contracts
in `multipoint_framework.py`, and a separate Continuous BAX operator page.
Injected-device and offscreen GUI checks pass; actual machine prior calibration,
paper-baseline alignment and machine acceptance remain pending.
The optional `paper_v5_adapted` protocol combines ten uniform random initial
queries, fixed width likelihood noise, two-stage virtual scans and a 70% fit-error
cutoff. It is shared by ordinary/physics modes; the local MI/search approximations
remain. See [alignment and differences](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_PAPER_BASELINE.md).
`scripts/build_emit_multipoint_prior.py` builds an auditable artifact from an
external model export and an independent reference covariance or calibration
dataset; it rejects unidentifiable fits and insufficient/inaccurate held-out
grid checks. See [prior construction](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_PRIOR.md).
`scripts/calibrate_emit_multipoint_noise.py` estimates point-mean width noise from
separate repeated windows. The operator page can load and archive this calibration
with acquisition/physical-setting and exposure checks; see
[noise calibration](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_NOISE.md).
The **Measure noise…** action collects repeated image windows at the current
currents/K1 with device writes disabled, and automatically loads only a complete
valid calibration. Sampling costs and raw frames are archived separately.
New machine physics-prior runs also require declared fixed operating conditions
in the prior provenance. The application resolves existing logical channels,
checks values/tolerances, and carries the same conditions through calibration to
ordinary/physics comparisons. Legacy unbound machine archives remain available
for viewing and restoration; numerical checkpoints remain usable offline.
The existing fixed-pool engine retains its features.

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
With `width_noise_mode="observed"`, `Observation.errors_mm` overrides the configured
training error; `"fixed"` uses the configured noise for every training point.
Information gain for future queries uses the configured noise. This does not yet model an
unknown location-dependent future noise level.

`acquisition_validity="legacy_fraction"` remains the default: both exploration
and final recommendation require `minimum_valid_fraction` valid posterior outputs.
The explicit experimental option `"informative_output"` allows another measurement
when some minimizer outputs are valid and the finite mixture information gain is
positive. Failed minimizer outputs remain an output category in the mixture;
all-failed outputs still stop. It requires `information_estimator="mixture_marginal"`.
Final recommendation validity, fit-error and joint ICT gates are unchanged.
The offline LCLS benchmark exposes this as `--acquisition-validity`; the operator
page and paper profile retain the default. The option has restored exploration
in pilot runs but has not established reliable independent verification or paper
performance. A posterior valid-path fraction is not a measured scan success rate.
`scripts/benchmark_emit_multipoint_scan_noise.py` diagnoses that distinction at
frozen offline recommendations: repeated-window averaging versus first-valid
scan retries, with identical raw-read caps, full failure records and no GP
updates. These are experimental measurement policies, not machine defaults;
accepted-fit bias and scan validity must be assessed separately.

The optional `recovery.propose_width_recovery(core, stopped, used=..., limit=...)`
controller can propose a separately labelled `width_recovery` measurement after
both BAX attempts return all-failed outputs with zero information. It maximizes
summed latent width variance divided by the configured future noise variance,
subject to the same joint ICT probability threshold. Its score is **not** BAX
information gain (`eig_nats` remains `None`). Numerical errors, partial valid
outputs, stale stops and exhausted budgets cannot silently trigger recovery.
It requires `informative_output` and does not mutate the cached BAX stop or
recommendation rule. After a recorded measurement, the caller asks BAX again.

The offline LCLS driver enables this extension with
`--posterior-recovery width_variance --recovery-budget 10 --methods bax` alongside
`--acquisition-validity informative_output`. Defaults remain `stop` and zero
recovery budget. Failed recovery measurements consume both the recovery limit
and the existing search budget. The benchmark freezes this controller policy in
task metadata and its consumed count in the result; core checkpoints alone do
not store controller state. The driver does not support resuming these runs.
The operator workflow does not invoke this controller.

`scripts/diagnose_emit_multipoint_lcls_noise.py` separates fixed versus measured
pointwise noise from kernel refitting using independently billed repeats at
archived training coordinates. It retains original width labels and preserves
physical kernel amplitude in the frozen-kernel comparison. This is a post-hoc
diagnosis, not a future-query noise model or a machine calibration artifact;
see [noise diagnosis](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_NOISE.md).
`scripts/validate_emit_multipoint_noise_model.py` separately evaluates log-noise
GPs trained on independent repeats at 64 coordinates against 32 held-out
coordinates. It freezes acceptance gates before sampling and retains failed
validation. These offline candidate artifacts are not machine calibrations and
are not used by BAX; noise prediction and width-posterior calibration are separate
requirements.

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
Version v7 adds charge models, observations, joint feasibility and constrained
search; v2–v6 unconstrained checkpoints remain readable.
Version v8 adds an embedded, fingerprinted physics mean prior; v2–v7 remain readable.
Version v9 adds fixed/observed width likelihood modes; older checkpoints retain
observed errors. Version v10 records the acquisition-validity policy; v2–v9
retain `legacy_fraction` and cannot silently opt into the new policy on reload.
Version v11 adds optional independent recommendation review. Versions v2–v10
keep review disabled; enabling it in an older checkpoint is rejected.

## Continuous recommendation search

At recommendation time the global design, baseline (when supplied) and
previous posterior minima keep their original local starts. A second search
compares all distinct currents from successful width observations and refines
up to `local_starts` eligible historical currents. Different K1 observations
at the same current still train the GP. Failed images alone cannot supply a
historical candidate, though their charge readings can still train the ICT GPs.

Both searches use the same posterior draws, minimum valid fraction and joint
ICT probability threshold. The lower eligible conditional mean wins, with
ties going to the original search. A failed local solve cannot discard the
best feasible starting point. This adds computation without extra measurements
or changes to acquisition. Recomputing a recommendation from an older
checkpoint can therefore change the selected current.

`Recommendation.diagnostics` records the selected source, first measurement ID
for a historical match, and candidate counts, eligible counts, local solver
results and best pre-review score for each search. Solver convergence and
candidate eligibility are separate checks.

## Independent recommendation review

`recommendation_review_samples=0` retains the existing recommendation rule.
An explicit value of at least 32 draws a fresh posterior ensemble **after** the
candidate has been selected. `recommendation_review_features=0` reuses the
search feature count; a positive value sets the review's RFF precision separately.
The seed is derived from `recommend-review`, so repeated calls on unchanged data
and checkpoint reloads reproduce the same review instead of rerolling it.

The same `minimum_valid_fraction` applies. Failure returns
`recommendation_review_failed` with no actionable current; the rejected candidate,
selection statistics and review statistics remain in `Recommendation.review`.
There is no second search or retry on that ensemble. Success reports the review's
conditional mean and interval at the original candidate. Joint ICT feasibility
remains a separate, unchanged requirement in ordinary and physics-mean modes.

This is a numerical consistency check, not a measured success probability,
confidence bound or replacement for independent scans. It adds no observations
and does not alter acquisition. The workflow restores its initial state after a
failed review and cannot apply the rejected candidate. The Continuous BAX page
offers **Independent model review**, disabled by default. New runs with it enabled
use 256 independent samples and 2048 features in either model mode. The result
shows the valid sample count, fraction and required threshold. Opening an archive
displays its setting; resuming preserves its exact parameters, including custom
sample/feature counts. Clearing the archive resets the checkbox to off.
The offline LCLS driver exposes the opt-in settings with
`--recommendation-review-samples 256 --recommendation-review-features 2048`
for `--methods bax`. These are local extensions, not claimed paper settings.

## Optional physics mean prior

`Config(model_mode="ordinary")` preserves the ordinary width-GP baseline.
`Config(model_mode="physics_mean")` requires an explicit
`FrozenTransportPrior` or `FrozenSimulationPrior` passed as
`MultipointBAX(..., physics_prior=prior)`. `load_physics_prior(artifact)` dispatches
the saved kind; legacy transport artifacts retain their original fingerprints.

`FrozenSimulationPrior` stores positive simulator screen widths in mm on a
normalized current/K1 grid, plus the width method and processing description.
It interpolates widths directly with analytic piecewise gradients, allowing
the supplied predictions to include space charge and losses without claiming
they arise from a fixed 4D reference covariance. No simulator is called during
prediction. Hold-out model evaluations must validate the interpolated mean;
interpolation/model uncertainty is not marginalized. Simulator priors are for
**offline algorithm tests only**. Real-backend experiment/noise preparation,
resumption and recommendation application reject them before device I/O;
restoring owned devices remains allowed. New exports carry
`provenance.usage="algorithm_test_only"`.
See [simulator export format](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_PRIOR.md#模拟束宽先验后端).

`FrozenTransportPrior` archives a 4×4 positive-definite reference beam covariance in SI units,
per-plane optical rows mapping `(x[m], x'[rad], y[m], y'[rad])` to screen position,
normalized current/K1 grid axes, the domain, model identity and provenance.
Rows are multilinearly interpolated over the continuous domain; this table is
not a candidate pool for optimizing currents. Optical interpolation accuracy
must be checked when building a machine-specific artifact.

The prior mean is `1000 * sqrt(r @ covariance @ r.T)` in mm. An ordinary RBF GP
learns the residual width, including an empirical constant residual mean. The
physical mean is included in both predictions and consistent posterior paths;
analytic piecewise grid derivatives enter the inner objective gradient. ICT
models, measurement budgets, validity checks and information estimator stay the
same. This is a **mean prior**, not a hard transport-consistent covariance or
positive beam-matrix constraint on every GP draw. Invalid residual paths remain
invalid, and a misspecified prior can hurt recommendations.

The checkpoint embeds the entire artifact and its fingerprint. Recovery needs
no external model callback or current lattice state; supplying a different
artifact, omitting the saved prior, or changing its payload is rejected. A new
run is required to change the model or reference beam. Prior calibration inputs
must be declared and separate from held-out optimization/verification data.

Paired synthetic integration (ordinary, matched and deliberately mismatched):

```bash
python scripts/benchmark_emit_multipoint_bax_prior.py --budget 42 --seeds 2 \
  --targets x xy --charges none dual --jobs 6 \
  --output-dir runs/multipoint-bax/physics-prior-check
```

This checks coupled linear optics, charge constraints, common initial data and
held-out verification; it does not establish a benefit on HALF or reproduce the
paper's reported performance. The default benchmark budget above is deliberately
short and includes 21 independent verification points.

## ICT1 and optional ICT2

Set `Config(ict1=ChargeLimit(minimum_nc, noise_std_nc), ict2=...)` and include
`Observation.charges_nc={"ict1": ..., "ict2": ...}` for every enabled monitor.
ICT2 requires ICT1. Optional `charge_errors_nc` supplies each window's standard
error in nC; zero charge is valid evidence of loss. Relative retention settings
must first be resolved against a measured baseline by the experiment workflow.
The core does not invent a baseline or silently supply missing charge values.
`record_failure(..., charges_nc=..., charge_errors_nc=...)` retains valid charge
windows even if the image is unusable, while billing the failed attempt once.

Each monitor uses an independent ordinary GP over continuous tuning currents.
K1 is not an input to these workpoint charge models. Repeated virtual scan
coordinates at the same current are deduplicated for charge conditioning.
This follows a workpoint charge constraint and does not certify transmission
at every scan K1; the measurement workflow must verify actual charge windows
and final scan statistics, including possible K1-dependent losses.

Each posterior path searches for the minimum emittance satisfying both sampled
charge limits using bounded SLSQP. The same charge paths condition information
gain, so selection accounts for charge measurements as well as beam widths.
Observable noises retain their own mm/nC units. One or two observables use the
existing Gauss-Hermite rule; three or four use a fixed scrambled Sobol normal
rule (`information_qmc_samples=512`). This is a finite integration approximation,
not a new physical assumption or proof of convergence.

Recommendations require the **joint** latent threshold probability to exceed
`minimum_feasibility_probability=0.95`, in addition to beam-fit validity. The
joint probability is a product under the independent ICT model assumption;
monitor correlations and uncertainty calibration are not established here.
The result exposes per-monitor and joint probabilities. If search finds no
acceptable point it returns `no_feasible_recommendation`, without falling back
to an unconstrained recommendation or certifying the whole domain infeasible.

### Experimental query weights

In **Continuous BAX → Query strategy**, **A · Original** (default) maximizes
raw information gain. **D · ICT weight floor 15%** and **E · ICT weight floor 1%**
set `feasibility_weight_floor` to 0.15 and 0.01 respectively. Both set
`penalize_repeats=True`. E gives less weight to exploratory points with a low
probability of meeting the enabled ICT limits. Both strategies can still query
points below those limits. With ICT off, both only discourage repeated queries.
The strategy is independent of the scan protocol. Resuming a run uses the
archived settings. Clearing a run resets the selector to A. Offline experiments
can enable charge weighting and repeat penalties separately.

```text
score = EIG * (floor + (1 - floor) * P_joint) / (1 + repeats)
```

The default floor is 1. Without charge constraints the probability factor is
also 1. The repeat count defaults to zero. When enabled, it counts successful
observations within 1e-6 of the query on **each** normalized current and K1
axis. Failed measurements never increase the count. The charge probability
depends only on currents. Initialization, raw EIG stopping tests, recommendation
and independent verification retain their original rules. Weighted suggestions
record the score and weight separately from `eig_nats`. Weighted checkpoints use
v13 without a charge baseline and v14 with one. Older archives keep both options off.

Run the paired synthetic comparison in a new output directory from the repo root.

```sh
python3 scripts/ablate_emit_multipoint_queries.py --output runs/multipoint-bax/query_weights --budget 120 --seeds 4
```

The default arms A/B/C/D run the original policy, charge weighting, repeat
penalty and both changes respectively. E uses a 1% floor and the same repeat
penalty. Each synthetic 3D case uses the same seed and
noise streams across arms. The budget covers baseline (21), search (78 at
the default budget, including initialization) and verification (21).
`first_improved_check` uses evaluator-only noiseless checks every 20 search
points and at the search budget. Only the terminal scan supplies the measured
verification result. The synthetic charge window means, reduced numerical
settings and analytic beam are for algorithm comparisons only.
Initial and active exploratory queries can be below the threshold: these are
optimization constraints, not a safe-exploration guarantee or a machine interlock.

To check final ICT calibration on separate boundary seeds, run

```sh
python3 scripts/ablate_emit_multipoint_queries.py --output runs/multipoint-bax/boundary95 \
  --cases boundary --arms E --seed-start 4250 --seeds 32 --minimum-probability .95
```

The `calibration` section in `summary.json` groups results by case and arm.
It compares mean predicted joint probability with the fraction of selected
currents whose two noiseless charges pass. It reports a 95% Wilson interval
for this fraction and a separate breakdown for probabilities in [0.95, 0.96).
Missing recommendations are counted separately. False accepts and rejects
compare noisy scan means with noiseless charges, independent of emittance
improvement. Repeat with the same seeds, a new output path and
`--minimum-probability .99` to check the cost of a stricter recommendation
threshold. These synthetic frequencies do not calibrate machine operation.

See [experiment implementation status](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_EXPERIMENT.md).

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
legacy fixed baseline and actual verification scans (21 by default);
adaptive virtual counts are separately fixed at 10 + 10 per required plane.
The adaptive weighting convention assumes 1.5% relative width error; this is
distinct from observation noise. Its optional quality gate uses the weighted
fit covariance; legacy fixed validation uses the shared unweighted solver.
The explicit matched measurement protocol described below uses the same adaptive
weighted fit for baseline and independent verification.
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
independent verification defaults to the same fixed scan for every backend;
matched adaptive measurements are available only for `adaptive_pyemittance`.
See [scan controls and 200-query validation](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_SCAN_CONTROL.md).
The subsequent two-stage comparison and frozen-posterior range/count/weighting
factorial are documented in [scan ablations](../../../../../docs/apps/EMIT_MULTIPOINT_BAX_SCAN_ABLATION.md).
The offline entrypoint is `scripts/ablate_emit_multipoint_bax_scan.py`; its six
diagnostic objectives are not production backend options and request no measurements.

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

`AdaptiveScanObjective.measurement_scan(normalized_current)` creates a pure
ask/tell scan for independent measurements using the same two-stage range
adaptation and weighted fit as virtual paths. `next_request()` supplies the
physical current and K1; `observe()` records both plane widths in mm or an
explicit failure. It performs no device access or GP training. Reserve at most
20 measurements for one plane or 30 for both. Each request costs one measurement,
including failed attempts and repeated coordinates; repeated requests are not
deduplicated into old readings. A failed attempt terminates this scan.

JSON checkpoints replay the request sequence and reject changed optics/domain,
energies, controls, or inconsistent scan coordinates. The caller must separately
journal device intents, interrupted attempts and charge windows. This numerical
component does not implement a durable machine transaction. The experiment
workflow/factory now offer `measurement_scan='adaptive_pyemittance'` to journal
these requests, reserve the full scan budget, aggregate ICT windows and replay
completed points. Interrupted/failed attempts terminate that scan; they are not
silently retried after device recovery. The offline prior/consBO benchmark offers
the matching `--measurement-scan adaptive_pyemittance` option. The GUI exposes
this as `Paper v5 (matched scans)` and retains `Paper v5 (fixed verification)`.
The default and old archives retain the original fixed protocol; legacy numerical
checkpoints are unchanged. Unknown/failed independent measurements disable GUI
resume and direct the user to recover and start a new run.

## Public LCLS offline comparison

`lcls_surrogate.LCLSSurrogate` loads the pinned historical OTR2 neural model as
numerical data, with verified SHA256 and exact scaling. It never executes archive
code, unpickles scalers, or opens device connections. Supply an explicit 16-input
reference; provenance retains out-of-training-range parameters. Inputs use BDES
units, not HALF current amperes. This model has no ICT outputs and is only for
algorithm tests; it is not a real-machine prior or a confirmed paper environment.

`scripts/benchmark_emit_multipoint_lcls.py` compares ordinary BAX with unconstrained
RBF/LCB full-scan BO using the matched measurement protocol. It archives all billed
attempts, independent verification, source snapshots and evaluator-only noiseless
predictions. The first noisy pilot stopped early in BAX; diagnostics identified
likelihood-noise mismatch as an issue to calibrate before performance claims.
See `docs/apps/EMIT_MULTIPOINT_BAX_PAPER_BASELINE.md` for commands and evidence.

`lcls_noise` estimates a fixed scalar from independent noisy repeated widths,
using the maximum group/plane sample SD. Its artifacts are explicitly offline,
bind the model reference and simulated noise law, and cannot be used as machine
noise calibrations. `scripts/calibrate_emit_multipoint_lcls.py` freezes the design
before capture. The comparison CLI requires either an explicit likelihood noise
or this calibration artifact; raw calibration observations never train the GP.
Calibration costs are reported separately and included for standalone BAX runs.
The relative-noise pilot still stops early with this conservative scalar, so the
calibration workflow alone does not establish optimizer readiness.

Both offline scripts also accept `--absolute-noise-mm`; set `--relative-noise 0`
for homoscedastic measurements. Mixed components add in quadrature. Calibrations
bind both components, while old artifacts missing the absolute term retain zero.
The constant-noise pilot also stops early with full settings. A frozen-path
search expansion and source review identify the acquisition validity gate as a
separate policy to investigate; the core policy and recommendation checks have
not been changed by these noise diagnostics.
