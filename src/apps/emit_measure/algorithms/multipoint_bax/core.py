"""Pure offline continuous-domain Multipoint-BAX lifecycle."""
from __future__ import annotations

from dataclasses import asdict
import copy

import numpy as np

from .acquisition import OutputInformation
from .charge import ChargeBaseline, CurrentGaussianProcess, feasibility, query_coordinates
from .initialization import initial_coordinate
from .model import GaussianProcess
from .physics_prior import FrozenTransportPrior, FrozenSimulationPrior, PhysicsMeanGaussianProcess, load_physics_prior
from .search import refine_candidates, search_minimum, support_subset
from .types import Config, Domain, Observation, Recommendation, Suggestion, charge_values, fingerprint, seed_for


SCHEMA = "half_multipoint_bax_v1"
IMPLEMENTATION = "rbf-width-output-neighborhood-v12"
LEGACY_IMPLEMENTATION = "rbf-width-output-neighborhood-v11"
WEIGHTED_IMPLEMENTATION = "rbf-width-output-neighborhood-v13"
WEIGHTED_BASELINE_IMPLEMENTATION = "rbf-width-output-neighborhood-v14"
_VERSIONS = {f"rbf-width-output-neighborhood-v{n}": n for n in range(2, 15)}


class MultipointBAX:
    def __init__(self, domain: Domain, objective, config: Config | None = None, *, physics_prior=None,
                 charge_baseline: ChargeBaseline | None = None):
        self.domain, self.objective, self.config = domain, objective, config or Config()
        self.charge_baseline = copy.deepcopy(charge_baseline)
        self._baseline_current = None
        if charge_baseline is not None:
            if charge_baseline.charges_nc.keys() != self.charge_limits.keys():
                raise ValueError("Baseline charge monitors differ from the enabled constraints")
            self._baseline_current = domain.normalize(charge_baseline.current_a, domain.k1_bounds[0])[:-1]
        if self.config.model_mode == "physics_mean":
            if not isinstance(physics_prior,(FrozenTransportPrior,FrozenSimulationPrior)) or physics_prior.domain != domain:
                raise ValueError("Physics mode requires a frozen prior for the same domain")
        elif physics_prior is not None:
            raise ValueError("Enable physics_mean explicitly before supplying a prior")
        self.physics_prior = physics_prior
        if (objective.domain != domain or len(objective.k1) != self.config.virtual_scan_points
                or objective.backend != self.config.scan_backend
                or objective.max_relative_emittance_error != self.config.max_relative_emittance_error):
            raise ValueError("Objective domain, scan size or fit-quality limit differs from core configuration")
        self.observations = []
        self.failures = []
        self._ids = set()
        self._models = None
        self._previous_minima = []
        self._last_suggestion = None

    @property
    def charge_limits(self):
        return {name: getattr(self.config, name) for name in ("ict1", "ict2")
                if getattr(self.config, name) is not None}

    @property
    def attempts(self):
        return len(self.observations)+len(self.failures)

    def _current_starts(self):
        if self._baseline_current is None:
            return self._previous_minima
        # Include the measured starting point even for a narrow feasible region.
        # Like every other candidate it must pass both charge and width checks.
        return [self._baseline_current, *self._previous_minima]

    def observe(self, observation: Observation):
        if not isinstance(observation, Observation):
            raise TypeError("Expected an Observation")
        if self.attempts >= self.config.query_budget:
            raise ValueError("Measurement budget exhausted")
        if observation.measurement_id in self._ids:
            raise ValueError("Duplicate measurement identifier")
        self.domain.normalize(observation.current_a, observation.k1)
        if any(p not in observation.widths_mm for p in self.domain.planes):
            raise ValueError("Observation is missing a required plane")
        if any(p not in observation.charges_nc for p in self.charge_limits):
            raise ValueError("Observation is missing a required charge monitor")
        self.observations.append(copy.deepcopy(observation))
        self._ids.add(observation.measurement_id)
        self._models = self._last_suggestion = None

    def record_failure(self, measurement_id, current_a, k1, reason, charges_nc=None, charge_errors_nc=None):
        self.domain.normalize(current_a, k1)
        if self.attempts >= self.config.query_budget or not measurement_id or measurement_id in self._ids or not reason:
            raise ValueError("Invalid failure record, duplicate identifier, or exhausted budget")
        charges, errors = charge_values(charges_nc, charge_errors_nc)
        row = dict(measurement_id=measurement_id, current_a=tuple(current_a), k1=k1, reason=str(reason))
        if charges:
            row.update(charges_nc=charges, charge_errors_nc=errors)
        self.failures.append(row)
        self._ids.add(measurement_id)
        self._last_suggestion = None
        if charges:
            self._models = None

    def _fit(self, parameters=None):
        if self._models is None:
            x = [self.domain.normalize(o.current_a, o.k1) for o in self.observations]
            model = GaussianProcess if self.physics_prior is None else PhysicsMeanGaussianProcess
            models = {p: model(x, [o.widths_mm[p] for o in self.observations],
                [self.config.noise_std_mm if self.config.width_noise_mode == 'fixed'
                 else o.errors_mm.get(p, self.config.noise_std_mm) for o in self.observations],
                seed=seed_for(self.config.seed, "gp", len(x), p), restarts=self.config.gp_restarts,
                iterations=self.config.gp_iterations, parameters=None if parameters is None else parameters[p],
                **({} if self.physics_prior is None else {'prior_mean': self.physics_prior.plane(p)}))
                for p in self.domain.planes}
            # Charge windows remain useful when the accompanying image fails.
            records = [asdict(o) for o in self.observations]+self.failures
            if self.charge_baseline is not None:
                records.append(asdict(self.charge_baseline))
            for name, limit in self.charge_limits.items():
                rows = [r for r in records if name in r.get("charges_nc", {})]
                models[name] = CurrentGaussianProcess(
                    [self.domain.normalize(r['current_a'], self.domain.k1_bounds[0])[:-1] for r in rows],
                    [r['charges_nc'][name] for r in rows],
                    [r.get('charge_errors_nc', {}).get(name, limit.noise_std_nc) for r in rows],
                    seed=seed_for(self.config.seed, 'charge_gp', len(rows), name),
                    regularize=self.charge_baseline is not None,
                    restarts=self.config.gp_restarts, iterations=self.config.gp_iterations,
                    parameters=None if parameters is None else parameters[name])
            self._models = models
        return self._models

    def _paths(self, seed, count, *, features=None):
        features = self.config.features if features is None else features
        arrays = {p: gp.sample_paths(count, features, seed_for(seed, p)) for p, gp in self._fit().items()}
        return [{p: arrays[p][i] for p in arrays} for i in range(count)]

    def _search(self, function, dimension, seed, *, multiplier=1, extras=(), value_gradient=None, constraints=None,
                diagnostics=None):
        c = self.config
        return search_minimum(function, dimension, seed=seed, points=c.search_points*multiplier,
                              starts=c.local_starts*multiplier, iterations=c.local_iterations, extras=extras,
                              value_gradient=value_gradient, constraints=constraints, diagnostics=diagnostics)

    def _information(self, seed, multiplier):
        paths = self._paths(seed, self.config.posterior_samples*multiplier)
        outputs, supports = [], []
        for i, path in enumerate(paths):
            with self.objective.execution_session(path):
                gradient = (None if self.objective.value_gradient is None else
                            lambda u: self.objective.value_gradient(path, u))
                constraints = None
                if self.charge_limits:
                    def constraints(u):
                        return np.column_stack([path[name](query_coordinates(u))-limit.minimum_nc
                                                for name, limit in self.charge_limits.items()])
                current, _, trace = self._search(lambda u: self.objective.evaluate(path, u), self.domain.dimension,
                                                 seed_for(seed, "inner", i), multiplier=multiplier,
                                                 extras=self._current_starts(),
                                                 value_gradient=gradient, constraints=constraints)
                outputs.append(current)
                points = self.objective.execution_coordinates(path, trace)
                # Always preserve all queries at the minimizer, including queries
                # discarded by convex-region filtering or used during recovery.
                support = support_subset(points, self.config.path_support*multiplier)
                if current is not None:
                    support = np.unique(np.vstack((support, self.objective.execution_coordinates(path, current))), axis=0)
                supports.append(support)
        information = OutputInformation(self._fit(), paths, outputs, supports,
            neighbors=min(self.config.output_neighbors*multiplier, len(paths)-1),
            noise_std_mm=self.config.noise_std_mm, estimator=self.config.information_estimator,
            quadrature_order=self.config.entropy_quadrature_order,
            observation_noise={name: limit.noise_std_nc for name, limit in self.charge_limits.items()},
            qmc_samples=self.config.information_qmc_samples)
        return information, outputs

    def _query_weights(self, queries, history):
        """Outer search only. Charge depends on currents, repeats also depend on K1."""
        queries = np.atleast_2d(queries)
        floor = self.config.feasibility_weight_floor
        joint = np.ones(len(queries))
        if floor < 1 and self.charge_limits:
            _, joint = feasibility(self._fit(), self.charge_limits, queries[:, :-1])
        repeats = np.zeros(len(queries), dtype=int)
        if self.config.penalize_repeats and len(history):
            # Normalized tolerance also covers the local solver's finite differences.
            matches = np.all(np.abs(queries[:, None, :] - history) <= 1e-6, axis=2)
            repeats = matches.sum(axis=1)
        return (floor + (1. - floor)*joint)/(1 + repeats), joint, repeats

    def propose(self):
        if self.attempts >= self.config.query_budget:
            return Suggestion("budget_exhausted")
        if self._last_suggestion is not None:
            return copy.deepcopy(self._last_suggestion)
        if len(self.observations) < self.config.initial_queries:
            coordinate = initial_coordinate(self.config, self.domain.dimension,
                                            observations=len(self.observations), attempts=self.attempts)
            current, k1 = self.domain.physical(coordinate)
            self._last_suggestion = Suggestion("ready", current, k1, "initial")
            return copy.deepcopy(self._last_suggestion)
        history = np.asarray([self.domain.normalize(o.current_a, o.k1) for o in self.observations]
                             if self.config.penalize_repeats else [])
        diagnostics = []
        status = "numerical_failure"
        for review in (False, True):
            multiplier = 2 if review else 1
            seed = seed_for(self.config.seed, "acquisition", self.attempts, review)
            try:
                information, outputs = self._information(seed, multiplier)
                # Preserve the zero-information diagnostic used by width recovery.
                weighted = information.valid_output_fraction > 0 and (
                    self.config.penalize_repeats or
                    (self.config.feasibility_weight_floor < 1 and bool(self.charge_limits)))
                def loss(x):
                    score = information(x)
                    if weighted:
                        score = score * self._query_weights(x, history)[0]
                    return -score
                query, value, _ = self._search(loss, self.domain.dimension+1, seed_for(seed, "outer"),
                                               multiplier=multiplier)
                gain = -value
                ranking = {}
                if weighted and query is not None and np.isfinite(value):
                    weight, joint, repeats = self._query_weights(query, history)
                    # The information threshold and Suggestion.eig_nats use raw EIG.
                    gain = -value / weight[0]
                    ranking = dict(weighted_score=float(-value), query_weight=float(weight[0]))
                    if self.config.feasibility_weight_floor < 1 and self.charge_limits:
                        ranking["joint_charge_feasibility"] = float(joint[0])
                    if self.config.penalize_repeats:
                        ranking["repeat_count"] = int(repeats[0])
            except (FloatingPointError, np.linalg.LinAlgError) as error:
                diagnostics.append({"seed": seed, "review": review, "error": str(error)})
                status = "numerical_failure"
                continue
            eig_key = "selected_eig_nats" if ranking else "max_eig_nats"
            diagnostics.append({"seed": seed, "review": review, "sample_count": len(outputs),
                "valid_output_fraction": information.valid_output_fraction,
                **ranking, eig_key: float(gain) if np.isfinite(gain) else None,
                "path_support_limit": self.config.path_support*multiplier,
                "neighbors": self.config.output_neighbors*multiplier,
                "charge_monitors": list(self.charge_limits)})
            valid_outputs = information.valid_output_fraction >= self.config.minimum_valid_fraction
            if self.config.acquisition_validity == "informative_output":
                # The mixture already represents failed minimizer searches as
                # one output category. Information about this category can guide
                # further measurements without establishing a recommendation.
                # All-failed outputs remain unusable; positive MI is also needed.
                valid_outputs = information.valid_output_fraction > 0
                diagnostics[-1]["acquisition_validity"] = self.config.acquisition_validity
            if query is not None and np.isfinite(gain) and gain > self.config.eig_tolerance and valid_outputs:
                self._previous_minima = [o.tolist() for o in outputs if o is not None][:self.config.local_starts]
                current, k1 = self.domain.physical(query)
                self._last_suggestion = Suggestion("ready", current, k1, eig_nats=float(gain), diagnostics={"attempts": diagnostics})
                return copy.deepcopy(self._last_suggestion)
            status = ("insufficient_valid_outputs" if not valid_outputs
                      else "numerical_failure" if not np.isfinite(gain) or gain < -self.config.eig_tolerance
                      else "information_stalled")
        self._last_suggestion = Suggestion(status, diagnostics={"attempts": diagnostics})
        return copy.deepcopy(self._last_suggestion)

    def _recommendation_search(self, statistics, constraints, seed):
        # Keep the original global and posterior starts. Repeated K1 scans at
        # the same current contribute to the GP but need only one comparison.
        history = {}
        for obs in self.observations:
            u = self.domain.normalize(obs.current_a, obs.k1)[:-1]
            history.setdefault(tuple(u), obs.measurement_id)

        def history_objective(currents):
            # Bound the width GP's scan-by-training matrix for long archives.
            if len(currents) <= 64:
                return statistics(currents)[0]
            return np.concatenate([statistics(currents[i:i+64])[0] for i in range(0, len(currents), 64)])

        global_info, history_info = {}, {}
        current, score, _ = self._search(lambda u: statistics(u)[0], self.domain.dimension, seed,
                                         extras=self._current_starts(), constraints=constraints,
                                         diagnostics=global_info)
        # Give eligible history its own starts so it cannot displace a better
        # solution reached by the original continuous search.
        other, other_score, _ = refine_candidates(
            history_objective, np.asarray(list(history)), self.config.local_starts, self.config.local_iterations,
            constraints=constraints, diagnostics=history_info, feasible_starts_only=True)
        diagnostics = dict(global_search=global_info, history_search=history_info, selected_source=None)
        for info, value in ((global_info, score), (history_info, other_score)):
            info['best_emittance_mm_mrad'] = float(value) if np.isfinite(value) else None
        if other is not None and other_score < score:
            current, score = other, other_score
            source = 'history_local'
        else:
            source = 'global_search'
        if current is not None:
            if self._baseline_current is not None and np.array_equal(current, self._baseline_current):
                source = 'baseline'
            elif tuple(current) in history:
                source = 'history'
                diagnostics['measurement_id'] = history[tuple(current)]
            elif any(np.array_equal(current, point) for point in self._previous_minima):
                source = 'posterior'
            diagnostics['selected_source'] = source
        return current, score, diagnostics

    def recommend(self):
        if len(self.observations) < self.config.initial_queries:
            return Recommendation("insufficient_data")
        seed = seed_for(self.config.seed, "recommend", self.attempts)
        paths = self._paths(seed, self.config.posterior_samples*2)
        def statistics(currents):
            values = np.array([self.objective.evaluate(path, currents) for path in paths])
            valid = np.isfinite(values)
            fraction = valid.mean(axis=0)
            mean = np.where(valid, values, 0.).sum(axis=0)/np.maximum(valid.sum(axis=0), 1)
            # The conditional mean and its valid fraction are both exposed.
            mean[fraction < self.config.minimum_valid_fraction] = np.inf
            return mean, fraction, values
        constraints = None
        if self.charge_limits:
            def constraints(u):
                return (feasibility(self._fit(), self.charge_limits, u)[1]
                        -self.config.minimum_feasibility_probability)[:, None]
        current, score, diagnostics = self._recommendation_search(statistics, constraints, seed)
        if current is None:
            return Recommendation("no_feasible_recommendation" if self.charge_limits else "no_valid_recommendation",
                                  diagnostics=diagnostics)
        _, fraction, values = statistics(current)
        finite = values[:, 0][np.isfinite(values[:, 0])]
        physical, _ = self.domain.physical(np.r_[current, .5])
        probabilities, joint = feasibility(self._fit(), self.charge_limits, current)
        charge = {name: float(p[0]) for name, p in probabilities.items()} if probabilities else None
        joint_charge = float(joint[0]) if probabilities else None
        review = None
        if self.config.recommendation_review_samples:
            # Freeze the selected candidate before drawing this independent ensemble.
            # A failed review never starts another search on the same review samples.
            review_seed = seed_for(self.config.seed, "recommend-review", self.attempts)
            features = self.config.recommendation_review_features or self.config.features
            review_paths = self._paths(review_seed, self.config.recommendation_review_samples, features=features)
            reviewed = np.array([self.objective.evaluate(path, current)[0] for path in review_paths])
            finite = reviewed[np.isfinite(reviewed)]
            reviewed_fraction = len(finite)/len(reviewed)
            review = dict(candidate_current_a=list(physical), seed=review_seed, samples=len(reviewed), features=features,
                          search_valid_fraction=float(fraction[0]), search_emittance_mm_mrad=float(score),
                          valid_count=len(finite), valid_fraction=reviewed_fraction,
                          minimum_valid_fraction=self.config.minimum_valid_fraction,
                          emittance_mm_mrad=float(finite.mean()) if len(finite) else None,
                          interval_mm_mrad=tuple(map(float, np.quantile(finite, [.025, .975]))) if len(finite) else None,
                          passed=reviewed_fraction >= self.config.minimum_valid_fraction)
            if not review['passed']:
                return Recommendation("recommendation_review_failed", valid_fraction=reviewed_fraction,
                                      charge_feasibility=charge, joint_charge_feasibility=joint_charge, review=review,
                                      diagnostics=diagnostics)
            score, fraction = review['emittance_mm_mrad'], [reviewed_fraction]
        return Recommendation("predicted", physical, float(score), tuple(map(float, np.quantile(finite, [.025, .975]))), float(fraction[0]),
                              charge, joint_charge, review, diagnostics)

    def to_checkpoint(self):
        parameters = None if not self.observations else {p: gp.parameters.tolist() for p, gp in self._fit().items()}
        baseline = self.charge_baseline
        implementation = IMPLEMENTATION if baseline else LEGACY_IMPLEMENTATION
        if self.config.weighted_queries:
            implementation = WEIGHTED_BASELINE_IMPLEMENTATION if baseline else WEIGHTED_IMPLEMENTATION
        return {"schema": SCHEMA, "implementation": implementation,
                **({"charge_baseline": asdict(baseline)} if baseline else {}), "domain": asdict(self.domain),
                "config": asdict(self.config), "objective_fingerprint": self.objective.fingerprint,
                "physics_prior": None if self.physics_prior is None else self.physics_prior.to_dict(),
                "physics_prior_fingerprint": None if self.physics_prior is None else self.physics_prior.fingerprint,
                "observations": [asdict(o) for o in self.observations], "failures": copy.deepcopy(self.failures),
                "model_parameters": parameters, "previous_minima": copy.deepcopy(self._previous_minima),
                "last_suggestion": None if self._last_suggestion is None else asdict(self._last_suggestion)}

    @classmethod
    def from_checkpoint(cls, objective, data, *, physics_prior=None):
        version = _VERSIONS.get(data.get("implementation"))
        if data.get("schema") != SCHEMA or version is None:
            raise ValueError("Unsupported checkpoint engine or version")
        if data.get("objective_fingerprint") != objective.fingerprint:
            raise ValueError("Frozen transport/virtual scan differs from checkpoint")
        config = dict(data["config"])
        baseline = data.get("charge_baseline")
        if (baseline is not None) != (version in (12, 14)):
            raise ValueError("Charge baseline disagrees with checkpoint version")
        if version < 9 and config.get('width_noise_mode', 'observed') != 'observed':
            raise ValueError('Legacy checkpoints cannot change the width likelihood mode')
        if version < 10 and config.get('acquisition_validity', 'legacy_fraction') != 'legacy_fraction':
            raise ValueError('Legacy checkpoints cannot change the acquisition validity policy')
        if version < 11 and any(config.get(name, 0) != 0 for name in
                ('recommendation_review_samples', 'recommendation_review_features')):
            raise ValueError('Legacy checkpoints cannot enable recommendation review')
        if version == 2:
            config.setdefault("initial_design", "random")
        if version <= 3:
            config.setdefault("information_estimator", "analytic_marginal")
        resolved = Config(**config)
        if resolved.weighted_queries != (version >= 13):
            raise ValueError("Query weighting disagrees with checkpoint version")
        stored = data.get('physics_prior')
        if stored is not None:
            archived = load_physics_prior(stored)
            if archived.fingerprint != data.get('physics_prior_fingerprint'):
                raise ValueError('Physics prior artifact fingerprint mismatch')
            if physics_prior is not None and physics_prior.fingerprint != archived.fingerprint:
                raise ValueError('Physics prior differs from checkpoint')
            physics_prior = archived
        elif physics_prior is not None or data.get('physics_prior_fingerprint') is not None:
            raise ValueError('Cannot add or replace the prior of an archived run')
        obj = cls(Domain(**data["domain"]), objective, resolved, physics_prior=physics_prior,
                  charge_baseline=ChargeBaseline(**baseline) if baseline is not None else None)
        for row in data["observations"]:
            obj.observe(Observation(**row))
        for row in data["failures"]:
            obj.record_failure(**row)
        obj._previous_minima = copy.deepcopy(data["previous_minima"])
        for point in obj._previous_minima:
            obj.domain.physical([*point, .5])
        if data["model_parameters"] is not None:
            obj._fit(data["model_parameters"])
        if data["last_suggestion"] is not None:
            row = dict(data["last_suggestion"])
            if row.get("current_a") is not None:
                obj.domain.normalize(row["current_a"], row["k1"])
                row["current_a"] = tuple(row["current_a"])
            obj._last_suggestion = Suggestion(**row)
        return obj
