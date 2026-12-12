"""Pure offline continuous-domain Multipoint-BAX lifecycle."""
from __future__ import annotations

from dataclasses import asdict
import copy

import numpy as np

from .acquisition import OutputInformation
from .initialization import initial_coordinate
from .model import GaussianProcess
from .search import search_minimum, support_subset
from .types import Config, Domain, Observation, Recommendation, Suggestion, fingerprint, seed_for


SCHEMA = "half_multipoint_bax_v1"
IMPLEMENTATION = "rbf-width-output-neighborhood-v6"


class MultipointBAX:
    def __init__(self, domain: Domain, objective, config: Config | None = None):
        self.domain, self.objective, self.config = domain, objective, config or Config()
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
    def attempts(self):
        return len(self.observations)+len(self.failures)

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
        self.observations.append(copy.deepcopy(observation))
        self._ids.add(observation.measurement_id)
        self._models = self._last_suggestion = None

    def record_failure(self, measurement_id, current_a, k1, reason):
        self.domain.normalize(current_a, k1)
        if self.attempts >= self.config.query_budget or not measurement_id or measurement_id in self._ids or not reason:
            raise ValueError("Invalid failure record, duplicate identifier, or exhausted budget")
        self.failures.append(dict(measurement_id=measurement_id, current_a=tuple(current_a), k1=k1, reason=str(reason)))
        self._ids.add(measurement_id)
        self._last_suggestion = None

    def _fit(self, parameters=None):
        if self._models is None:
            x = [self.domain.normalize(o.current_a, o.k1) for o in self.observations]
            self._models = {p: GaussianProcess(x, [o.widths_mm[p] for o in self.observations],
                [o.errors_mm.get(p, self.config.noise_std_mm) for o in self.observations],
                seed=seed_for(self.config.seed, "gp", len(x), p), restarts=self.config.gp_restarts,
                iterations=self.config.gp_iterations, parameters=None if parameters is None else parameters[p])
                for p in self.domain.planes}
        return self._models

    def _paths(self, seed, count):
        arrays = {p: gp.sample_paths(count, self.config.features, seed_for(seed, p)) for p, gp in self._fit().items()}
        return [{p: arrays[p][i] for p in self.domain.planes} for i in range(count)]

    def _search(self, function, dimension, seed, *, multiplier=1, extras=(), value_gradient=None):
        c = self.config
        return search_minimum(function, dimension, seed=seed, points=c.search_points*multiplier,
                              starts=c.local_starts*multiplier, iterations=c.local_iterations, extras=extras,
                              value_gradient=value_gradient)

    def _information(self, seed, multiplier):
        paths = self._paths(seed, self.config.posterior_samples*multiplier)
        outputs, supports = [], []
        for i, path in enumerate(paths):
            with self.objective.execution_session(path):
                gradient = (None if self.objective.value_gradient is None else
                            lambda u: self.objective.value_gradient(path, u))
                current, _, trace = self._search(lambda u: self.objective.evaluate(path, u), self.domain.dimension,
                                                 seed_for(seed, "inner", i), multiplier=multiplier,
                                                 extras=self._previous_minima,
                                                 value_gradient=gradient)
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
            quadrature_order=self.config.entropy_quadrature_order)
        return information, outputs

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
        diagnostics = []
        status = "numerical_failure"
        for review in (False, True):
            multiplier = 2 if review else 1
            seed = seed_for(self.config.seed, "acquisition", self.attempts, review)
            try:
                information, outputs = self._information(seed, multiplier)
                def loss(x):
                    return -information(x)
                query, value, _ = self._search(loss, self.domain.dimension+1, seed_for(seed, "outer"),
                                               multiplier=multiplier)
            except (FloatingPointError, np.linalg.LinAlgError) as error:
                diagnostics.append({"seed": seed, "review": review, "error": str(error)})
                status = "numerical_failure"
                continue
            gain = -value
            diagnostics.append({"seed": seed, "review": review, "sample_count": len(outputs),
                "valid_output_fraction": information.valid_output_fraction,
                "max_eig_nats": float(gain) if np.isfinite(gain) else None,
                "path_support_limit": self.config.path_support*multiplier,
                "neighbors": self.config.output_neighbors*multiplier})
            if query is not None and np.isfinite(gain) and gain > self.config.eig_tolerance and information.valid_output_fraction >= self.config.minimum_valid_fraction:
                self._previous_minima = [o.tolist() for o in outputs if o is not None][:self.config.local_starts]
                current, k1 = self.domain.physical(query)
                self._last_suggestion = Suggestion("ready", current, k1, eig_nats=float(gain), diagnostics={"attempts": diagnostics})
                return copy.deepcopy(self._last_suggestion)
            status = ("insufficient_valid_outputs" if information.valid_output_fraction < self.config.minimum_valid_fraction
                      else "numerical_failure" if not np.isfinite(gain) or gain < -self.config.eig_tolerance
                      else "information_stalled")
        self._last_suggestion = Suggestion(status, diagnostics={"attempts": diagnostics})
        return copy.deepcopy(self._last_suggestion)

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
        current, score, _ = self._search(lambda u: statistics(u)[0], self.domain.dimension, seed,
                                        extras=self._previous_minima)
        if current is None:
            return Recommendation("no_valid_recommendation")
        _, fraction, values = statistics(current)
        finite = values[:, 0][np.isfinite(values[:, 0])]
        physical, _ = self.domain.physical(np.r_[current, .5])
        return Recommendation("predicted", physical, float(score), tuple(map(float, np.quantile(finite, [.025, .975]))), float(fraction[0]))

    def to_checkpoint(self):
        parameters = None if not self.observations else {p: gp.parameters.tolist() for p, gp in self._fit().items()}
        return {"schema": SCHEMA, "implementation": IMPLEMENTATION, "domain": asdict(self.domain),
                "config": asdict(self.config), "objective_fingerprint": self.objective.fingerprint,
                "observations": [asdict(o) for o in self.observations], "failures": copy.deepcopy(self.failures),
                "model_parameters": parameters, "previous_minima": copy.deepcopy(self._previous_minima),
                "last_suggestion": None if self._last_suggestion is None else asdict(self._last_suggestion)}

    @classmethod
    def from_checkpoint(cls, objective, data):
        if data.get("schema") != SCHEMA or data.get("implementation") not in (
                IMPLEMENTATION, "rbf-width-output-neighborhood-v2", "rbf-width-output-neighborhood-v3",
                "rbf-width-output-neighborhood-v4", "rbf-width-output-neighborhood-v5"):
            raise ValueError("Unsupported checkpoint engine or version")
        if data.get("objective_fingerprint") != objective.fingerprint:
            raise ValueError("Frozen transport/virtual scan differs from checkpoint")
        config = dict(data["config"])
        if data["implementation"] == "rbf-width-output-neighborhood-v2":
            config.setdefault("initial_design", "random")
        if data["implementation"] in ("rbf-width-output-neighborhood-v2", "rbf-width-output-neighborhood-v3"):
            config.setdefault("information_estimator", "analytic_marginal")
        obj = cls(Domain(**data["domain"]), objective, Config(**config))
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
