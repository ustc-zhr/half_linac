"""Explicit uncertainty queries after a degenerate BAX output distribution.

This optional controller does not change the core's cached suggestion or final
recommendation. Callers must freeze the policy and bill every recovery attempt,
including failed measurements. It is an extension, not BAX information gain.
"""
import copy
import numpy as np

from .charge import feasibility
from .types import Suggestion, seed_for


def propose_width_recovery(core, stopped, *, used, limit):
    """Maximize summed width latent variance / future width-noise variance.

Only two all-failed, zero-information BAX attempts qualify. A stale stop,
numerical failure, positive-information rejection or exhausted budget cannot be
silently converted to exploration. Joint ICT feasibility is an explicit search
constraint; this is not a substitute for measured charge checks in a workflow.
"""
    if type(used) is not int or type(limit) is not int or used < 0 or limit < 1 or used > limit:
        raise ValueError('Invalid recovery attempt budget')
    if core.config.acquisition_validity != 'informative_output':
        raise ValueError('Width recovery requires the explicit informative-output policy')
    if stopped != core._last_suggestion:
        raise ValueError('Recovery requires the current cached BAX stop')
    attempts = (stopped.diagnostics or {}).get('attempts', [])
    eligible = (stopped.status == 'insufficient_valid_outputs' and len(attempts) == 2
        and [a.get('review') for a in attempts] == [False, True]
        and all(a.get('valid_output_fraction') == 0 and a.get('max_eig_nats') is not None
            and np.isfinite(a['max_eig_nats']) and abs(a['max_eig_nats']) <= core.config.eig_tolerance
            and 'error' not in a for a in attempts))
    if not eligible:
        return copy.deepcopy(stopped)
    if core.attempts >= core.config.query_budget:
        return Suggestion('budget_exhausted')
    if used == limit:
        return Suggestion('recovery_budget_exhausted', diagnostics={'used': used, 'limit': limit})
    models = core._fit()
    seed = seed_for(core.config.seed, 'width-recovery', core.attempts)
    def loss(points):
        variance = np.array([models[p].predict(points)[1] for p in core.domain.planes])
        valid = np.all(np.isfinite(variance) & (variance >= 0), axis=0)
        score = variance.sum(axis=0)/core.config.noise_std_mm**2
        return np.where(valid & np.isfinite(score), -score, np.inf)
    constraints = None
    if core.charge_limits:
        def constraints(points):
            return (feasibility(models, core.charge_limits, np.atleast_2d(points)[:, :-1])[1]
                    -core.config.minimum_feasibility_probability)[:, None]
    diagnostic = dict(policy='width_variance', seed=seed, used=used, limit=limit,
        score_kind='sum_latent_width_variance_over_noise_variance', charge_monitors=list(core.charge_limits))
    try:
        query, loss_value, _ = core._search(loss, core.domain.dimension+1, seed, constraints=constraints)
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        return Suggestion('numerical_failure', diagnostics=dict(diagnostic, error=str(error)))
    if query is None or not np.isfinite(loss_value) or -loss_value <= core.config.eig_tolerance:
        return Suggestion('no_recovery_query', diagnostics=diagnostic)
    current, k1 = core.domain.physical(query)
    probabilities, joint = feasibility(models, core.charge_limits, query[:-1])
    # Check the final point independently of solver termination.
    if core.charge_limits and (not np.isfinite(joint[0]) or joint[0] < core.config.minimum_feasibility_probability):
        return Suggestion('no_recovery_query', diagnostics=diagnostic)
    diagnostic.update(score=float(-loss_value),
        charge_feasibility={name:float(p[0]) for name,p in probabilities.items()},
        joint_charge_feasibility=float(joint[0]) if core.charge_limits else None)
    return Suggestion('ready', current, k1, phase='width_recovery', diagnostics=diagnostic)
