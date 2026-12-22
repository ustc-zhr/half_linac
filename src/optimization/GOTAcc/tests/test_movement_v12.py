"""Offline tests with small in-memory histories. No HALF checkout required."""
import json

import numpy as np
import pytest

from experiments.movement_v12.replay import compare, stress, visits
from experiments.movement_v12.sources import (
    Geometry, current_geometry, load_archive, symmetric_k1, with_links,
)


def line(values):
    return Geometry(("x",), np.zeros(1), np.array(values, dtype=float)[:, None], np.ones(1))


def test_fixed_end_caps_cross_batch_peak_and_checks_return_edge():
    g = line([1, 2, 3, 1, -1, -2, -3, -2])
    runs = {r["mode"]: r for r in compare(g, 4, {}, current=True)}
    assert runs["distance"]["boundary_span"] == 4
    assert runs["distance"]["peak_increased_axes"] == 1
    assert runs["distance"]["increased_at_boundary"] == 1
    assert runs["distance"]["max_excess_span"] == 2
    for mode in ("fixed_direction", "fixed_distance"):
        assert runs[mode]["boundary_span"] == runs["original"]["peak_span"] == 2
        assert runs[mode]["peak_increased_axes"] == 0
    # Sorted prefix ends at 3 and would require a step of 3 back to the last point.
    np.testing.assert_array_equal(visits(line([1, 3, 2, 0]), 4, {}, "fixed_distance"), range(4))
    np.testing.assert_array_equal(visits(line([2, 1, 3, 4]), 4, {}, "fixed_distance"), [1, 0, 2, 3])
    np.testing.assert_array_equal(visits(line([2, 1]), 2, {}, "fixed_distance"), [0, 1])


def test_current_window_and_finite_limits():
    bounds = {"B": dict(low=-20, high=20), "U": dict(low=0, high=260)}
    initial = {"B": 1., "U": 3.}
    g = current_geometry(np.array([[0, 0], [1, 1]]), ("B", "U"), bounds, initial)
    np.testing.assert_array_equal(g.points, [[-1., 0.], [3., 16.]])
    np.testing.assert_array_equal(g.span, [40, 260])
    assert next(compare(g, 2, {}, True))["negative_transitions"] == 2
    for bad in (-0.01, 1.1, np.nan):
        with pytest.raises(ValueError, match="bounds"):
            current_geometry(np.array([[bad, 0.5]]), ("B", "U"), bounds, initial)
    with pytest.raises(ValueError, match="bounds"):
        current_geometry(np.zeros((1, 2)), ("B", "U"), bounds, {**initial, "U": -1})


def test_delta_link_state_and_negative_gain():
    rule = dict(source_index=0, scale=-2., target_pv="follower")
    state = dict(version=1, policy="delta_link", rules=[rule], source_initial=[0.], target_initial=[10.])
    options = dict(write_policy="delta_link", write_policy_kwargs=dict(links=[rule]))
    g = with_links(line([2, -1]), state, options)
    np.testing.assert_array_equal(g.points, [[2, 6], [-1, 12]])
    np.testing.assert_array_equal(g.span, [1., 2.])
    with pytest.raises(ValueError, match="initial"):
        with_links(line([2]), {**state, "source_initial": [1.]}, options)


def test_relative_k1_pair_requires_matching_channels(tmp_path):
    apps = tmp_path / "configs/machines/half/apps"
    apps.mkdir(parents=True)
    pairs = dict(write_channel="K1", pairs=[dict(left="Q1", right="Q2")])
    (apps / "symmetric_quad_adjust.json").write_text(json.dumps(pairs))
    knob = dict(devices=dict(Q1=1, Q2=1), scan=dict(unit="1/m^2", mode="relative", max_offset=5))
    settings = dict(sections=[dict(id="bl01", knobs=[knob])])
    path = apps / "dispersion_correction.json"
    path.write_text(json.dumps(settings))
    unit = np.array([[0], [1], [0.5]])
    g = symmetric_k1(tmp_path, unit)
    np.testing.assert_array_equal(g.points, [[-5, -5], [5, 5], [0, 0]])
    knob["devices"]["Q2"] = -1
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="pair"):
        symmetric_k1(tmp_path, unit)


def test_common_start_step_stress_has_all_three_outcomes():
    g = line([1, 0, 2, 1, 4, 5])
    assert stress(g, 2, 1.) == dict(limit=1., original=1, rescued=1, failed=1)


def test_archive_checks_history_and_preserves_distinct_duplicate_ids(tmp_path):
    summary = dict(run_state="Finished", run_id=tmp_path.name, task=dict(algorithm="ConsMGGPO"),
                   eval_count=4, initial_x=dict(x=0.), write_policy_state={})
    config = dict(optimizer=dict(name="consmggpo", kwargs=dict(pop_size=4, evals_per_gen=4,
                                                            n_generations=0, n_objectives=2)),
                  backend=dict(bounds_mode="absolute", bounds=[[0, 3]], kwargs=dict(
                      variable_names=["x"], constraint_names=["c"], write_policy="none",
                      combine_mode="vector")))
    (tmp_path / "run_summary.json").write_text(json.dumps(summary))
    (tmp_path / "task_config.yaml").write_text(json.dumps(config))
    rows = [dict(eval_id=i, x_values=dict(x=x), objective_values=[i, -i],
                 constraint_values=[i - 2], feasible=i <= 2, status="ok" if i <= 2 else "infeasible")
            for i, x in enumerate([2, 1, 1, 3], 1)]
    (tmp_path / "evaluations.jsonl").write_text("\n".join(map(json.dumps, rows)))
    table = np.array([[r["x_values"]["x"], *r["objective_values"], *r["constraint_values"],
                       int(r["feasible"])] for r in rows])
    np.savetxt(tmp_path / "history.dat", table)
    archive = load_archive(tmp_path)
    idx = visits(archive.native, archive.batch, archive.fields, "distance")
    np.testing.assert_array_equal(idx, [1, 2, 0, 3])
    with pytest.raises(ValueError, match="Incomplete"):
        visits(archive.native, 3, archive.fields, "distance")
    table[[1, 2], 3] = table[[2, 1], 3]
    np.savetxt(tmp_path / "history.dat", table)
    with pytest.raises(ValueError, match="history.dat"):
        load_archive(tmp_path)
