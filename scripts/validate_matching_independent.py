#!/usr/bin/env python3
"""Validate matching against standalone full-line Elegant runs, without PVs.

Measurements and acceptance optics are read directly from separate Elegant
outputs; they never call matching transport/profile to create their reference.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from scripts.check_emittance_matching import isolated_model
from half_linac.src.apps.emit_measure.matching_combine import combine_measurements
from half_linac.src.apps.emit_measure.matching import (
    Point, Twiss, TwissTarget, IterationReference, MeasurementBaseline, MatchingRequest, MagnetLimit,
    solve_matching, mismatch, endpoint, compare_measurement, save_result, load_result, prepare_matching_initial,
)
from half_linac.src.shared.elegant_runtime import run_elegant_input
from half_linac.src.shared.machine_profile.model_backend import _load_sdds_columns

MASS = 0.51099895


def standalone(model, directory, overrides, points):
    directory.mkdir(parents=True, exist_ok=True)
    state = deepcopy(model.state)
    for name, values in overrides.items():
        state['lattice'][name].update(values)
    # Small, monoenergetic beam verifies particle tracking in the linear limit.
    # This is intentionally distinct from the finite-charge operational VM beam.
    for element in state['lattice'].values():
        if element['TYPE'].upper() == 'WATCH':
            element['DISABLE'] = '1'
        if element['TYPE'].upper() == 'CHARGE':
            element['TOTAL'] = '0'
        for key in ('ZWAKEFILE', 'TRWAKEFILE', 'WAKEFILE'):
            if key in element:
                element[key] = str((Path(__file__).resolve().parents[1] /
                    'src/virtual_machine/half_elegant/elegant' / element[key]).resolve())
    original = list(state['usedline'])
    inserts = {}
    for label, point in points.items():
        index = original.index(point.element) + (point.edge == 'exit')
        name = 'CHECK_' + label.upper()
        inserts.setdefault(index, []).append(name)
        state['lattice'][name] = {'NAME': name, 'TYPE': 'WATCH', 'MODE': 'coord',
                                  'FILENAME': label + '.out'}
    line = []
    for i in range(len(original) + 1):
        line.extend(inserts.get(i, []))
        if i < len(original):
            line.append(original[i])
    state['usedline'] = line
    control = state['control']
    control['bunched_beam'] = {'n_particles_per_bunch': '20000', 'emit_nx': '1e-7',
        'emit_ny': '1e-7', 'sigma_dp': '0', 'sigma_s': '0',
        **{k: control['twiss_output'][k] for k in ('beta_x', 'alpha_x', 'beta_y', 'alpha_y')}}
    path = directory / 'check.json'
    path.write_text(json.dumps(state, indent=2))
    model.backend._new_parser().json_to_lte_ele(directory / 'check.lte', directory / 'check.ele', path)
    run_elegant_input('check.ele', 'check.log', workdir=directory)
    columns = _load_sdds_columns(directory / 'check.twi',
        ('ElementName', 'betax', 'alphax', 'betay', 'alphay', 'pCentral0'))
    result = {}
    names = [str(n) for n in columns['ElementName']]
    for label in points:
        i = names.index('CHECK_' + label.upper())
        pc = float(columns['pCentral0'][i])
        planes = {p: Twiss(float(columns['beta' + p][i]), float(columns['alpha' + p][i]), 1e-7 / pc)
                  for p in ('x', 'y')}
        particles = _load_sdds_columns(directory / (label + '.out'), ('x', 'xp', 'y', 'yp'))
        measured = {}
        for p in ('x', 'y'):
            cov = np.cov([np.asarray(particles[p], dtype=float),
                          np.asarray(particles[p + 'p'], dtype=float)], bias=True)
            emit = math.sqrt(float(np.linalg.det(cov)))
            measured[p] = Twiss(float(cov[0, 0] / emit), float(-cov[0, 1] / emit), emit)
        result[label] = {'planes': planes, 'particles': measured,
                         'energy': MASS * (math.sqrt(1 + pc * pc) - 1)}
    return result


def combined_case(model, folder):
    """Independent QT02 entrance measurements with QL27 nominal and off."""
    common, reference = Point("QL27"), Point("QT02")
    points = {"common": common, "reference": reference, "start": Point("QT01")}
    inputs, samples, starts, report = {}, {}, {}, {}
    for p in "xy":
        settings = {q: {"K1": float(model.elements[q]["K1"])}
                    for q in model.required_quads([common, reference])}
        if p == "y":
            settings["QL27"]["K1"] = 0.
        sample = standalone(model, folder / p, settings, points)
        samples[p] = sample["reference"]["planes"]
        starts[p] = sample["start"]["planes"]
        inputs[p] = MeasurementBaseline(reference, sample["reference"]["energy"], {p: samples[p][p]},
                                        "half", "vm", "ALL_MAIN", settings)
    for output, other in (("x", "y"), ("y", "x")):
        result = combine_measurements(model, inputs, common, output, confirmed=True)
        expected = samples[output][other]
        value = result.planes[other]
        raw = mismatch(samples[other][other], expected)
        corrected = mismatch(value, expected)
        assert raw > 1.01 and abs(corrected - 1) < 1e-7
        assert math.isclose(value.emittance, expected.emittance, rel_tol=1e-6)
        assert result.planes[output] == samples[output][output]
        initial, _, _ = prepare_matching_initial(model, result, points["start"])
        entrance = {p: mismatch(initial[p], starts[output][p]) for p in "xy"}
        assert all(abs(bmag - 1) < 1e-7 for bmag in entrance.values())
        report[output] = dict(reconstructed=other, raw_bmag=raw, reconstructed_bmag=corrected,
                              expected=asdict(expected), actual=asdict(value), qt01_bmag=entrance)
    return report


def iterative_case(model, folder):
    """Use independent QL13 entrance samples, including one partially applied step."""
    points = {"start": Point("QL07"), "target": Point("QL12", "exit"), "measurement": Point("QL13")}
    names = model.required_quads([points["start"], points["target"]])
    settings = {q: {"K1": float(model.elements[q]["K1"])} for q in names}
    limits = {q: MagnetLimit(v["K1"] - 1, v["K1"] + 1, .5) for q, v in settings.items()}
    settings["QL10"]["K1"] += .15
    sample = standalone(model, folder / "before", settings, points)
    previous = None
    reports = []
    for index, planes in enumerate(("xy", "x", "x", "y", "xy"), 1):
        step = folder / str(index)
        diagnostic = sample["measurement"]
        measurement = MeasurementBaseline(points["measurement"], diagnostic["energy"],
            {p: diagnostic["planes"][p] for p in planes}, "half", "vm", "ALL_MAIN",
            deepcopy(settings), same_state_declared=True)
        if previous:
            comparison = compare_measurement(model, previous, measurement)
            if len(planes) == 1:
                assert not comparison["both_within_tolerance"]
                assert comparison["planes"]["y" if planes == "x" else "x"]["measured"] is None
        custom = {"x": TwissTarget(20., .4), "y": TwissTarget(11., -.25)} if index >= 3 else None
        request = MatchingRequest(measurement, points["target"], limits, tolerance=1e-4,
            max_evaluations=150, target_twiss=custom, upstream_confirmed=True,
            previous=IterationReference.from_result(previous) if previous else None)
        result = solve_matching(model, request)
        assert result.status == "model_target_met", result.diagnostics
        assert result.round_number == index
        save_result(step / "matching.json", result)
        previous, _ = load_result(step / "matching.json")
        for q, values in result.magnets.items():
            assert values["current"] == settings[q]["K1"]
            settings[q]["K1"] += values["change"] * (.5 if index == 1 else 1.)
        after = standalone(model, step / "executed", settings, points)
        report = {}
        for p in "xy":
            initial = Twiss(**result.initial["planes"][p])
            entrance_error = mismatch(initial, sample["start"]["planes"][p]) - 1
            assert entrance_error < 1e-6
            assert result.plane_sources[p]["round_number"] == (
                index if p in planes else 1 if p == "y" else 3)
            profile = result.current if index == 1 else result.candidate
            actual = (sample if index == 1 else after)["target"]["planes"][p]
            prediction_error = mismatch(endpoint(profile[p]), actual) - 1
            assert prediction_error < 1e-6
            if index > 1:
                assert mismatch(actual, result.target_twiss[p]) - 1 <= request.tolerance
            report[p] = {"entrance_error": entrance_error, "prediction_error": prediction_error}
        reports.append(report)
        print("iteration", index, planes, report, flush=True)
        sample = after
    # A real upstream change should appear in the measured entrance, never as
    # evidence that an inherited plane agrees with the new beam.
    drifted = deepcopy(settings)
    drifted["QL06"] = {"K1": float(model.elements["QL06"]["K1"]) + .15}
    drift = standalone(model, folder / "upstream_change", drifted, points)
    shot = MeasurementBaseline(points["measurement"], drift["measurement"]["energy"],
        {"x": drift["measurement"]["planes"]["x"]}, "half", "vm", "ALL_MAIN",
        drifted, same_state_declared=True)
    initial, _, consistency = prepare_matching_initial(model, shot, points["start"],
        IterationReference.from_result(previous), upstream_confirmed=True)
    assert mismatch(initial["x"], drift["start"]["planes"]["x"]) - 1 < 1e-6
    assert consistency["x"] - 1 > 1e-6 and consistency["y"] is None
    reports.append({"upstream_change": consistency})
    return reports


def run(output, selected_case=None):
    output.mkdir(parents=True, exist_ok=True)
    model = isolated_model(output)
    cases = [('ql', [f'QL{i:02d}' for i in range(7, 13)], Point('QL12', 'exit'), Point('QT02'), 'QL10', .15),
             ('qt', [f'QT{i:02d}' for i in range(1, 7)], Point('QT06', 'exit'), Point('QT06', 'exit'), 'QT03', .08),
             ('cross_rf', [f'QL{i:02d}' for i in range(7, 13)], Point('QT01'), Point('QT02', 'exit'), 'QL10', .15),
             ('biased_input', [f'QL{i:02d}' for i in range(7, 13)], Point('QL12', 'exit'), Point('QT02'), 'QL10', .15),
             ('qt_biased', [f'QT{i:02d}' for i in range(1, 7)], Point('QT06', 'exit'), Point('QT06', 'exit'), 'QT03', .08)]
    reports = {}
    if selected_case in (None, "combined"):
        reports["combined"] = combined_case(model, output / "combined")
        (output / 'report.json').write_text(json.dumps(reports, indent=2))
        print("combined", json.dumps(reports["combined"]), flush=True)
    if selected_case in (None, "iterative"):
        reports["iterative"] = iterative_case(model, output / "iterative")
        (output / "report.json").write_text(json.dumps(reports, indent=2))
    for label, magnets, target, measured_at, perturbed, delta in cases:
        if selected_case and label != selected_case:
            continue
        folder = output / label
        points = {'start': Point(magnets[0]), 'target': target, 'measurement': measured_at}
        design = standalone(model, folder / 'design', {}, points)
        overrides = {q: {'K1': float(e['K1'])} for q, e in model.elements.items() if 'K1' in e}
        overrides[perturbed]['K1'] += delta
        before = standalone(model, folder / 'before', overrides, points)
        baseline = MeasurementBaseline(measured_at, before['measurement']['energy'],
            before['measurement']['planes'], 'half', 'vm', 'ALL_MAIN', overrides,
            same_state_declared=True)
        if label in ('biased_input', 'qt_biased'):
            bias = .75 if label == 'biased_input' else .95
            baseline.planes = {p: Twiss(t.beta * bias, t.alpha * bias, t.emittance / bias)
                               for p, t in baseline.planes.items()}
        request = MatchingRequest(baseline, target,
            {q: MagnetLimit(overrides[q]['K1'] - 1, overrides[q]['K1'] + 1, .5) for q in magnets},
            tolerance=1e-4, max_evaluations=180)
        result = solve_matching(model, request)
        (folder / 'matching.json').write_text(json.dumps(asdict(result), indent=2))
        applied = deepcopy(overrides)
        for q, values in result.magnets.items():
            applied[q]['K1'] = values['suggested']
        after = standalone(model, folder / 'after', applied, points)
        report = {'status': result.status, 'rank': result.diagnostics['rank'], 'planes': {},
                  'measurement': asdict(measured_at), 'target': asdict(target), 'magnets': result.magnets}
        for p in ('x', 'y'):
            reference = design['target']['planes'][p]
            predicted = endpoint(result.candidate[p])
            actual = after['target']['planes'][p]
            values = {'before_bmag': mismatch(before['target']['planes'][p], reference),
                'predicted_bmag': mismatch(predicted, reference),
                'standalone_bmag': mismatch(actual, reference),
                'particle_bmag': mismatch(after['target']['particles'][p], reference),
                'prediction_vs_standalone_bmag': mismatch(predicted, actual),
                'back_inferred_start_bmag': mismatch(Twiss(**result.initial['planes'][p]), before['start']['planes'][p]),
                'prediction_beta_relative_error': predicted.beta / actual.beta - 1,
                'actual': asdict(actual), 'predicted': asdict(predicted)}
            report['planes'][p] = values
            if label not in ('biased_input', 'qt_biased'):
                assert values['standalone_bmag'] - 1 <= request.tolerance, (label, p, values)
                assert values['prediction_vs_standalone_bmag'] - 1 < 1e-6, (label, p, values)
                assert values['back_inferred_start_bmag'] - 1 < 1e-6, (label, p, values)
                assert values['particle_bmag'] - 1 < .01, (label, p, values)
        assert result.status == 'model_target_met' and result.diagnostics['rank'] == 4
        for q, values in result.magnets.items():
            limit = request.magnets[q]
            assert limit.lower <= values['suggested'] <= limit.upper
            assert abs(values['suggested'] - overrides[q]['K1']) <= limit.max_change + 1e-10
        if label in ('biased_input', 'qt_biased'):
            remeasurement = MeasurementBaseline(measured_at, after['measurement']['energy'],
                after['measurement']['planes'], 'half', 'vm', 'ALL_MAIN', applied, same_state_declared=True)
            comparison = compare_measurement(model, result, remeasurement, tolerance=.01)
            report['remeasurement'] = comparison
            assert any(v['standalone_bmag'] - 1 > .01 for v in report['planes'].values())
            assert not all(v['within_tolerance'] for v in comparison['planes'].values())
        reports[label] = report
        (output / 'report.json').write_text(json.dumps(reports, indent=2))
        print(label, json.dumps(report['planes']), flush=True)
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=('ql', 'qt', 'cross_rf', 'biased_input', 'qt_biased', 'iterative', 'combined'))
    args = parser.parse_args()
    run(args.output, args.case)
