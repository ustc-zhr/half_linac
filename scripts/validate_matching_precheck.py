#!/usr/bin/env python3
"""Predict QT06 from archived Quad-Scan suggestions before scoring against full replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_scan_workflow as sw
from scripts import validate_twiss_reconstruction as v2
from half_linac.src.apps.emit_measure.matching_model import MASS_MEV, momentum

COUNT = 20000
SPREADS = (0., .002)
SEEDS = (42, 43, 44)


def candidates():
    for task in sw.scenarios():
        if task[2] == sw.env.QT:
            for method in sw.methods(task[1]):
                if method != "particle":
                    yield sw.label(task, method)


def sample(initial, spread, seed):
    """Match the two measured projected ellipses exactly, with independent delta."""
    pc = momentum(initial["energy_mev"])/MASS_MEV
    z = np.random.default_rng(seed).standard_normal((COUNT, 5))
    q, _ = np.linalg.qr(z-z.mean(axis=0))
    u = q.T*np.sqrt(COUNT)
    beam = np.zeros((6, COUNT))
    for plane, i in sw.chain.PLANES:
        t = sw.match.Twiss(**initial["planes"][plane])
        scale = np.sqrt(t.emittance/t.beta)
        beam[i] = scale*t.beta*u[i]
        beam[i+1] = scale*(u[i+1]-t.alpha*u[i])
    beam[5] = pc*(1+spread*u[4])
    return beam


def validate(model, solution, tag):
    model.assert_unchanged(solution.model["fingerprint"])
    measurement = solution.request["measurement"]
    start, end = sw.match.Point(**solution.start), sw.match.Point(**solution.request["target"])
    if (start != sw.match.Point("QT01") or end != sw.match.Point("QT06", "exit")
            or measurement["line"] != "ALL_ESA" or measurement["provenance"]["archive"]["flag"] != tag.split("_")[1]
            or any(solution.initial["sources"][p]["source"] != "measured" for p in "xy")
            or solution.status != "model_target_met"):
        raise ValueError(f"Expected a measured QT01 to QT06 suggestion for {tag}")
    if tuple(model.required_quads([start, end])) != sw.env.QT or set(solution.magnets) != set(sw.env.QT):
        raise ValueError("Expected QT01 through QT06")
    for n, change in solution.magnets.items():
        if (measurement["overrides"][n]["K1"] != change["current"]
                or not np.isfinite([change["current"], change["suggested"]]).all()):
            raise ValueError(f"Inconsistent measurement K1 for {n}")


def segment(model, solution):
    start, end = sw.match.Point(**solution.start), sw.match.Point(**solution.request["target"])
    line = model.names[model.position(start):model.position(end)]
    lattice = {n: dict(model.elements[n]) for n in line}
    for element in lattice.values():
        if element["TYPE"].upper() == "WATCH":
            element["DISABLE"] = "1"
    pc = momentum(solution.initial["energy_mev"])/MASS_MEV
    control = model.state["control"]
    return dict(usedline=line, lattice=lattice, control=dict(
        run_setup=dict(control["run_setup"], p_central=str(pc), centroid="%s.cen", sigma="%s.sig"),
        run_control=control["run_control"], sdds_beam=dict(input='"beam.sdds"', input_type='"elegant"'),
        track={}))


def alternate(tag):
    group, screen, _ = tag.split("_")
    return group+("_PRF08_image" if screen == "PRF07" else "_PRF07_subset")


def settings(result):
    return {key: {n: m[key] for n, m in result.magnets.items()} for key in ("current", "suggested")}


def check_pair(result, other):
    if (settings(result)["current"] != settings(other)["current"]
            or result.initial["energy_mev"] != other.initial["energy_mev"]
            or result.target_twiss != other.target_twiss):
        raise ValueError("Cross-screen check requires the same baseline, energy and target")


def linear(model, result, initial, strengths):
    matrix = model._map(sw.match.Point(**result.start), sw.match.Point(**result.request["target"]),
                        initial["energy_mev"], {n: {"K1": k} for n, k in strengths.items()})
    values = {}
    for p, i in sw.chain.PLANES:
        t = sw.match.propagate(sw.match.Twiss(**initial["planes"][p]), matrix[i:i+2, i:i+2])
        values[p] = sw.match.mismatch(t, result.target_twiss[p])
    return values


def track(section, state, folder, strengths, beam, targets):
    for n, k in strengths.items():
        state["lattice"][n]["K1"] = str(k)
    cen, sig = v2.tracking.run_particle_tracking(section, state, folder, lambda: False)
    if min(cen["Particles"]) != COUNT:
        raise ValueError("Unexpected particle count")
    np.testing.assert_allclose(sig[0, :4, :4], np.cov(beam[:4], bias=True), rtol=1e-8, atol=1e-19)
    values = {}
    for p, i in sw.chain.PLANES:
        t = v2.tracking._moments(sig[-1, i:i+2, i:i+2], cen["pCentral"][-1])
        values[p] = sw.match.mismatch(sw.match.TwissTarget(t["beta"], t["alpha"]), targets[p])
    return values


def predict(path):
    """Use only the two pre-action scan solutions, never post-action remeasurements."""
    tag = path.parent.name
    result, _ = sw.match.load_result(path)
    other, _ = sw.match.load_result(path.parents[1]/alternate(tag)/"solution.json")
    check_pair(result, other)
    strengths = settings(result)
    rows = []
    with tempfile.TemporaryDirectory(prefix="qt_precheck_") as tmp:
        folder = Path(tmp)
        model = sw.chain.isolated_model(folder, line_name="ALL_ESA")
        validate(model, result, tag)
        validate(model, other, alternate(tag))
        state = segment(model, result)
        section = SimpleNamespace(backend=model.backend, names=state["usedline"])
        for source, initial in ((tag, result.initial), (alternate(tag), other.initial)):
            cases = [(None, None)] + [(spread, seed) for spread in SPREADS for seed in SEEDS]
            for spread, seed in cases:
                row = dict(tag=tag, source=source, sigma_dp=spread, seed=seed)
                if seed is not None:
                    beam = sample(initial, spread, seed)
                    v2.write_beam(folder/"beam.sdds", beam)
                for stage, key in (("before", "current"), ("after", "suggested")):
                    if seed is None:
                        values = linear(model, result, initial, strengths[key])
                        if source == tag:
                            for p in "xy":
                                np.testing.assert_allclose(values[p], result.diagnostics[stage+"_bmag"][p],
                                                           rtol=1.e-7)
                    else:
                        values = track(section, state, folder, strengths[key], beam, result.target_twiss)
                    row.update({stage+"_"+p: v for p, v in values.items()})
                rows.append(row)
    print("Predicted", tag, flush=True)
    return strengths, rows


def outcome(row):
    values = [float(row[stage+"_"+p]) for stage in ("before", "after") for p in "xy"]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite Bmag")
    before, after = max(values[:2]), max(values[2:])
    return after > sw.LIMIT, after > before


def score(workflow, snapshots, rows):
    """Only open the full-beam outcomes after all predictions have been frozen."""
    ref = sw.two.read(workflow/"settings.json")
    if ref["limit"] != sw.LIMIT or any(ref["snapshots"][t] != k for t, k in snapshots.items()):
        raise ValueError("Replay K1 or target tolerance differs from prediction")
    with (workflow/"actions.csv").open(newline="") as stream:
        truth = {"_".join(r[k] for k in ("group", "flag", "method")): outcome(r)
                 for r in csv.DictReader(stream) if r["action"] == "replay"}
    summary = []
    for cross in (False, True):
        for spread in (None, *SPREADS):
            selected = [r for r in rows if (r["tag"] != r["source"]) == cross and r["sigma_dp"] == spread]
            calls = {}
            for tag in snapshots:
                trials = [r for r in selected if r["tag"] == tag]
                if [r["seed"] for r in trials] != ([None] if spread is None else list(SEEDS)):
                    raise ValueError(f"Incomplete predictions for {tag}")
                # A single warning in the paired repeats is enough to flag a suggestion.
                calls[tag] = tuple(any(flags) for flags in zip(*(outcome(r) for r in trials)))
            stats = dict(source="cross" if cross else "same", model="linear" if spread is None else "tracking",
                         sigma_dp=spread, candidates=len(calls))
            for i, name in enumerate(("over_limit", "worse")):
                actual = {t for t in calls if truth[t][i]}
                flagged = {t for t in calls if calls[t][i]}
                stats[name] = len(actual)
                stats[name+"_caught"] = len(actual & flagged)
                stats[name+"_missed"] = sorted(actual - flagged)
                stats[name+"_false_alarms"] = sorted(flagged - actual)
            summary.append(stats)
    return summary


def run(output, workflow, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_precheck_", dir=output.resolve()))
    print("Output", root, flush=True)
    if workflow is None:
        workflow = sw.run(root, None, workers)
    tags = list(candidates())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(predict, [workflow/tag/"solution.json" for tag in tags]))
    rows = [r for _, predictions in results for r in predictions]
    sw.env.write_table(root/"predictions.csv", rows)
    snapshots = {tag: result[0] for tag, result in zip(tags, results, strict=True)}
    sw.two.fb.save(root/"settings.json", dict(limit=sw.LIMIT, snapshots=snapshots))
    summary = score(workflow, snapshots, rows)
    sw.two.fb.save(root/"summary.json", dict(limit=sw.LIMIT, particles=COUNT, seeds=SEEDS, results=summary))
    for row in summary:
        print(row["source"], row["sigma_dp"], "over limit caught", row["over_limit_caught"],
              "worse caught", row["worse_caught"], "worse missed", row["worse_missed"])
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--workflow", type=Path, help="Completed validate_matching_scan_workflow directory")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workflow, args.jobs)
