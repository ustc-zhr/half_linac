#!/usr/bin/env python3
"""Check HALF Quad-Scan archives through Matching with paired offline Elegant replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_reliability as reliability
from half_linac.src.apps.emit_measure.matching_combine import import_scan_baseline

two, chain, env = reliability.two, reliability.chain, reliability.env
match = two.match
SCANS = (("QL09", "PRF03", env.QL, "AB"), ("QT02", "PRF07", env.QT, "BD"),
         ("QT02", "PRF08", env.QT, "BD"))
LIMIT = 1.01


def scenarios():
    for source, flag, names, states in SCANS:
        for group in states:
            yield source, flag, names, group


def scan(task, base, root, *, replay=None):
    source, flag, names, group = task
    folder = base/group if replay is None else replay
    config = two.read(base/"inputs/workflow.json")
    preset, = [p for p in config["presets"] if (p["quad"], p["flag"]) == (source, flag)]
    grid = preset["scan"]["quadrupole"]
    if grid["mode"] != "absolute" or grid["unit"] != "1/m^2":
        raise ValueError("Expected absolute K1 grid")
    state = two.read(folder/"tracking.json")
    state["control"]["matrix_output"] = {}
    cen = chain.columns(folder/"tracking.cen", ("ElementName", "pCentral", "Particles"))
    i = cen["ElementName"].index("CHECK_"+source)
    pc = float(cen["pCentral"][i])
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geom = chain.resolve_element_image_geometry(context, flag, "vm")
    rows = []
    with tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        shutil.copyfile(folder/(source+".out"), work/(source+".out"))
        model = chain.isolated_model(work, line_name="ALL_ESA")
        for index, k in enumerate(np.linspace(grid["low"], grid["high"], grid["steps"])):
            point = work/str(index)
            chain.track_segment(model, state, point, source, [flag], k, pc)
            sig = chain.columns(point/"point.sig", ("ElementName", "Sx", "Sy"))
            mat = chain.columns(point/"point.mat", ("ElementName", *chain.MATRIX))
            j = sig["ElementName"].index(flag)
            if mat["ElementName"][j] != flag:
                raise ValueError("Scan matrix and tracking boundaries differ")
            m = np.array([mat[n][j] for n in chain.MATRIX]).reshape(4, 4)
            values, count = chain.image_widths(point/(flag+".out"), geom)
            rows.append(dict(k=k, maps=[m[0, :2].tolist(), m[2, 2:].tolist()],
                             particle=[sig["Sx"][j]*1000, sig["Sy"][j]*1000],
                             image=values["image"], gaussian=values["gaussian"],
                             fraction=count/cen["Particles"][i]))
    if replay is None:
        two.fb.save(root/f"{group}_{flag}.json", rows)
        print(group, flag, len(rows), flush=True)
    return rows


def methods(flag):
    return ("particle", "image", "gaussian") + (() if flag == "PRF08" else ("subset",))


def fit_summary(rows, flag, method, energy):
    result = {}
    for i, (p, _) in enumerate(chain.PLANES):
        selected = rows
        if method == "subset":
            if flag == "PRF08":
                raise ValueError("No fixed subset for PRF08")
            selected = rows[reliability.scan_window(int(flag == "PRF07"), i)]
        field = "image" if method == "subset" else method
        widths = [r[field][i] for r in selected]
        if None in widths:
            result[p+"plane"] = dict(status="invalid_width")
            continue
        matrix = chain.build_measurement_matrix([r["maps"][i] for r in selected])
        fit = chain.solve_beam_matrix(matrix, [r["k"] for r in selected], np.square(widths), energy)
        plane = dict(status=fit.status)
        if fit.status == "valid":
            plane.update(beta=fit.beta, alpha=fit.alpha, determinant=fit.determinant)
        result[p+"plane"] = plane
    return result


def snapshot(base, group, names):
    state = two.read(base/group/"tracking.json")
    return {n: float(state["lattice"][n]["K1"]) for n in names}


def measurement(model, source, flag, energy, summary, strengths):
    fields = [dict(element_id=n, field_name="K1", value=v, model_unit="1/m^2") for n, v in strengths.items()]
    full = dict(machine_id="half", control_backend="vm", fields=fields, line="ALL_ESA",
                fingerprint=model.fingerprint)
    local = [f for f in fields if model.names.index(source) <= model.names.index(f["element_id"])
             <= model.names.index(flag)]
    payload = dict(quad=source, flag=flag, machine_id="half", backend="vm", energy_mev=energy,
                   fit_summary=dict(leastSquares=summary), model_snapshot=dict(fields=local),
                   full_line_snapshot=full)
    imported = import_scan_baseline(model, payload)
    if {n: v["K1"] for n, v in imported.overrides.items()} != strengths:
        raise ValueError("Incomplete or altered scan snapshot")
    # All fields and the scan WATCH originate in this same frozen branch.
    imported.same_state_declared = True
    return imported


def scan_energy(folder, source):
    pc = chain.columns(folder/"tracking.cen", ("ElementName", "pCentral"))
    return chain.MASS_MEV*(np.hypot(pc["pCentral"][pc["ElementName"].index("CHECK_"+source)], 1)-1)


def inputs(task, method, base, root):
    source, flag, names, group = task
    energy = scan_energy(base/group, source)
    rows = two.read(root/f"{group}_{flag}.json")
    summary = fit_summary(rows, flag, method, energy)
    return energy, snapshot(base, group, names), summary


def limits(strengths, original):
    bounds = {}
    for n, k in strengths.items():
        width = 2. if n in env.QL else 1.
        center = original[n]
        lo, hi = center-width, center+width
        bounds[n] = match.MagnetLimit(max(0., lo) if center > 0 else lo,
                                      min(0., hi) if center < 0 else hi, 1.)
        bounds[n].bounds(k)
    return bounds


def label(task, method):
    return f"{task[3]}_{task[1]}_{method}"


def candidates(base, root):
    for task in scenarios():
        for method in methods(task[1]):
            if method == "particle":
                continue  # Diagnostic only. The operator receives projected images.
            _, _, summary = inputs(task, method, base, root)
            if all(v["status"] == "valid" for v in summary.values()):
                yield task, method


def solve(job, base, root):
    task, method = job
    source, flag, names, group = task
    folder = root/label(task, method)
    folder.mkdir()
    model = chain.isolated_model(folder, line_name="ALL_ESA")
    ref = two.read(base/"report.json")
    model.assert_unchanged(ref["stages"]["first"]["model"])
    energy, k, summary = inputs(task, method, base, root)
    measured = measurement(model, source, flag, energy, summary, k)
    config = two.read(base/"inputs/workflow.json")["matching"]
    request = match.MatchingRequest(measured, match.Point(names[-1], "exit"), limits(k, ref["original_k1"]),
                                    tolerance=LIMIT-1, initial_evaluations=config["initial_evaluations"],
                                    max_evaluations=config["max_evaluations"])
    result = match.solve_matching(model, request)
    match.save_result(folder/"solution.json", result)
    print(folder.name, result.status, result.diagnostics["before_bmag"], flush=True)
    if result.status == "no_usable_suggestion" or max(result.diagnostics["before_bmag"].values()) <= LIMIT:
        return
    changes = {q: m["suggested"] for q, m in result.magnets.items()}
    qt_source = None
    if names == env.QT:
        changes.update(snapshot(base, group, env.QL))
        qt_source = base/"updated"
    two.track(base/"inputs", folder/"replay", qt_source, changes)
    two.check_settings(two.read(base/"inputs/check.json")["lattice"],
                       two.read(folder/"replay/tracking.json")["lattice"], changes)


def truth(folder, name):
    beam = two.v2.load_beam(folder/(name+".out"))
    return {p: chain.moments(beam[j:j+2]) for p, j in chain.PLANES}


def tracked(folder, target, name):
    cen = chain.columns(folder/"tracking.cen", ("ElementName", "pCentral", "Particles"))
    i = cen["ElementName"].index(name)
    sig = np.load(folder/"covariance.npy")[i]
    result = {}
    for p, j in chain.PLANES:
        m = two.v2.tracking._moments(sig[j:j+2, j:j+2], cen["pCentral"][i])
        result[p] = match.mismatch(match.TwissTarget(m["beta"], m["alpha"]), target[p])
    return result


def target_at(ref, name):
    row = ref["groups"]["A"]["stations"][name]
    return {p: match.TwissTarget(row[p+"_design_beta"], row[p+"_design_alpha"]) for p, _ in chain.PLANES}


def decision(prediction, actual):
    if prediction is None:
        return "invalid"
    if max(prediction.values()) <= LIMIT:
        return "accept" if max(actual.values()) <= LIMIT else "false_accept"
    return "false_reject" if max(actual.values()) <= LIMIT else "continue"


def evaluate(task, base, root):
    source, flag, names, group = task
    folder = base/group
    ref = two.read(base/"report.json")
    observed = truth(folder, source)
    entrance = truth(folder, names[0])
    target = target_at(ref, names[-1])
    actual = tracked(folder, target, names[-1])
    rows = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        model = chain.isolated_model(Path(tmp), line_name="ALL_ESA")
        model.assert_unchanged(ref["stages"]["first"]["model"])
        for method in ("watch", *methods(flag)):
            energy, k, summary = inputs(task, method if method != "watch" else "particle", base, root)
            if method == "watch":
                summary = {p+"plane": dict(status="valid", beta=t.beta, alpha=t.alpha,
                                           determinant=(t.emittance*1.e6)**2) for p, t in observed.items()}
            info = dict(group=group, source=source, flag=flag, method=method, exit=names[-1],
                        status_x=summary["xplane"]["status"], status_y=summary["yplane"]["status"],
                        energy_mev=float(energy), truth_x=actual["x"], truth_y=actual["y"])
            if any(v["status"] != "valid" for v in summary.values()):
                rows.append(dict(info, decision="invalid"))
                continue
            meas = measurement(model, source, flag, energy, summary, k)
            start, end = match.Point(names[0]), match.Point(names[-1], "exit")
            match.check_snapshot(model, meas, [meas.point, start, end])
            inferred, energy_in, _ = match.prepare_matching_initial(model, meas, start)
            profile = model.profile(start, end, inferred, energy_in, meas.overrides, interiors=False)
            prediction = {}
            for p, _ in chain.PLANES:
                info["source_"+p] = match.mismatch(meas.planes[p], observed[p])
                info["entrance_"+p] = match.mismatch(inferred[p], entrance[p])
                prediction[p] = match.mismatch(match.endpoint(profile[p]), target[p])
                info["predicted_"+p] = prediction[p]
            rows.append(dict(info, decision=decision(prediction, actual)))
    two.fb.save(root/f"{group}_{flag}_evaluation.json", rows)


def remeasure(job, base, root):
    task, method = job
    source, flag, names, group = task
    folder = root/label(task, method)
    result, _ = match.load_result(folder/"solution.json")
    info = dict(status=result.status, action="hold", after_x=None, after_y=None, recheck_x=None,
                recheck_y=None, recheck=None, suggested_x=result.diagnostics["after_bmag"]["x"],
                suggested_y=result.diagnostics["after_bmag"]["y"])
    if result.status != "no_usable_suggestion" and max(result.diagnostics["before_bmag"].values()) > LIMIT:
        replay = folder/"replay"
        rows = scan(task, base, root, replay=replay)
        two.fb.save(folder/"repeat.json", rows)
        k = snapshot(folder, "replay", names)
        if k != {n: m["suggested"] for n, m in result.magnets.items()}:
            raise ValueError("Replay K1 differs from suggested K1")
        energy = scan_energy(replay, source)
        summary = fit_summary(rows, flag, method, energy)
        actual = tracked(replay, result.target_twiss, names[-1])
        info.update(action="replay", after_x=actual["x"], after_y=actual["y"], recheck="invalid")
        model = chain.isolated_model(folder, line_name="ALL_ESA")

        def compare(screen, fit, prefix):
            if not all(v["status"] == "valid" for v in fit.values()):
                info[prefix] = "invalid"
                return
            measured = measurement(model, source, screen, energy, fit, k)
            check = match.compare_measurement(model, result, measured)
            prediction = {p: check["planes"][p]["bmag"] for p, _ in chain.PLANES}
            info[prefix] = decision(prediction, actual)
            info[prefix+"_x"], info[prefix+"_y"] = prediction["x"], prediction["y"]

        compare(flag, summary, "recheck")
        if names == env.QT:
            other, other_method = ("PRF08", "image") if flag == "PRF07" else ("PRF07", "subset")
            alternate = scan((source, other, names, group), base, root, replay=replay)
            two.fb.save(folder/"alternate.json", alternate)
            compare(other, fit_summary(alternate, other, other_method, energy), "alternate")
    two.fb.save(folder/"assessment.json", info)


def report(base, root):
    diagnostics, actions, snapshots = [], [], {}
    for task in scenarios():
        source, flag, names, group = task
        rows = two.read(root/f"{group}_{flag}_evaluation.json")
        widths = two.read(root/f"{group}_{flag}.json")
        for row in rows:
            diagnostics.append(dict(row, min_frame_fraction=min(w["fraction"] for w in widths)))
            method = row["method"]
            if method in ("particle", "watch") or row["decision"] == "invalid":
                continue
            tag = label(task, method)
            folder = root/tag
            solution, _ = match.load_result(folder/"solution.json")
            info = two.read(folder/"assessment.json")
            k = snapshot(base, group, names)
            if k != {n: m["current"] for n, m in solution.magnets.items()}:
                raise ValueError("Solver snapshot differs from reference")
            np.testing.assert_allclose([row["predicted_"+p] for p in "xy"],
                                       [solution.diagnostics["before_bmag"][p] for p in "xy"], atol=1.e-8, rtol=0)
            snapshots[tag] = dict(current=k, suggested={n: m["suggested"] for n, m in solution.magnets.items()})
            actions.append(dict(group=group, flag=flag, method=method, decision=row["decision"],
                                before_x=row["truth_x"], before_y=row["truth_y"],
                                alternate=None, alternate_x=None, alternate_y=None) | info)
    env.write_table(root/"diagnostics.csv", diagnostics)
    env.write_table(root/"actions.csv", actions)
    two.fb.save(root/"settings.json", dict(limit=LIMIT, snapshots=snapshots))
    return diagnostics, actions


def run(output, base, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_scan_workflow_", dir=output.resolve()))
    print("Output", root, flush=True)
    if base is None:
        base = two.run(root)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def batch(fn, jobs):
            list(pool.map(partial(fn, base=base, root=root), jobs))
        batch(scan, scenarios())
        jobs = list(candidates(base, root))
        batch(solve, jobs)
        batch(evaluate, scenarios())
        batch(remeasure, jobs)
    report(base, root)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--base", type=Path, help="Existing V3.6 two-stage replay directory")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.jobs)
