#!/usr/bin/env python3
"""Compare repeated inverse matching and target-residual feedback on frozen HALF VM particles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_tracking as study

match, v2 = study.match, study.v2
CASES = tuple(c for c in study.CASES if all(study.comparable(c, p) for p in "xy"))
GAIN = 0.8
PENALTY = 0.01
DIFFERENCE = 1e-4


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def observe(base, folder, case, model, solution, settings):
    """One expensive feedback sample. Include RF timing, wakes and upstream losses."""
    folder.mkdir()
    start, target = study.CASES[case]
    state = json.loads((base/"check.json").read_text())
    line = state["usedline"]
    state["usedline"] = line[:line.index(target.element)+int(target.edge == "exit")]
    control = state["control"]
    control["sdds_beam"]["input"] = '"' + str(base/"input.sdds") + '"'
    for key in ("twiss_output", "matrix_output"):
        control.pop(key, None)
    for key in ("magnets", "bpm_centroid"):
        control["run_setup"].pop(key, None)
    for name, value in settings.items():
        state["lattice"][name]["K1"] = str(value)
    section = SimpleNamespace(backend=model.backend, names=state["usedline"])
    cen, sig = v2.tracking.run_particle_tracking(section, state, folder, lambda: False)
    ref = cen["ElementName"].index("CHECK_"+start)
    beam, pc, charge = study.source_data(base, start)
    np.testing.assert_array_equal(v2.load_beam(folder/(start+".out")), beam)
    np.testing.assert_allclose(cen["pCentral"][ref], pc, rtol=1e-12)
    np.testing.assert_allclose(v2.chain.columns(folder/"tracking.cen", ("Charge",))["Charge"][ref],
                               charge, rtol=1e-10, atol=0)
    n, survivors = int(cen["Particles"][ref]), int(cen["Particles"][-1])
    if n != beam.shape[1] or not 0 < survivors <= n:
        raise ValueError("Invalid particle count")
    final_pc = cen["pCentral"][-1]
    observation = dict(energy_mev=float(v2.chain.MASS_MEV*(np.hypot(final_pc, 1)-1)),
                       entering=n, lost=n-survivors, transmission_pct=100*survivors/n)
    for p, j in v2.chain.PLANES:
        block = sig[ref:, j:j+2, j:j+2]
        first = v2.tracking._moments(block[0], pc)
        last = v2.tracking._moments(block[-1], final_pc)
        peak = int(np.argmax(block[:, 0, 0]))
        if last["beta"] is None:
            raise ValueError("Invalid target moments")
        measured = match.Twiss(last["beta"], last["alpha"], last["norm_um"]*1e-6/final_pc)
        observation[p] = dict(twiss=asdict(measured), bmag=match.mismatch(measured, solution.target_twiss[p]),
                              norm_um=last["norm_um"], growth_pct=100*(last["norm_um"]/first["norm_um"]-1),
                              rms_mm=last["rms_mm"], peak_mm=float(np.sqrt(block[peak, 0, 0])*1000),
                              peak_m=float(cen["s"][ref+peak]-cen["s"][ref]))
    save(folder/"observation.json", observation)
    return observation


def snapshot(solution, settings):
    overrides = deepcopy(solution.request["measurement"]["overrides"])
    for name, value in settings.items():
        overrides[name]["K1"] = float(value)
    return overrides


def inverse_step(model, seed, previous, settings, observation, fresh):
    req = seed.request
    planes = {p: match.Twiss(**observation[p]["twiss"]) for p in "xy"}
    measurement = match.MeasurementBaseline(match.Point(**req["target"]), observation["energy_mev"],
        planes, "half", "vm", "ALL_ESA", snapshot(seed, settings), same_state_declared=True)
    request = match.MatchingRequest(measurement, measurement.point,
        {n: match.MagnetLimit(**lim) for n, lim in req["magnets"].items()},
        tolerance=req["tolerance"], initial_evaluations=req["initial_evaluations"],
        max_evaluations=req["max_evaluations"], target_twiss=seed.target_twiss,
        previous=None if fresh else match.IterationReference.from_result(previous))
    result = match.solve_matching(model, request)
    info = dict(status=result.status, evaluations=result.diagnostics["evaluations"],
                rank=result.diagnostics["rank"], reason=result.diagnostics["outcome_reason"],
                inferred_mev=result.initial["energy_mev"],
                inferred_planes=result.initial["planes"], predicted=result.diagnostics["after_bmag"])
    values = {n: change["suggested"] for n, change in result.magnets.items()}
    return (None if result.status == "no_usable_suggestion" else values), info, result


def snap_zero(seed, current, proposed):
    """Avoid singular near-zero QUAD maps in Elegant 2022.1.0 at the polarity bound."""
    snapped = {}
    for name, value in proposed.items():
        if 0 < abs(value) < 1e-12:
            lo, hi = match.MagnetLimit(**seed.request["magnets"][name]).bounds(current[name])
            if lo <= 0 <= hi:
                snapped[name] = value
                proposed[name] = 0.
    return snapped


def validate_step(seed, current, proposed):
    if current.keys() != proposed.keys() or current.keys() != seed.magnets.keys():
        raise ValueError("Incomplete feedback step")
    for n, value in proposed.items():
        lo, hi = match.MagnetLimit(**seed.request["magnets"][n]).bounds(current[n])
        if not lo <= value <= hi:
            raise ValueError(f"{n} exceeds the original K1 window or per-round step limit")


def expand_window(seed):
    """Sensitivity test only. Keep the original center, polarity and per-step cap."""
    for name, values in seed.magnets.items():
        k = values["current"]
        limit = seed.request["magnets"][name]
        limit["lower"] = max(0., k-2) if k > 0 else k-2
        limit["upper"] = min(0., k+2) if k < 0 else k+2


def evaluate(task):
    base, root, case, method, rounds, window = task
    work = root/case/(method if window == 1 else "expanded_"+method)
    work.mkdir()
    seed = match.load_result(root/case/"solution.json")[0]
    model, _, _, overrides = study.prepare_model(base, work, case)
    model.assert_unchanged(seed.model["fingerprint"])
    if overrides != seed.request["measurement"]["overrides"] or seed.status == "no_usable_suggestion":
        raise ValueError("Invalid initial suggestion")
    if window == 2:
        expand_window(seed)
    current = {n: k["suggested"] for n, k in seed.magnets.items()}
    previous = seed
    observed = json.loads((root/case/"initial"/"observation.json").read_text())
    history = []
    terminal = None
    stop = "budget"
    for step in range(1, rounds+1):
        if max(observed[p]["bmag"] for p in "xy")-1 <= seed.request["tolerance"]:
            stop = "target_met"
            break
        if method == "response":
            values, info = response_step(model, seed, current, observed)
        else:
            try:
                values, info, previous = inverse_step(model, seed, previous, current, observed, method == "fresh")
            except ValueError as exc:
                if method != "inverse" or not str(exc).startswith("Entrance energy changed"):
                    raise
                target = match.Point(**seed.request["target"])
                energy = model.energy_at(observed["energy_mev"], target, match.Point(**seed.start),
                                         snapshot(seed, current))
                terminal = dict(evaluations=0, inferred_mev=energy, reason=str(exc))
                stop = "energy_mismatch"
                break
        if values is None:
            terminal = info
            stop = info["status"]
            break
        snapped = snap_zero(seed, current, values)
        if snapped:
            info["snapped_to_zero"] = snapped
        validate_step(seed, current, values)
        observed = observe(base, work/str(step), case, model, seed, values)
        history.append(dict(step=step, k1=values, model=info, observation=observed))
        current = values
        print(case, method, step, info["evaluations"], *(round(observed[p]["bmag"], 6) for p in "xy"),
              "lost", observed["lost"], flush=True)
        save(work/"history.json", history)
    if max(observed[p]["bmag"] for p in "xy")-1 <= seed.request["tolerance"]:
        stop = "target_met"
    model.assert_unchanged(seed.model["fingerprint"])
    record = dict(case=case, method=method, window=window, stop=stop, terminal=terminal, history=history)
    save(work/"result.json", record)
    print(case, method, stop, flush=True)
    return record


def prepare(task):
    base, root, case = task
    study.solve(task)
    seed = match.load_result(root/case/"solution.json")[0]
    model, _, _, _ = study.prepare_model(base, root/case, case)
    current = {n: k["current"] for n, k in seed.magnets.items()}
    suggested = {n: k["suggested"] for n, k in seed.magnets.items()}
    validate_step(seed, current, suggested)
    observe(base, root/case/"baseline", case, model, seed, current)
    observe(base, root/case/"initial", case, model, seed, suggested)


def residual(planes, targets):
    """Use exactly the four dimensionless optical coordinates of solve_matching."""
    values = []
    for p in "xy":
        ratio = planes[p].beta / targets[p].beta
        values.extend([np.log(ratio), planes[p].alpha - targets[p].alpha*ratio])
    return np.asarray(values)


def correction(response, error, lower, upper):
    """Bounded damped least squares, in units of each magnet's maximum step."""
    singular = np.linalg.svd(response, compute_uv=False)
    rank = int(np.sum(singular > max(1e-10, singular[0]*1e-6)))
    if rank < 4:
        return None, dict(status="rank_deficient", rank=rank)
    n = response.shape[1]
    fit = lsq_linear(np.vstack([response, PENALTY*np.eye(n)]),
                     np.r_[-GAIN*error, np.zeros(n)], bounds=(lower, upper), method="bvls")
    if not fit.success:
        raise RuntimeError(fit.message)
    predicted = np.linalg.norm(error + response @ fit.x)
    info = dict(status="correction", rank=rank, singular=singular.tolist(),
                norm=float(np.linalg.norm(error)), predicted_norm=float(predicted))
    if predicted >= info["norm"] - 1e-10:
        info["status"] = "no_predicted_improvement"
        return None, info
    return fit.x, info


def response_step(model, seed, current, observation):
    """Hold the original entrance fixed. Only the residual comes from tracking."""
    names = list(seed.magnets)
    strengths = np.array([current[n] for n in names])
    limits = [match.MagnetLimit(**seed.request["magnets"][n]) for n in names]
    scale = np.array([lim.max_change for lim in limits])
    lo, hi = np.array([lim.bounds(k) for lim, k in zip(limits, strengths, strict=True)]).T
    start, target = match.Point(**seed.start), match.Point(**seed.request["target"])
    entrance = {p: match.Twiss(**seed.initial["planes"][p]) for p in "xy"}
    targets = seed.target_twiss
    measured = {p: match.Twiss(**observation[p]["twiss"]) for p in "xy"}
    error = residual(measured, targets)
    cache = {}

    def forward(values):
        key = tuple(values)
        if key not in cache:
            settings = snapshot(seed, dict(zip(names, values, strict=True)))
            profiles = model.profile(start, target, entrance, seed.initial["energy_mev"], settings,
                                     interiors=False)
            cache[key] = residual({p: match.endpoint(profiles[p]) for p in "xy"}, targets)
        return cache[key]

    jac = np.empty((4, len(names)))
    for i, k in enumerate(strengths):
        left, right = strengths.copy(), strengths.copy()
        left[i], right[i] = max(k-DIFFERENCE, lo[i]), min(k+DIFFERENCE, hi[i])
        jac[:, i] = (forward(right)-forward(left))/(right[i]-left[i])
    delta, info = correction(jac*scale, error, (lo-strengths)/scale, (hi-strengths)/scale)
    info.update(evaluations=len(cache), jacobian=jac.tolist(), residual=error.tolist())
    if delta is None:
        return None, info
    values = np.clip(strengths + scale*delta, lo, hi)
    return dict(zip(names, values.tolist(), strict=True)), info


def tasks(base, root, rounds):
    # RF fresh is a diagnostic with two new planes each time. The strict inverse
    # branch must keep the application's energy consistency check intact.
    for window in (1, 2):
        for case in ("RF", "QL", "QT"):
            if case not in CASES or (window == 2 and case == "QT"):
                continue
            if case == "RF":
                yield base, root, case, "fresh", rounds, window
            if window == 1 or case == "QL":
                yield base, root, case, "inverse", rounds, window
            yield base, root, case, "response", rounds, window


def fingerprints(base):
    inputs = ["vm.json", "check.json", "workflow.json", "QL07.out", "QT01.out", "check.cen"]
    inputs += [p.name for p in sorted(base.glob("*.sdds"))]
    return {n: study.digest(base/n) for n in inputs}


def run(output, rounds, jobs):
    if rounds < 1 or jobs < 1:
        raise ValueError("Positive rounds and workers required")
    output.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix="matching_feedback_", dir=output.resolve()))
    print("Output", root, flush=True)
    base = root/"inputs"
    base.mkdir()
    v2.freeze(base)
    hashes = fingerprints(base)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(prepare, [(base, root, c) for c in CASES]))
        records = list(pool.map(evaluate, tasks(base, root, rounds)))
    controls = rf_controls(base, root, records)
    if fingerprints(base) != hashes:
        raise ValueError("Frozen VM inputs changed")
    collect(base, root, rounds, records, controls)
    return root


def rf_controls(base, root, records):
    """Probe only the first proposed step. These observations never steer the fit."""
    branch, = [r for r in records if r["case"] == "RF" and r["window"] == 1 and r["method"] == "response"]
    if not branch["history"]:
        return []
    seed = match.load_result(root/"RF"/"solution.json")[0]
    model, _, _, _ = study.prepare_model(base, root/"RF", "RF")
    initial = {n: v["suggested"] for n, v in seed.magnets.items()}
    proposal = branch["history"][0]["k1"]
    controls = []
    for fraction in (.25, .5, .75):
        values = {n: k + fraction*(proposal[n]-k) for n, k in initial.items()}
        validate_step(seed, initial, values)
        folder = root/"RF"/f"fraction_{fraction}"
        obs = observe(base, folder, "RF", model, seed, values)
        controls.append(dict(fraction=fraction, k1=values, observation=obs))
    return controls


def loss_sites(folder):
    """Count losses by element name (including repeated collimators) from the match entrance."""
    table = v2.chain.columns(folder/"tracking.cen", ("ElementName", "Particles"))
    names, counts = table["ElementName"], table["Particles"]
    start = names.index("CHECK_QL07")
    sites = {}
    for i in range(start+1, len(names)):
        lost = int(counts[i-1]-counts[i])
        if lost:
            sites[names[i]] = sites.get(names[i], 0) + lost
    return sites


def summarize(record, initial):
    history = record["history"]
    last = history[-1]["observation"] if history else initial
    evaluations = sum(r["model"]["evaluations"] for r in history)
    if record["terminal"]:
        evaluations += record["terminal"]["evaluations"]
    return dict(steps=len(history), profile_evaluations=evaluations,
                worst_bmag=max(last[p]["bmag"] for p in "xy"),
                added_losses=last["lost"]-initial["lost"],
                delta_norm_x_um=last["x"]["norm_um"]-initial["x"]["norm_um"])


def csv_row(case, method, window, step, observation, evaluations):
    row = dict(case=case, method=method, window=window, step=step, profile_evaluations=evaluations)
    for k in ("energy_mev", "entering", "lost", "transmission_pct"):
        row[k] = observation[k]
    for p in "xy":
        data = observation[p]
        row.update({p+"_"+k: v for k, v in data["twiss"].items()})
        row.update({p+"_"+k: v for k, v in data.items() if k != "twiss"})
    return row


def collect(base, root, rounds, records, controls):
    version = next(s.split(",")[0] for s in (base/"check.log").read_text().splitlines() if "This is elegant" in s)
    report = dict(sha256=fingerprints(base), elegant=version, rounds=rounds, gain=GAIN,
                  penalty=PENALTY, difference=DIFFERENCE, cases={}, results=records, rf_controls=controls)
    rows = []
    for case in CASES:
        seed = match.load_result(root/case/"solution.json")[0]
        entry = dict(start=seed.start, target=seed.request["target"], tolerance=seed.request["tolerance"],
                     target_twiss={p: asdict(t) for p, t in seed.target_twiss.items()},
                     entrance=seed.initial, fingerprint=seed.model["fingerprint"], magnets=seed.magnets,
                     limits=seed.request["magnets"], seed_evaluations=seed.diagnostics["evaluations"],
                     model_energy_mev=seed.candidate["x"][-1]["energy_mev"])
        entry["entrance"].pop("sources", None)
        for phase in ("baseline", "initial"):
            folder = root/case/phase
            obs = json.loads((folder/"observation.json").read_text())
            if case == "RF":
                obs["loss_sites"] = loss_sites(folder)
            entry[phase] = obs
            rows.append(csv_row(case, phase, 1, -1 if phase == "baseline" else 0, obs,
                                0 if phase == "baseline" else entry["seed_evaluations"]))
        report["cases"][case] = entry
    for record in records:
        case, method, window = record["case"], record["method"], record["window"]
        record["summary"] = summarize(record, report["cases"][case]["initial"])
        for item in record["history"]:
            obs = item["observation"]
            if case == "RF":
                folder = root/case/(method if window == 1 else "expanded_"+method)/str(item["step"])
                obs["loss_sites"] = loss_sites(folder)
                if sum(obs["loss_sites"].values()) != obs["lost"]:
                    raise ValueError("Inconsistent RF loss accounting")
            rows.append(csv_row(case, method, window, item["step"], obs, item["model"]["evaluations"]))
    save(root/"report.json", report)
    with (root/"rounds.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(root, report)


def plot(root, report):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(11, 7.2), layout="constrained")
    axes = fig.subplots(2, 2).flat
    colors = {"inverse": "#1662a3", "response": "#008874", "fresh": "#b05a23"}
    labels = {"inverse": "Inverse", "response": "Response", "fresh": "New baseline"}
    panels = [("QT", "QT06  /  Original limits"), ("QL", "QL12  /  Effect of K1 limits"),
              ("RF", "Across RF  /  Target Twiss"), ("RF", "Across RF  /  Particle loss")]
    for index, (case, title) in enumerate(panels):
        ax = axes[index]
        seed = report["cases"][case]
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#17344b")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.23)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Additional tracking evaluations")
        if index != 3:
            ax.set_ylabel("Larger of X and Y Bmag")
            ax.axhline(1+seed["tolerance"], color="#586575", lw=1, ls=":")
        else:
            ax.set_ylabel("Particles lost in segment")
            ax.axhline(seed["baseline"]["lost"], color="#586575", lw=1, ls=":", label="Before matching")
        for r in report["results"]:
            if r["case"] != case or (case == "RF" and r["window"] == 2) or not r["history"]:
                continue
            method = r["method"]
            wide = r["window"] == 2
            observations = [seed["initial"]] + [item["observation"] for item in r["history"]]
            values = [o["lost"] if index == 3 else max(o[p]["bmag"] for p in "xy") for o in observations]
            ax.plot(range(len(values)), values, "s--" if wide else "o-", color=colors[method], lw=2,
                    ms=5, label=labels[method]+(" (wider)" if wide else ""))
        if index != 3:
            ax.set_ylim(bottom=.997)
        ax.legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle("HALF   /   Twiss feedback from the same linear solution", fontsize=15, weight="bold")
    fig.savefig(root/"feedback.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--rounds", type=int, default=5, help="maximum additional tracking trials per branch")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.output, args.rounds, args.jobs)
