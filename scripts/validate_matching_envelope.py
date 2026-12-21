#!/usr/bin/env python3
"""V3.7: envelope-constrained two-stage HALF matching with full Elegant replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.optimize import least_squares, minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_two_stage as two

REF = ROOT/"docs"/"analysis"/"assets"/"half_matching_two_stage.json"
QL = tuple(f"QL{i:02d}" for i in range(7, 13))
QT = tuple(f"QT{i:02d}" for i in range(1, 7))
LIMIT = 1.01
SECTIONS = ("QL12", "QT01_in", "QT06", "ENY")
PLANES = ("x", "y")


def strengths(values, names):
    return np.array([values[n] for n in names], dtype=float)


def window(original, delta):
    return (np.where(original > 0, np.maximum(0, original-delta), original-delta),
            np.where(original < 0, np.minimum(0, original+delta), original+delta))


def geometry(state, names):
    line = state["usedline"]
    path = line[line.index(names[0]):line.index(names[-1])+1]
    result = []
    for n in path:
        e = state["lattice"][n]
        length = float(e.get("L", 0))
        if n in names and e["TYPE"] == "QUAD":
            result.append((length, 0.))
        elif e["TYPE"] == "DRIF":
            result[-1] = (result[-1][0], result[-1][1]+length)
        elif length or float(e.get("KICK", 0)) or e["TYPE"] not in ("WATCH", "MONI", "HKICK", "VKICK"):
            raise ValueError("Unsupported optics in matching block: "+n)
    if tuple(n for n in path if n in names) != names:
        raise ValueError("Unexpected quadrupole order")
    return result


def coordinates(beta, alpha, target, p):
    ratio = beta/target[p+"_design_beta"]
    return math.log(ratio), alpha-target[p+"_design_alpha"]*ratio


def residual(row):
    return np.array([z for p in PLANES for z in coordinates(row[p+"_beta"], row[p+"_alpha"], row, p)])


def predict(k, block, entrance, target):
    """Thick-lens transport for proposing K1 only. The two-plane score comes from tracking."""
    result = []
    for p, sign in (("x", 1), ("y", -1)):
        a, b, c, d = 1., 0., 0., 1.
        for strength, (length, drift) in zip(k, block, strict=True):
            q = sign*strength
            w = math.sqrt(abs(q))
            if q > 0:
                u, v = math.cos(w*length), math.sin(w*length)/w
            elif q < 0:
                u, v = math.cosh(w*length), math.sinh(w*length)/w
            else:
                u, v = 1., length
            a, b, c, d = u*a+v*c, u*b+v*d, -q*v*a+u*c, -q*v*b+u*d
            a, b = a+drift*c, b+drift*d
        beta, alpha = entrance[p+"_beta"], entrance[p+"_alpha"]
        gamma = (1+alpha**2)/beta
        result.extend(coordinates(a*a*beta-2*a*b*alpha+b*b*gamma,
                                  -a*c*beta+(a*d+b*c)*alpha-b*d*gamma, target, p))
    return np.array(result)


def ql_model(state, ref):
    seed = strengths(ref["stages"]["first"]["k1"], QL)
    points = ref["groups"]["D"]["stations"]
    block = geometry(state, QL)

    def model(k):
        return predict(k, block, points["QL07_in"], points["QL12"])

    offset = residual(points["QL12"])-model(seed)
    return lambda k: model(k)+offset


def bmag(error):
    u, a = error.reshape(2, 2).T
    return np.cosh(u)+.5*a*a*np.exp(-u)


def proposals(state, ref):
    """Sample target-relative residuals, minimizing the largest QL change for each."""
    original = strengths(ref["original_k1"], QL)
    seed = strengths(ref["stages"]["first"]["k1"], QL)
    model = ql_model(state, ref)
    lo, hi = window(original, 2.)
    yield "D", seed
    # Vary both planes within the Bmag tolerance. Include single-plane moves.
    for i, (x, y) in enumerate(directions()):
        target = np.r_[x, y]
        fit = minimize(lambda z: z[-1], np.r_[seed, max(abs(seed-original))], method="SLSQP",
                       bounds=[*zip(lo, hi), (0., 2.)],
                       constraints=[dict(type="eq", fun=lambda z: model(z[:-1])-target),
                                    dict(type="ineq", fun=lambda z: z[-1]-abs(z[:-1]-original))],
                       options=dict(ftol=1e-10, maxiter=80))
        if fit.success:
            yield f"L{i:02d}", fit.x[:-1]


def directions():
    zero = (0., 0.)
    ring = [(round(.12*math.cos(i*math.pi/4), 9), round(.12*math.sin(i*math.pi/4), 9))
            for i in range(8)]
    yield zero, zero
    for point in ring:
        yield point, zero
        yield zero, point
    for x in ring[::2]:
        for y in ring:
            yield x, y


def evaluate(task):
    base, root, design, settings, name = task
    with tempfile.TemporaryDirectory(dir=root) as temp:
        path = Path(temp)
        two.track(base, path/name, None, settings)
        two.check_settings(two.read(base/"check.json")["lattice"],
                           two.read(path/name/"tracking.json")["lattice"], settings)
        profile = two.profile(path, name, design)
        summary = two.summarize(profile)
        beam = two.v2.load_beam(path/name/"QT01.out")
        summary.update(name=name, k1=settings, qt_sha256=hashlib.sha256(beam.tobytes()).hexdigest())
        return summary


def batch(pool, base, root, design, queries, tag):
    tasks = [(base, root, design, k, name) for name, k in queries]
    samples = list(pool.map(evaluate, tasks))
    two.fb.save(root/(tag+".json"), samples)
    return samples


def prepare(root, source):
    ref = two.read(REF)
    if source is None:
        base = root/"inputs"
        base.mkdir()
        two.v2.freeze(base)
    else:
        base = source.resolve()/"inputs"
    hashes = two.fb.fingerprints(base)
    for name, digest in ref["stages"]["inputs"].items():
        if name in ("vm.json", "workflow.json") or name.endswith(".sdds"):
            if hashes[name] != digest:
                raise ValueError("Incompatible V3.6 source: "+name)
    state = two.read(base/"check.json")
    for n, value in ref["original_k1"].items():
        if float(state["lattice"][n]["K1"]) != value:
            raise ValueError("Different original strengths")
    model = two.v2.chain.isolated_model(root, line_name="ALL_ESA")
    model.assert_unchanged(ref["stages"]["first"]["model"])
    design = model.backend.get_optics_profile(model.names[0], model.names[-1], seq="ent2exit", twiss_only=True)
    return base, ref, state, design, hashes


def search_ql(pool, base, root, design, state, ref):
    seed = ref["stages"]["second"]["k1"]
    queries = [(name, {**dict(zip(QL, map(float, point))), **seed}) for name, point in proposals(state, ref)]
    return batch(pool, base, root, design, queries, "ql")


def score(sample, ref):
    points = sample["stations"]
    k = sample["k1"]
    delta = {n: abs(k[n]-ref["original_k1"][n]) for n in QL+QT}
    result = dict(id=sample["name"], ql_delta=max(delta[n] for n in QL),
                  qt_delta=max(delta[n] for n in QT), lost=points["ENY"]["lost"])
    for stage, exit_name in zip(("ql", "qt"), ("QL12", "QT06")):
        for p in PLANES:
            value = points[exit_name][p+"_bmag"]
            if value is None or not math.isfinite(value):
                raise ValueError("Missing exit Bmag")
            result[stage+"_"+p] = value
    result["M"] = max(result[s+"_"+p] for s in ("ql", "qt") for p in PLANES)
    for label, segment in zip(("ql", "rf", "qt", "tail"), SECTIONS):
        for p in PLANES:
            result[label+"_"+p+"_mm"] = sample["peaks"][segment][p]["rms_mm"]
    for p in PLANES:
        result[p+"_norm_um"] = points["QT06"][p+"_norm_um"]
        result["eny_"+p+"_mm"] = points["ENY"][p+"_rms_mm"]
    result.update(k)
    return result


def adjust_qt(sample, state, ref, target=None, shift=None):
    """Fit QT from this trial's QT01 entrance and measured QT06 residual, never from another QL."""
    if target is None:
        target = np.zeros(4)
    seed = strengths(sample["k1"], QT)
    block = geometry(state, QT)
    points = sample["stations"]
    def model(k):
        return predict(k, block, points["QT01_in"], points["QT06"])

    offset = residual(points["QT06"])-model(seed)
    center = seed if shift is None else seed+shift
    lo, hi = window(strengths(ref["original_k1"], QT), 1.)
    fit = least_squares(lambda k: np.r_[model(k)+offset-target, .025*(k-center)],
                        seed, bounds=(lo, hi), max_nfev=40)
    return {**sample["k1"], **dict(zip(QT, map(float, fit.x)))}


def refit(pool, base, root, design, state, ref, samples):
    queries = []
    for sample in samples:
        row = score(sample, ref)
        if row["id"] != "D" and max(row["ql_x"], row["ql_y"]) <= LIMIT:
            queries.append((row["id"].replace("L", "T"), adjust_qt(sample, state, ref)))
    return batch(pool, base, root, design, queries, "qt")


def qt_moves(sample, state, ref):
    """Explore the two local null directions and controlled offsets from the QT06 target."""
    k = strengths(sample["k1"], QT)
    block = geometry(state, QT)
    points = sample["stations"]
    def model(values):
        return predict(values, block, points["QT01_in"], points["QT06"])
    jac = np.array([(model(k+h)-model(k-h))/2e-5 for h in np.eye(6)*1e-5]).T
    _, _, vt = np.linalg.svd(jac)
    for direction in vt[4:]:
        for step in (-.40, -.15, .15, .40):
            yield adjust_qt(sample, state, ref, shift=step*direction)
    for axis in np.eye(4):
        for sign in (-1, 1):
            yield adjust_qt(sample, state, ref, target=axis*sign*.10)


def reduced_window(state, ref):
    """Optimize over the interior of both Bmag disks as well as the sampled directions."""
    k = strengths(ref["stages"]["first"]["k1"], QL)
    model = ql_model(state, ref)

    def cost(values):
        return bmag(model(values))

    original = strengths(ref["original_k1"], QL)
    lo, hi = window(original, 2.)
    for cap in (1.002, 1.005, 1.008, 1.009, 1.0094, 1.0097, 1.01):
        fit = minimize(lambda z: z[-1], np.r_[k, 2.], method="SLSQP",
                       bounds=[*zip(lo, hi), (0., 2.)],
                       constraints=dict(type="ineq", fun=lambda z: np.r_[cap-cost(z[:-1]),
                                                                         z[-1]-abs(z[:-1]-original)]),
                       options=dict(ftol=1e-10, maxiter=100))
        if fit.success:
            yield f"W{round(10000*(cap-1)):03d}", {**dict(zip(QL, map(float, fit.x[:-1]))),
                                                   **ref["stages"]["second"]["k1"]}


def probe(pool, base, root, design, state, ref, seed):
    queries = [(f"P{i:02d}", values) for i, values in enumerate(qt_moves(seed, state, ref))]
    queries.extend(reduced_window(state, ref))
    return batch(pool, base, root, design, queries, "probe")


def refine(pool, base, root, design, state, ref, seed, qt, probes):
    """Combine measured favorable QT directions with upstream candidates reducing loss and peaks."""
    baseline = score(seed, ref)
    # Two groups of four signed null-space probes followed by +/- probes of each coordinate.
    moves = [score(s, ref) for s in probes[:16]]
    best_null = min(moves[:8], key=lambda r: r["tail_x_mm"])
    shift = strengths(best_null, QT)-strengths(seed["k1"], QT)
    # Use the measured QT06 residual of the best horizontal probe for smaller steps.
    best = min(probes[8:12], key=lambda s: score(s, ref)["tail_x_mm"])
    direction = residual(best["stations"]["QT06"])
    queries = []
    for s in qt+probes[16:]:
        r = score(s, ref)
        narrow = r["id"].startswith("W")
        if r["M"] > LIMIT or (not narrow and any(r[k] > baseline[k] for k in ("rf_y_mm", "ql_y_mm", "lost"))):
            continue
        for i, (fraction, weight) in enumerate(((.3, .55), (.65, .6), (.85, 0.), (0., 1.), (.82, 1.))):
            if narrow and i not in (1, 2):
                continue
            goal = direction*fraction
            goal[2] = -.02
            values = adjust_qt(s, state, ref, goal, shift*weight)
            queries.append((f"{r['id']}-{i}", values))
    return batch(pool, base, root, design, queries, "refine")


PEAKS = tuple(s+"_"+p+"_mm" for s in ("ql", "rf", "qt", "tail") for p in PLANES)
QUALITY = (*PEAKS, "lost", "x_norm_um", "y_norm_um", "ql_delta")
STEP = .002


def accepted(row, baseline):
    return row["M"] <= LIMIT and all(row[k] <= baseline[k] for k in QUALITY)


def select(rows):
    d = rows[0]
    optical = [r for r in rows if r["M"] <= LIMIT]
    eligible = [r for r in optical if accepted(r, d)]
    return dict(baseline=d, envelope=min(eligible, key=lambda r: r["tail_x_mm"]),
                narrow=min(optical, key=lambda r: (r["ql_delta"], r["tail_x_mm"])),
                loss=min(optical, key=lambda r: (r["lost"], r["tail_x_mm"])))


def perturbations(chosen):
    for key in ("baseline", "envelope"):
        r = chosen[key]
        settings = {n: r[n] for n in QL+QT}
        for n in settings:
            for step in (-STEP, STEP):
                yield f"{r['id']}_{n}_{step:+.3f}", {**settings, n: settings[n]+step}


def validation(pool, base, root, design, ref, samples):
    chosen = select([score(s, ref) for s in samples])
    checks = batch(pool, base, root, design, perturbations(chosen), "sensitivity")
    replay = [(r["id"], {n: r[n] for n in QL+QT}) for r in chosen.values()]
    for s in batch(pool, base, root, design, replay, "replay"):
        if s != next(original for original in samples if original["name"] == s["name"]):
            raise ValueError("Non-reproducible result: "+s["name"])
    return checks


def validate_samples(samples, ref):
    first = samples[0]
    if first["name"] != "D" or any(first[k] != ref["groups"]["D"][k] for k in ("stations", "peaks", "losses")):
        raise ValueError("Cannot reproduce V3.6 D")
    entrances = {}
    settings = set()
    for sample in samples:
        k = sample["k1"]
        for names, delta in ((QL, 2.), (QT, 1.)):
            lo, hi = window(strengths(ref["original_k1"], names), delta)
            point = strengths(k, names)
            if not (np.all(point >= lo) and np.all(point <= hi)):
                raise ValueError("Outside study window")
        key = tuple(k[n] for n in QL+QT)
        if key in settings:
            raise ValueError("Repeated setting")
        settings.add(key)
        source = sample["qt_sha256"]
        if entrances.setdefault(key[:len(QL)], source) != source:
            raise ValueError("Different QT01 particles at identical QL settings")
    return len(entrances)


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(root, ref, hashes, samples, checks, controls):
    counts = validate_samples(samples, ref)
    rows = [score(s, ref) for s in samples]
    chosen = select(rows)
    baseline = chosen["baseline"]
    sensitivity = [score(s, ref) for s in checks]
    for r in rows+sensitivity:
        r["optics"] = r["M"] <= LIMIT
        r["accepted"] = accepted(r, baseline)
    test = {}
    for key in ("baseline", "envelope"):
        group = [r for r in sensitivity if r["id"].startswith(chosen[key]["id"]+"_")]
        test[key] = dict(count=len(group), optics=sum(r["optics"] for r in group),
                         accepted=sum(r["accepted"] for r in group),
                         worst=max(r["M"] for r in group),
                         outside=[r["id"] for r in group if not r["optics"]])
    report = dict(controls=[score(s, ref) for s in controls], inputs=hashes, reference_sha256=two.study.digest(REF),
                  model=ref["stages"]["first"]["model"], original_k1=ref["original_k1"],
                  limits=dict(bmag=LIMIT, ql=2., qt=1.), criteria=QUALITY, samples=len(rows),
                  ql_settings=counts, optics=sum(r["optics"] for r in rows),
                  accepted=[r["id"] for r in rows if r["accepted"]],
                  selected=chosen, step=STEP, sensitivity=test,
                  replayed=[s["name"] for s in two.read(root/"replay.json")],
                  details=[s for s in samples if s["name"] in {r["id"] for r in chosen.values()}])
    two.fb.save(root/"report.json", report)
    write_table(root/"samples.csv", rows)
    write_table(root/"sensitivity.csv", sensitivity)
    plot(root, rows, chosen, sensitivity)
    return report


def run(output, source, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v37_", dir=output.resolve()))
    print("Output", root, flush=True)
    base, ref, state, design, hashes = prepare(root, source)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        args = pool, base, root, design, state, ref
        ql = search_ql(*args)
        validate_samples(ql, ref)
        qt = refit(*args, ql)
        probes = probe(*args, ql[0])
        refined = refine(*args, ql[0], qt, probes)
        samples = ql+qt+probes+refined
        checks = validation(pool, base, root, design, ref, samples)
        controls = batch(pool, base, root, design, window_controls(state, ref), "controls")
    if two.fb.fingerprints(base) != hashes:
        raise ValueError("Frozen inputs changed")
    collect(root, ref, hashes, samples, checks, controls)
    return root


def window_controls(state, ref):
    """Bounded multistart minimax controls, independent of the envelope ranking."""
    original = strengths(ref["original_k1"], QL)
    seed = strengths(ref["stages"]["first"]["k1"], QL)
    linear = strengths(ref["stages"]["first"]["trials"][0]["k1"], QL)
    model = ql_model(state, ref)

    def cost(values):
        return bmag(model(values))

    rng = np.random.default_rng(37)
    for width in (1., 1.25, 1.40, 1.45, 1.50):
        lo, hi = window(original, width)
        candidates = []
        for start in (original, linear, np.clip(seed, lo, hi), *rng.uniform(lo, hi, (5, 6))):
            fit = minimize(lambda z: z[-1], np.r_[start, max(cost(start))], method="SLSQP",
                           bounds=[*zip(lo, hi), (1., None)],
                           constraints=dict(type="ineq", fun=lambda z: z[-1]-cost(z[:-1])),
                           options=dict(ftol=1e-10, maxiter=120))
            if fit.success:
                candidates.append(fit.x[:-1])
        best = min(candidates, key=lambda k: max(cost(k)))
        yield f"K{round(width*100)}", {**dict(zip(QL, map(float, best))),
                                      **ref["stages"]["second"]["k1"]}


def plot(root, rows, chosen, sensitivity):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11.8, 7.5), layout="constrained")
    (loss, peaks), (sizes, response) = fig.subplots(2, 2)
    colors = ("#485767", "#00846b", "#c05e23", "#3566b0")
    labels = ("V3.6 D", "Envelope", "Min. QL change", "Min. loss")
    for ax, title in ((loss, "A    QL adjustment and loss"), (peaks, "B    Downstream peak sizes"),
                      (sizes, "C    Peak change relative to D"), (response, "D    Single-magnet perturbations")):
        ax.set_title(title, weight="bold", color="#19354c", loc="left", pad=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
    valid = [r for r in rows if r["optics"]]
    for ax, x, y in ((loss, "ql_delta", "lost"), (peaks, "rf_y_mm", "tail_x_mm")):
        ax.scatter([r[x] for r in valid], [r[y] for r in valid], s=23, alpha=.55, color="#99afbf")
        for r, c, m, label in zip(chosen.values(), colors, "osD^", labels):
            ax.scatter(r[x], r[y], s=80, marker=m, color=c, label=label, edgecolor="white")
    loss.set(xlabel="Largest absolute QL change (m⁻²)", ylabel="Lost particles")
    loss.legend(loc="lower left", frameon=False, fontsize=8)
    peaks.set(xlabel="QL12 to QT01   /   peak Y RMS (mm)", ylabel="QT06 to ENY   /   peak X RMS (mm)")
    ref, candidate = chosen["baseline"], chosen["envelope"]
    peaks.axvline(ref["rf_y_mm"], color=colors[0], ls=":", lw=1)
    peaks.axhline(ref["tail_x_mm"], color=colors[0], ls=":", lw=1)
    for i, p in enumerate(("X", "Y")):
        fields = PEAKS[i::2]
        sizes.bar(np.arange(4)+.18*(2*i-1), [100*(candidate[k]/ref[k]-1) for k in fields],
                  width=.35, color=colors[i], label=p)
    sizes.set_xticks(range(4), ["QL", "Accelerator", "QT", "After QT06"])
    sizes.set_ylabel("Peak RMS change (%)")
    sizes.legend(frameon=False, loc="lower right")
    for i, point in enumerate((ref, candidate)):
        values = [r["M"] for r in sensitivity if r["id"].startswith(point["id"]+"_")]
        response.scatter(np.repeat(np.arange(12), 2)+np.tile([-.1, .1], 12), values,
                         s=23, color=colors[i], label=labels[i])
    response.axhline(LIMIT, color=colors[2], ls=":", lw=1.5, label="Limit")
    response.set_xticks(range(12), QL+QT, rotation=45)
    response.set_ylabel("Largest Bmag at the two exits")
    response.legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle("HALF   /   Envelope-constrained matching at QL12 and QT06", weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Existing V3.6 directory with frozen inputs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.jobs)
