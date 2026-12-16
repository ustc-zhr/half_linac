#!/usr/bin/env python3
"""Offline HALF full-line tracking and local linear optics comparisons."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.validate_twiss_transport import VM, isolated_model, prepare
from half_linac.src.apps.emit_measure.matching import Twiss, mismatch
from half_linac.src.shared.elegant_runtime import run_elegant_input
from half_linac.src.shared.machine_profile.model_backend import _load_sdds_columns, _WAKE_FIELDS

CASES = ("linear", "energy", "length", "spread", "charge", "radiation",
         "vm", "vm_zero", "vm_no_transverse", "vm_no_longitudinal")
COORDS = (1, 2, 3, 4, 6)
PAIRS = [(j, k) for j in COORDS for k in COORDS if j >= k]


def track(root):
    vm = VM / "halflinac.json"
    shutil.copyfile(vm, root / "vm.json")
    state = json.loads((root / "vm.json").read_text())
    beam = Path(state["control"]["sdds_beam"]["input"].strip('"'))
    shutil.copyfile(VM / "elegant" / beam, root / "beam.sdds")
    model = isolated_model(root)
    (root / "main.json").write_text(json.dumps(model.state, indent=2))
    files = ["vm.json", "main.json", "beam.sdds"]
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    (root / "sha256.json").write_text(json.dumps(hashes, indent=2))
    for case in CASES:
        directory = root / case
        directory.mkdir()
        print("Tracking", case, flush=True)
        prepare(model, directory, case, full_line=True,
                vm_state=state, beam_path=root / "beam.sdds")


def matrices(directory, model, snapshot, start, pc, downstream):
    """Accumulate first-order maps from a marker exit, preserving the tracked lattice."""
    state = deepcopy(snapshot)
    state["usedline"] = state["usedline"][start:]
    for element in state["lattice"].values():
        for field in _WAKE_FIELDS:
            element.pop(field, None)
    control = state["control"]
    for key in ("track", "bunched_beam", "sdds_beam"):
        control.pop(key, None)
    setup = control["run_setup"]
    for key in ("centroid", "sigma", "magnets", "bpm_centroid"):
        setup.pop(key, None)
    setup["p_central"] = str(pc)
    control["matrix_output"].update(full_matrix_only="0", individual_matrices="0", SDDS_output="%s.mat")
    if downstream:
        control["matrix_output"]["SDDS_output_order"] = "2"
    base = directory / f"map_{start}"
    path = base.with_suffix(".json")
    path.write_text(json.dumps(state, indent=2))
    model.backend._new_parser().json_to_lte_ele(base.with_suffix(".lte"), base.with_suffix(".ele"),
                                               path, include_track=False)
    run_elegant_input(base.name + ".ele", base.name + ".log", workdir=directory)
    keys = [f"R{i}{j}" for i in range(1, 5) for j in range(1, 7)]
    terms = [f"T{i}{j}{k}" for i in range(1, 5) for j, k in PAIRS] if downstream else []
    table = _load_sdds_columns(base.with_suffix(".mat"), ["ElementName", "s", *keys, *terms])
    if list(table["ElementName"][1:]) != state["usedline"]:
        raise ValueError(f"Map rows differ from tracked lattice at {base}")
    linear = np.stack([table[k] for k in keys], axis=1).reshape(-1, 4, 6)
    quadratic = None
    if downstream:
        quadratic = np.stack([table[k] for k in terms], axis=1).reshape(-1, 4, len(PAIRS))
    return np.asarray(table["s"]), linear, quadratic


def second_order(particles, pc, maps, quadratic):
    """Transport the QT01 sample through a static line without a Gaussian assumption."""
    z = {i: np.asarray(particles[k]) for i, k in enumerate(("x", "xp", "y", "yp"), 1)}
    z[6] = np.asarray(particles["p"]) / pc - 1
    features = [z[j] for j in COORDS] + [z[j]*z[k] for j, k in PAIRS]
    moments = np.cov(features, bias=True)
    coeff = np.concatenate([maps[:, :, np.array(COORDS)-1], quadratic], axis=2)
    full = coeff @ moments @ coeff.transpose(0, 2, 1)
    # Keep only T_i66 in addition to the linear map to isolate quadratic dispersion.
    coeff[:, :, len(COORDS):-1] = 0
    return full, coeff @ moments @ coeff.transpose(0, 2, 1)


def covariance(sig, plane, i):
    """Local joint covariance in (u, u', delta), using centered sigma output."""
    a, b = ("1", "2") if plane == "x" else ("3", "4")
    cross = sig["s"+a+b][i]
    d, dp = sig["s"+a+"6"][i], sig["s"+b+"6"][i]
    return np.array([[sig["S"+plane][i]**2, cross, d],
                     [cross, sig["S"+plane+"p"][i]**2, dp],
                     [d, dp, sig["Sdelta"][i]**2]])


def corrected(joint):
    # Do not fit a slope to numerical momentum noise in the cold reference.
    if joint[2, 2] <= 1e-14:
        return joint[:2, :2]
    return joint[:2, :2] - np.outer(joint[:2, 2], joint[:2, 2]) / joint[2, 2]


def twiss(cov):
    emit = np.sqrt(np.linalg.det(cov))
    return Twiss(cov[0, 0] / emit, -cov[0, 1] / emit, emit)


def compare(source, target, block, pc, with_delta=False):
    predicted = twiss(block[:, :2] @ source[:2, :2] @ block[:, :2].T)
    clean = twiss(block[:, :2] @ corrected(source) @ block[:, :2].T)
    proj, corr = twiss(target[:2, :2]), twiss(corrected(target))
    result = {}
    for label, value in (("linear", predicted), ("projected", proj),
                         ("linear_corrected", clean), ("corrected", corr)):
        result[label+"_beta_m"] = value.beta
        result[label+"_alpha"] = value.alpha
        result[label+"_emit_n_m"] = value.emittance * pc
        result[label+"_rms_m"] = np.sqrt(value.beta * value.emittance)
    result.update(bmag=mismatch(predicted, proj)-1, fixed_bmag=mismatch(predicted, corr)-1,
                  corrected_bmag=mismatch(clean, corr)-1,
                  rms_error=result["linear_rms_m"]/result["projected_rms_m"]-1)
    if with_delta:
        cov = block @ source @ block.T
        result.update(delta_bmag=mismatch(twiss(cov), proj)-1,
                      delta_rms_m=np.sqrt(cov[0, 0]), delta_rms_error=np.sqrt(cov[0, 0]/target[0, 0])-1)
    return result


def retained_cov(particles, end_ids, plane, pc):
    ids = particles["particleID"]
    keep = np.isin(ids, end_ids)
    if keep.sum() != len(end_ids) or len(np.unique(end_ids)) != len(end_ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Particle IDs cannot be matched uniquely")
    return np.cov([np.asarray(particles[k])[keep] / (pc if k == "p" else 1)
                   for k in (plane, plane+"p", "p")], bias=True)


def analyse(directory):
    state = json.loads((directory / "check.json").read_text())
    model = isolated_model(directory)
    sig = _load_sdds_columns(directory / "check.sig", (
        "s", "ElementName", "Sx", "Sxp", "Sy", "Syp", "Sdelta", "s12", "s34", "s16", "s26", "s36", "s46",
        "enx", "eny", "ecnx", "ecny", "betaxBeam", "betayBeam", "alphaxBeam", "alphayBeam"))
    cen = _load_sdds_columns(directory / "check.cen", ("ElementName", "s", "Particles", "pCentral"))
    names = list(sig["ElementName"])
    if names != list(cen["ElementName"]) or names[1:] != state["usedline"]:
        raise ValueError("Sigma, centroid and input sequence must agree")
    np.testing.assert_allclose(sig["s"], cen["s"])
    counts, pc = cen["Particles"], cen["pCentral"]
    for anchor in ("_BEG_", "CHECK_QL07", "CHECK_QT01"):
        start = names.index(anchor)
        local = anchor == "CHECK_QT01"
        distances, maps, quadratic = matrices(directory, model, state, start, pc[start], local)
        np.testing.assert_allclose(distances, np.asarray(sig["s"][start:])-sig["s"][start], atol=1e-8)
        if local:
            # The 3-variable prediction is only valid on the uncoupled downstream section.
            np.testing.assert_allclose(maps[:, :, 4], 0, atol=1e-12)
            np.testing.assert_allclose(maps[:, 0:2, 2:4], 0, atol=1e-12)
            np.testing.assert_allclose(maps[:, 2:4, 0:2], 0, atol=1e-12)
            if any(state["lattice"][n]["TYPE"].upper().startswith("RF") for n in names[start+1:]):
                raise ValueError("Downstream comparison requires a static line")
        retained = {}
        if start:
            end = "PRF10" if local else "QT01"
            particles = _load_sdds_columns(directory / (anchor[6:]+".out"), ("x", "xp", "y", "yp", "p", "particleID"))
            if len(particles["p"]) != counts[start]:
                raise ValueError("WATCH counts disagree with centroid output")
            if local:
                full, dispersion = second_order(particles, pc[start], maps, quadratic)
            if "CHECK_"+end in names:
                ids = _load_sdds_columns(directory / (end+".out"), ("particleID",))["particleID"]
                if len(ids) != counts[names.index("CHECK_"+end)]:
                    raise ValueError("WATCH counts disagree with centroid output")
                retained = {p: retained_cov(particles, ids, p, pc[start]) for p in "xy"}
        for p, j in (("x", 0), ("y", 2)):
            source = covariance(sig, p, start)
            for i in range(start, len(names)):
                block = maps[i-start, j:j+2][:, [j, j+1, 5]]
                target = covariance(sig, p, i)
                metrics = compare(source, target, block, pc[i], local)
                if local:
                    cov = full[i-start, j:j+2, j:j+2]
                    metrics.update(t66_rms_m=np.sqrt(dispersion[i-start, j, j]),
                                   second_rms_m=np.sqrt(cov[0, 0]),
                                   second_rms_error=np.sqrt(cov[0, 0]/target[0, 0])-1,
                                   second_bmag=mismatch(twiss(cov), twiss(target[:2, :2]))-1)
                if retained and names[i] == "CHECK_"+end:
                    subset = compare(retained[p], target, block, pc[i])
                    metrics.update(retained_bmag=subset["bmag"], retained_corrected_bmag=subset["corrected_bmag"])
                if anchor == "_BEG_" and names[i].startswith("CHECK_"):
                    np.testing.assert_allclose(metrics["projected_emit_n_m"], sig["en"+p][i], rtol=1e-5)
                    if sig["Sdelta"][i] > 1e-7:
                        np.testing.assert_allclose(
                            [metrics["corrected_beta_m"], metrics["corrected_alpha"], metrics["corrected_emit_n_m"]],
                            [sig[k][i] for k in ("beta"+p+"Beam", "alpha"+p+"Beam", "ecn"+p)],
                            rtol=2e-4, atol=1e-14)
                yield dict(case=directory.name, anchor=anchor.removeprefix("CHECK_"), plane=p,
                           row=i, element=names[i], s_m=sig["s"][i], particles=counts[i],
                           transmission=counts[i]/counts[start], p_central=pc[i], sigma_dp=sig["Sdelta"][i],
                           **metrics)


def plot_profiles(root, rows):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 7), layout="constrained")
    axes = fig.subplots(2)
    panels = [
        ("QL07", "CHECK_QT01", "VM   /   QL07 to QT01, horizontal",
         [("vm", "bmag", "VM projected"), ("vm", "corrected_bmag", "VM corrected"),
          ("vm_no_transverse", "bmag", "Transverse wakes off")]),
        ("QT01", "WSEP1", "ALL_MAIN   /   QT01 to WSEP1, horizontal, 550 pC",
         [("charge", "bmag", "2D projected"), ("charge", "delta_bmag", "Linear with dispersion"),
          ("charge", "second_bmag", "Second order")]),
    ]
    for ax, (anchor, stop, title, curves) in zip(axes, panels):
        for (case, metric, label), color in zip(curves, ("#ac4520", "#265daa", "#00816d")):
            series = [r for r in rows if r["case"] == case and r["anchor"] == anchor and r["plane"] == "x"]
            limit = next(i for i, r in enumerate(series) if r["element"] == stop)
            series = series[:limit+1]
            ax.semilogy([r["s_m"] for r in series], [max(r[metric], 1e-7) for r in series],
                        label=label, color=color, linewidth=1.8)
        for r in series:
            if r["element"] in ("CHECK_PRF10", "BH04", "CE02", "CE05"):
                ax.axvline(r["s_m"], color="#8394a3", linestyle=":", linewidth=1)
                ax.text(r["s_m"]+1, 2e-7, r["element"].removeprefix("CHECK_"), color="#425061", fontsize=9)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
        ax.set(xlabel="s (m)", ylabel="Bmag − 1", xlim=(series[0]["s_m"], series[-1]["s_m"]))
        ax.grid(axis="y", color="#dde2ea")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=3, fontsize=9, frameon=False)
    fig.savefig(root / "half_twiss_profiles.png", dpi=150)


def report(root):
    rows = []
    for case in CASES:
        print("Comparing", case, flush=True)
        rows.extend(analyse(root / case))
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (root / "profiles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    focus = [r for r in rows if (r["anchor"], r["element"]) in
             (("QL07", "CHECK_QT01"), ("QT01", "CHECK_PRF10"), ("_BEG_", "WSEP1"), ("_BEG_", "ENY"),
              ("QT01", "WSEP1"), ("QT01", "ENY"))]
    (root / "summary.json").write_text(json.dumps(focus, indent=2, allow_nan=False, default=float))
    if any(r["bmag"] > 1e-4 for r in focus if r["case"] == "linear"):
        raise ValueError("Linear reference mismatch")
    plot_profiles(root, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="optics_", dir=args.output.resolve()))
    print(root, flush=True)
    track(root)
    report(root)
