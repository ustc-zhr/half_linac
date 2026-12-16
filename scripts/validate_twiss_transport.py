#!/usr/bin/env python3
"""Independent HALF particle checks. No EPICS or running VM required."""
import argparse
from copy import deepcopy
from pathlib import Path
import json
import math
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_emittance_matching import isolated_model
from half_linac.src.apps.emit_measure.matching import Twiss, mismatch, propagate
from half_linac.src.apps.emit_measure.matching_model import MASS_MEV
from half_linac.src.shared.beam_matrix import reconstruct_beam_matrix
from half_linac.src.shared.elegant_runtime import run_elegant_input
from half_linac.src.shared.machine_profile.model_backend import _load_sdds_columns

VM = ROOT / "src/virtual_machine/half_elegant"
# First station is the independent reference. Fit three sizes, hold out the last.
STATIONS = ("QL07", "QL09", "QL10", "QL12", "PRF03", "QT01", "QT02", "PRF06", "PRF07", "PRF09", "PRF10")


def prepare(model, directory, case, *, full_line=False, vm_state=None, beam_path=None):
    state = deepcopy(model.state)
    is_vm = case.startswith("vm")
    if is_vm:
        vm = deepcopy(vm_state) if vm_state is not None else json.loads((VM / "halflinac.json").read_text())
        if vm["usedline"][:model.names.index("PRF09")+1] != model.names[:model.names.index("PRF09")+1]:
            raise ValueError("VM input does not cover the validation section")
        state = vm
    control, lattice = state["control"], state["lattice"]
    control["run_setup"]["sigma"] = "%s.sig"
    if full_line:
        control["run_setup"]["centroid"] = "%s.cen"
    if not is_vm:
        control["bunched_beam"] = {
            "n_particles_per_bunch": "20000", "emit_nx": "1e-7", "emit_ny": "1e-7",
            "sigma_dp": "0.002" if case in ("energy", "spread", "charge") else "0",
            "sigma_s": "0.0005" if case in ("length", "spread", "charge") else "0",
            **{key: control["twiss_output"][key] for key in ("beta_x", "alpha_x", "beta_y", "alpha_y")}}
        lattice["C"]["TOTAL"] = "5.5e-10" if case == "charge" else "0"
    elif "sdds_beam" in control:
        beam = Path(control["sdds_beam"]["input"].strip('"'))
        shutil.copyfile(beam_path or VM / "elegant" / beam, directory / "input.sdds")
        control["sdds_beam"]["input"] = '"input.sdds"'
    if case == "vm_zero":
        lattice["C"]["TOTAL"] = "0"
    for element in lattice.values():
        if not is_vm and case != "radiation" and element["TYPE"].upper() == "CSRCSBEND":
            element.update(ISR="0", SYNCH_RAD="0", CSR="0")
        if element["TYPE"].upper() == "RFCW":
            if case == "vm_no_transverse":
                element.pop("TRWAKEFILE", None)
                element.pop("WXCOLUMN", None)
                element.pop("WYCOLUMN", None)
            if case == "vm_no_longitudinal":
                element.pop("ZWAKEFILE", None)
                element.pop("WZCOLUMN", None)
        if element["TYPE"].upper() == "WATCH":
            element["DISABLE"] = "1"
        for key in ("TRWAKEFILE", "ZWAKEFILE", "WAKEFILE"):
            if key in element:
                element[key] = str((VM / "elegant" / element[key]).resolve())
    used = []
    for n in state["usedline"]:
        if n in STATIONS:
            marker = "CHECK_" + n
            lattice[marker] = dict(NAME=marker, TYPE="WATCH", MODE="coord", FILENAME=n+".out")
            used.append(marker)
        used.append(n)
        if not full_line and n == ("PRF09" if is_vm else "PRF10"):
            break
    state["usedline"] = used
    path = directory / "check.json"
    path.write_text(json.dumps(state, indent=2))
    model.backend._new_parser().json_to_lte_ele(directory/"check.lte", directory/"check.ele", path)
    run_elegant_input("check.ele", "check.log", workdir=directory)
    return state


def run_case(root, case):
    directory = root / case
    directory.mkdir()
    model = isolated_model(directory)
    state = prepare(model, directory, case)
    columns = _load_sdds_columns(directory/"check.sig", ("ElementName", "Sx", "Sy", "s12", "s34",
                                "ex", "ey", "betaxBeam", "betayBeam", "alphaxBeam", "alphayBeam"))
    centers = _load_sdds_columns(directory/"check.cen", ("ElementName", "pCentral")) if case == "vm" else None
    names = list(columns["ElementName"])
    truth, sizes, particles = {}, {}, {}
    report = dict(case=case, seed=state["control"]["run_setup"].get("random_number_seed"),
                  samples={}, transport={}, measurement={})
    for n in STATIONS:
        if "CHECK_"+n not in names:
            continue
        i = names.index("CHECK_"+n)
        data = _load_sdds_columns(directory/(n+".out"), ("x", "xp", "y", "yp", "p", "particleID"))
        particles[n] = data
        truth[n], sizes[n] = {}, {}
        report["samples"][n] = len(data["p"])
        for p, cross in (("x", "s12"), ("y", "s34")):
            x, xp, pc = (np.asarray(data[k], dtype=float) for k in (p, p+"p", "p"))
            cov = np.cov([x, xp], bias=True)
            emit = math.sqrt(np.linalg.det(cov))
            truth[n][p] = Twiss(cov[0, 0]/emit, -cov[0, 1]/emit, emit)
            sizes[n][p] = float(x.std())
            np.testing.assert_allclose([columns["S"+p][i], columns[cross][i], columns["e"+p][i]],
                                       [x.std(), cov[0, 1], emit], rtol=2e-5, atol=1e-16)
            if pc.std()/pc.mean() > 1e-7:
                joint = np.cov([x, xp, pc], bias=True)
                corrected = cov - np.outer(joint[:2, 2], joint[:2, 2])/joint[2, 2]
                ec = math.sqrt(np.linalg.det(corrected))
                np.testing.assert_allclose([columns["beta"+p+"Beam"][i], columns["alpha"+p+"Beam"][i]],
                                           [corrected[0, 0]/ec, -corrected[0, 1]/ec], rtol=2e-4, atol=1e-5)
    overrides = {n: {"K1": float(e["K1"])} for n,e in state["lattice"].items() if "K1" in e}
    for start, ends in (("QL07", ("QL09", "QL10", "PRF03", "QL12", "QT01")),
                        ("QT01", ("QT02", "PRF06", "PRF07", "PRF09", "PRF10"))):
        pc = float(state["control"]["run_setup"]["p_central"])
        energy = MASS_MEV * (math.hypot(pc, 1)-1)
        if centers is not None:
            idx = list(centers["ElementName"]).index("CHECK_"+start)
            energy = MASS_MEV * (math.hypot(centers["pCentral"][idx], 1)-1)
        else:
            energy = model._energy_indices(energy, 0, model.names.index(start), {})
        model.backend.energy_mev = energy
        maps = {n: model.backend.get_map(start, n, seq="ent2ent", twiss_only=True, lattice_overrides=overrides)
                for n in ends if n in truth}
        for p, j in (("x", 0), ("y", 2)):
            initial = truth[start][p]
            for n, matrix in maps.items():
                block = matrix[j:j+2, j:j+2]
                predicted = propagate(initial, block)
                # Recompute the input covariance of just the particles present at the destination.
                surviving = np.isin(particles[start]["particleID"], particles[n]["particleID"])
                if surviving.sum() != len(particles[n]["particleID"]):
                    raise ValueError("Cannot uniquely align retained particles")
                values = [np.asarray(particles[start][k])[surviving] for k in (p, p+"p")]
                cov = np.cov(values, bias=True)
                emit = math.sqrt(np.linalg.det(cov))
                retained = propagate(Twiss(cov[0, 0]/emit, -cov[0, 1]/emit, emit), block)
                report["transport"][f"{start}-{n}-{p}"] = dict(
                    bmag_minus_one=mismatch(predicted, truth[n][p])-1,
                    retained_bmag_minus_one=mismatch(retained, truth[n][p])-1,
                    transmission=float(surviving.mean()),
                    rms_relative=math.sqrt(predicted.beta*predicted.emittance)/sizes[n][p]-1)
            fit = reconstruct_beam_matrix([maps[n][j, j:j+2] for n in ends[:3]],
                                          [sizes[n][p] for n in ends[:3]])
            entry = dict(status=fit.status, condition=fit.condition_number)
            if fit.valid:
                measured = Twiss(fit.beta_m, fit.alpha, fit.geometric_emittance_m_rad)
                pred = propagate(measured, maps[ends[3]][j:j+2, j:j+2])
                entry.update(bmag_minus_one=mismatch(measured, initial)-1, holdout=ends[3],
                             rms_relative=math.sqrt(pred.beta*pred.emittance)/sizes[ends[3]][p]-1)
            report["measurement"][start+"-"+p] = entry
    biased = Twiss(initial.beta * 1.5, initial.alpha, initial.emittance)
    matrix = maps["PRF09"][2:4, 2:4]
    closed = propagate(propagate(biased, matrix), np.linalg.inv(matrix))
    report["biased"] = dict(closure=mismatch(biased, closed)-1, independent=mismatch(biased, initial)-1)
    (directory/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    assert report["biased"]["closure"] < 1e-9 and report["biased"]["independent"] > .01
    if case == "linear":
        assert all(v["bmag_minus_one"] < 1e-4 for v in report["transport"].values()), report
        assert all(v.get("bmag_minus_one", 1) < 1e-4 for v in report["measurement"].values()), report
    print(case, directory/"report.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    cases = ("linear", "radiation", "spread", "charge", "vm")
    parser.add_argument("--case", choices=cases)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="twiss_", dir=args.output.resolve()))
    print(root, flush=True)
    for case in ([args.case] if args.case else cases):
        run_case(root, case)
