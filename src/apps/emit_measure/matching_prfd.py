"""HALF VM-only QT06 matching from QDU01/QDU02 scans of the PRFD image."""
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from half_linac.src.shared.beam_diagnostics.image_fit import fit_beam_image
from half_linac.src.shared.elegant_backend.parser import _load_watch_image_from_sdds
from half_linac.src.shared.machine_profile import build_model_backend, resolve_element_image_geometry
from half_linac.src.shared.machine_profile.model_backend import _load_sdds_columns
from . import twiss_particle_tracking as particles
from .matching import TwissTarget, mismatch
from .matching_model import ElegantMatchingModel

QT = tuple(f"QT{i:02}" for i in range(1, 7))
QDU = ("QDU01", "QDU02")
CAL = json.loads((Path(__file__).parent/"configs/matching_prfd.json").read_text())


def snapshot(context):
    if context.machine.id != "half" or context.control_backend.name != "vm":
        raise ValueError("PRFD matching requires the HALF VM backend")
    run = particles.read_observation(context)
    state = run["input_state"]
    values = {n: float(state["lattice"][n]["K1"]) for n in QT+QDU}
    if not all(map(math.isfinite, values.values())):
        raise ValueError("Invalid VM K1 snapshot")
    return run, values


def estimate(widths, target):
    """Decode V1.1 residuals in their original basis before scoring custom targets."""
    widths = np.asarray(widths, dtype=float)
    if widths.shape != (3, 2) or not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError("Expected three complete PRFD width pairs")
    residual = np.log(widths.ravel()) @ CAL["weights"] + CAL["offset"]
    planes = {}
    for p, (u, v) in zip("xy", residual.reshape(2, 2)):
        ref = CAL["reference"][p]
        twiss = TwissTarget(float(ref["beta"]*(1+u)), float(ref["alpha"]*(1+u)+v))
        planes[p] = dict(**asdict(twiss), bmag=max(1., mismatch(twiss, target[p])))
    return planes


class DumpVM:
    """A private Elegant workspace. No PV, IOC or shared lattice writes."""
    def __init__(self, context, folder, version, cancelled):
        run, self.original = snapshot(context)
        if run["input_version"] != version:
            raise ValueError("VM inputs changed. Reload the VM snapshot.")
        self.folder, self.cancelled = folder, cancelled
        model = ElegantMatchingModel(build_model_backend(context, line_name="ALL_DUMP"))
        state = self.state = deepcopy(run["input_state"])
        start, end = model.names.index("QT01"), model.names.index("QT06")+1
        if (state["usedline"][:end] != model.names[:end] or model.names[-1] != "PRFD"
                or [q for q in model.names[start:] if model.elements[q]["TYPE"] == "QUAD"] != list(QT+QDU)):
            raise ValueError("VM and ALL_DUMP must share the same route through QT06")
        # V1.1 used the native pixel grid, not the downsampled IOC image.
        self.geometry = resolve_element_image_geometry(context, "PRFD", "real")
        if model.fingerprint != CAL["dump_model"] or self.geometry.pixel_width_mm != CAL["pitch_mm"]:
            raise ValueError("PRFD calibration and dump model or camera geometry differ")
        state["usedline"] = model.names.copy()
        lattice = state["lattice"]
        self.inputs = particles.freeze_vm_inputs(context, run, state, folder)
        self.inputs["dump_model"] = model.fingerprint
        self.inputs["calibration"] = CAL["source"]
        # Restart every scan from identical VM particles at QT01 entrance.
        lattice["QT_SOURCE"] = dict(NAME="QT_SOURCE", TYPE="WATCH", MODE="coord", FILENAME="source.out")
        state["usedline"] = model.names[:start]+["QT_SOURCE"]
        self.section = SimpleNamespace(backend=model.backend, names=state["usedline"])
        cen, _ = particles.run_particle_tracking(self.section, state, folder, cancelled)
        self.count = int(cen["Particles"][-1])
        if not self.count:
            raise ValueError("No particles reached QT01")
        self.inputs["qt01_particles"] = self.count
        charge = _load_sdds_columns(folder/"tracking.cen", ["Charge"])["Charge"][-1]
        lattice["C"]["TOTAL"] = str(charge)
        control = state["control"]
        control["sdds_beam"]["input"] = '"source.out"'
        control["run_setup"]["p_central"] = str(cen["pCentral"][-1])
        self.line = ["C"]+model.names[start:]
        self.end = self.line.index("QT06")+1
        lattice["PRFD"].update(DISABLE="0", FILENAME="PRFD.out", MODE="coord")

    def settings(self):
        return {n: float(self.state["lattice"][n]["K1"]) for n in self.original}

    def set_k1(self, changes):
        for name, value in changes.items():
            if name not in self.original or not math.isfinite(value):
                raise ValueError("Invalid VM quadrupole setting")
            self.state["lattice"][name]["K1"] = str(value)

    def track(self, line):
        self.section.names = self.state["usedline"] = line
        cen, sigma = particles.run_particle_tracking(self.section, self.state, self.folder, self.cancelled)
        if cen["Particles"][1] != self.count:
            raise ValueError("VM entrance particle count changed")
        return cen, sigma

    def check(self, changes, target):
        self.set_k1(changes)
        cen, sigma = self.track(self.line[:self.end])
        metrics = dict(lost=self.count-int(cen["Particles"][-1]))
        for p, j in (("x", 0), ("y", 2)):
            row = particles._moments(sigma[-1, j:j+2, j:j+2], cen["pCentral"][-1])
            peak = float(np.sqrt(sigma[1:, j, j].max())*1000)
            if row["beta"] is None or not math.isfinite(peak) or peak <= 0:
                raise ValueError("Invalid QT06 particle covariance")
            row.update(peak_mm=peak, bmag=mismatch(TwissTarget(row["beta"], row["alpha"]), target[p]))
            metrics[p] = row
        return metrics

    def scan(self):
        geometry = self.geometry
        x, y = np.array(geometry.shape)*geometry.pixel_width_mm/2
        widths = []
        try:
            for a, b in CAL["optics"]:
                self.set_k1(dict(zip(QDU, (a, b))))
                watch = self.folder/"PRFD.out"
                watch.unlink(missing_ok=True)
                cen, _ = self.track(self.line)
                raw = _load_watch_image_from_sdds(watch, pixel_shape=geometry.shape,
                                                  pixel_width_mm=geometry.pixel_width_mm)
                if cen["Particles"][-1] != self.count or raw.sum() != self.count:
                    raise ValueError("PRFD particle loss or clipped image")
                fit = fit_beam_image(raw.reshape(geometry.shape[::-1]), extent=(-x, x, -y, y),
                                     method="RMS moments")
                if not fit.valid:
                    raise ValueError("Invalid PRFD image")
                widths.append([float(fit.sigx_mm), float(fit.sigy_mm)])
        finally:
            self.set_k1({q: self.original[q] for q in QDU})
        return widths

    def restore(self):
        self.set_k1(self.original)
        if self.settings() != self.original:
            raise RuntimeError("Could not restore the VM copy")

    def replay(self, report, *, best):
        """Apply to the private VM only and verify by a new tracking run."""
        self.restore()
        try:
            if best and report["outcome"] not in ("improved", "target_met"):
                raise ValueError("No verified improvement")
            row = report["history"][report["selected"] if best else 0]
            target = {p: TwissTarget(**t) for p, t in report["target"].items()}
            actual = self.check(row["k1"], target)
            if actual != row["tracking"] or self.settings() != {**self.original, **row["k1"]}:
                raise ValueError("VM replay differs from the recorded setting")
        except Exception:
            self.restore()
            raise


def worst(planes):
    return max(planes[p]["bmag"] for p in "xy")


def optimize(vm, target, magnets, options, tolerance, envelope, progress=lambda _: None, checkpoint=lambda: None):
    """Use image feedback only for BO. Tracking gates trials and audits the frozen winner."""
    from .algorithms import emittance_bo, matching_blackbox as bb

    if not magnets or not set(magnets) <= set(QT) or set(target) != set("xy"):
        raise ValueError("Select QT01–QT06 magnets and dual-plane QT06 exit targets")
    if not math.isfinite(tolerance) or tolerance <= 0 or options.method != "BO":
        raise ValueError("PRFD requires BO and a positive Bmag tolerance")
    names = tuple(magnets)
    start = np.array([vm.original[n] for n in names])
    lo, hi = np.array([magnets[n].bounds(vm.original[n]) for n in names]).T
    low, high = np.maximum(lo, start-options.radius), np.minimum(hi, start+options.radius)
    rows, blocked, limits = [], [], None

    def settings(values):
        return dict(zip(names, map(float, values), strict=True))

    def capture(point, metrics):
        checkpoint()
        widths = vm.scan()
        measured = estimate(widths, target)
        row = dict(k1=settings(point), widths_mm=widths, measured=measured, tracking=metrics,
                   score=worst(measured), index=len(rows))
        rows.append(row)
        progress(row)
        return math.log(row["score"])

    def prepare(values):
        nonlocal approved
        if len(rows) >= options.budget or not np.all((values >= low) & (values <= high)):
            raise ValueError("BO exceeded VM search limits")
        for _ in range(9):
            checkpoint()
            metrics = vm.check(settings(values), target)
            failed = bb.assess(metrics, limits)[1]
            if not failed:
                approved = (settings(values), metrics)
                return values
            blocked.append(dict(k1=settings(values), failed=failed))
            values = (np.asarray(values)+start)/2
        raise ValueError("No feasible trial within eight halvings. Check the envelope limits.")

    approved = None

    def evaluate(values):
        point, metrics = approved
        if point != settings(values):
            raise ValueError("Trial differs from the checked VM setting")
        return capture(values, metrics)

    try:
        checkpoint()
        baseline = vm.check(settings(start), target)
        limits = bb.quality_limits(baseline, envelope, options.margin)
        if baseline["lost"] or bb.assess(baseline, limits)[1]:
            raise ValueError("VM baseline has losses or exceeds the absolute envelope")
        initial = capture(start, baseline)
        emittance_bo.optimize_currents(evaluate, low, high, start, options.budget-1,
                                       initial_samples=min(7, options.budget), exploration=.0001,
                                       random_seed=options.seed, seed_observations=[(start, initial, ())],
                                       prepare_point=prepare)
        winner = min(rows[1:], key=lambda r: r["score"])
        checkpoint()
        audit = vm.check(winner["k1"], target)
        if audit != winner["tracking"]:
            raise ValueError("VM candidate changed before confirmation")
        repeats = []
        for i in range(2):
            checkpoint()
            progress(dict(review=i+1, selected=winner["index"]))
            repeats.append(vm.scan())
        pooled = estimate(np.exp(np.log(repeats).mean(axis=0)), target)
        checkpoint()
        improved = (winner["score"] < rows[0]["score"] and worst(pooled) < rows[0]["score"]
                    and worst(audit) < worst(baseline))
        met = max(worst(pooled), worst(audit)) <= 1+tolerance
        outcome = "hold" if not improved else "target_met" if met else "improved"
        report = dict(schema="matching_prfd_vm_v1", inputs=vm.inputs, original=vm.original, optics=CAL["optics"],
                      target={p: asdict(t) for p, t in target.items()}, tolerance=tolerance, options=asdict(options),
                      bounds={n: [float(a), float(b)] for n, a, b in zip(names, low, high)},
                      limits=limits, history=rows, blocked=blocked, selected=winner["index"],
                      repeats_mm=repeats, pooled=pooled, outcome=outcome, frames=3*(len(rows)+2))
    finally:
        vm.restore()
    report["restored"] = vm.settings()
    return report
