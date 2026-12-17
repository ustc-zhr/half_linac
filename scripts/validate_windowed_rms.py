#!/usr/bin/env python3
"""Compare PRF widths and fitted Twiss on identical archived frames. No PV access."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate_half_matching_loop import (
    SCREEN, fit_scan, isolated_model, load_app_context, resolve_element_image_geometry, truth,
)
from half_linac.src.shared.beam_diagnostics import ImageROI, analyze_beam_image, assess_projection_quality
from half_linac.src.shared.beam_diagnostics.image_fit import WINDOWED_RMS
from half_linac.src.apps.emit_measure.matching import Twiss, mismatch

METHODS = ("Gaussian fit", "RMS moments", *WINDOWED_RMS)


def widths(rows, image, extent, roi):
    for method in METHODS:
        _, fit = analyze_beam_image(image, extent=extent, roi=roi, method=method)
        for plane, row in rows.items():
            projection = fit.x_projection if plane == "x" else fit.y_projection
            row[method] = projection.sigma_abs
            row[method+"_quality"] = assess_projection_quality(projection)


def compare(rows, energy, reference=None):
    # Keep the same frames for every method. Individual quality flags are
    # retained for inspection even when replaying a fixed-grid measurement.
    selected = [r for r in rows if all(r[m] is not None for m in METHODS)]
    methods = list(METHODS)
    if reference:
        methods.append("particle")

    def solve(data, method):
        result = fit_scan(data, method, energy)
        used = [r for r in data if method == "particle" or r[method+"_quality"]["usable"]]
        result["used"] = len(used)
        if used:
            result["median_mm"] = float(np.median([r[method] for r in used]))
        if result["status"] == "valid":
            result["epsilon_mm_mrad"] = float(np.sqrt(result["determinant"]))
            if reference:
                value = Twiss(result["beta"], result["alpha"], result["epsilon_mm_mrad"]*1e-6)
                result["bmag"] = mismatch(value, reference)
        return result

    summary = {}
    for method in methods:
        data = [dict(r, **{method+"_quality": {"usable": True}}) for r in selected]
        summary[method] = solve(data, method)
    screened = {method: solve(rows, method) for method in methods}
    return dict(total=len(rows), common=len(selected), fits=summary, quality_fits=screened)


def replay_scan(model, directory):
    meta = json.loads((directory/"metadata.json").read_text())
    if meta["machine_id"] != "half" or not (np.isfinite(meta["energy_mev"]) and meta["energy_mev"] > 0):
        raise ValueError("Expected a HALF scan with a positive beam energy")
    if meta["background_status"] != "Off" or meta.get("fit_vmin") is not None:
        raise ValueError("Replay expects raw frames without an applied background or threshold")
    geo = meta["image_geometry"]
    roi = ImageROI(**meta["roi"]) if meta["roi_enabled"] else None
    snapshot = {f["element_id"]: {"K1": f["value"]} for f in meta["model_snapshot"]["fields"]
                if f["field_name"] == "K1"}
    index = directory/meta["raw_frame_index"]
    records = [json.loads(line) for line in index.read_text().splitlines()]
    rows = {p: [] for p in "xy"}
    maps = {}
    for record in records:
        if record.get("sample_error"):
            continue
        k = record["k1"]
        if k not in maps:
            maps[k] = model.backend.get_map(meta["quad"], meta["flag"], k1=k, lattice_overrides=snapshot,
                                            seq="ent2exit", twiss_only=True)
        with np.load(index.parent/record["file"]) as frame:
            image = frame["raw"].reshape(geo["shape"][::-1])
        if geo["flip_y"]:
            image = np.flipud(image)
        pair = {}
        for p, i in (("x", 0), ("y", 2)):
            a, b = maps[k][i, i:i+2]
            pair[p] = dict(k1=k, sample=record["sample"], design=[a*a, 2*a*b, b*b])
            rows[p].append(pair[p])
        widths(pair, image, geo["extent_mm"], roi)
    return {p: dict(compare(rows[p], meta["energy_mev"]), rows=rows[p]) for p in "xy"}


def replay_simulation(model, step):
    context = load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geo = resolve_element_image_geometry(context, SCREEN, "vm")
    x, y = np.asarray(geo.shape)*geo.pixel_width_mm/2
    parser = model.backend._new_parser()
    output = {}
    for p in "xy":
        base = step/p
        meta = json.loads((base/"metadata.json").read_text())
        rows = []
        for i, original in enumerate(json.loads((base/"sizes.json").read_text())):
            raw = parser.load_watch_image(base/str(i)/(SCREEN+".out"), pixel_shape=geo.shape,
                                          pixel_width_mm=geo.pixel_width_mm)
            row = {k: original[k] for k in ("k1", "design", "particle", "retained")}
            widths({p: row}, raw.reshape(geo.shape[::-1]), (-x, x, -y, y), None)
            rows.append(row)
        reference = truth(base, "INPUT")[p]
        output[p] = dict(compare(rows, meta["energy_mev"], reference), truth=vars(reference), rows=rows)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-dir", type=Path, help="HALF quad scan with frames/index.jsonl")
    parser.add_argument("--simulation", type=Path, action="append", help="validate_half_matching_loop step directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.scan_dir or args.simulation):
        parser.error("Supply --scan-dir or --simulation")
    with tempfile.TemporaryDirectory(prefix="windowed_rms_") as tmp:
        model = isolated_model(tmp)
        report = {}
        if args.scan_dir:
            report[str(args.scan_dir)] = replay_scan(model, args.scan_dir)
        for step in args.simulation or ():
            report[str(step)] = replay_simulation(model, step)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    for path, planes in report.items():
        for plane, data in planes.items():
            print(path, plane, data["common"], "/", data["total"])
            for name, fit in data["fits"].items():
                print(name, fit["status"], fit.get("median_mm"), fit.get("beta"), fit.get("alpha"), fit.get("bmag"))
