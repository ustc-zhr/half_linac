#!/usr/bin/env python3
"""Build/validate a physics mean prior from an offline model export; no EPICS."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.multipoint_prior_builder import (
    PriorBuildLimits, bind_repeat_reference, build_prior_from_export, synthetic_export,
)
from half_linac.src.apps.emit_measure.multipoint_simulation_prior_builder import (
    EXPORT_SCHEMA as SIMULATION_SCHEMA, build_simulation_prior_from_export,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path, help='Transport or simulator-width export JSON; --example writes a synthetic transport example')
    parser.add_argument('--output', type=Path, help='New output directory containing prior.json and report.json')
    parser.add_argument('--example', action='store_true', help='Write a synthetic export only, never a machine model')
    parser.add_argument('--reference-repeat-windows', nargs='+', type=Path,
                        help='Completed repeat_windows.json captures for the reference fit')
    parser.add_argument('--max-width-error', type=float, default=.005, help='Maximum relative interpolation width error')
    parser.add_argument('--max-row-error', type=float, default=.01, help='Maximum covariance-weighted relative row error')
    args = parser.parse_args()
    if args.example:
        if args.output or args.reference_repeat_windows:
            parser.error('--example writes only the export file; build it in a separate command')
        with args.export.open('x') as stream:
            json.dump(synthetic_export(), stream, indent=2, allow_nan=False)
        print(f'Synthetic format example: {args.export}')
        return
    if args.output is None:
        parser.error('--output is required when building a prior')
    export = json.loads(args.export.read_text())
    if args.reference_repeat_windows:
        captures = [json.loads(path.read_text()) for path in args.reference_repeat_windows]
        export = bind_repeat_reference(export, captures)
    builder = build_simulation_prior_from_export if export.get('schema') == SIMULATION_SCHEMA else build_prior_from_export
    prior, report = builder(export, limits=PriorBuildLimits(
        max_relative_width_error=args.max_width_error, max_relative_row_error=args.max_row_error))
    args.output.mkdir(parents=True, exist_ok=False)
    source_name = 'simulation_export.json' if export.get('schema') == SIMULATION_SCHEMA else 'transport_export.json'
    for name, payload in (('prior.json', prior.to_dict()), ('report.json', report), (source_name, export)):
        (args.output/name).write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(f'Prior: {args.output/"prior.json"}\nFingerprint: {prior.fingerprint}')


if __name__ == '__main__':
    main()
