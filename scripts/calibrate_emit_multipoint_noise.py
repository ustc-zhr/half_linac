#!/usr/bin/env python3
"""Compile a repeated-window calibration, or write an empty export template. No PV access."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.multipoint_noise import calibrate_noise, export_template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Repeat-window export, or framework contract with --template')
    parser.add_argument('--output', type=Path, required=True, help='New JSON file; never overwritten')
    parser.add_argument('--template', action='store_true', help='Write an empty export from a framework contract')
    parser.add_argument('--exposure', type=float, help='Measured exposure in native PV units, for template only')
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    if args.template:
        if data.get('exposure_pv') and args.exposure is None:
            parser.error('--exposure is required for a contract with an exposure channel')
        result = export_template(data, args.exposure)
    else:
        if args.exposure is not None:
            parser.error('--exposure is only valid with --template')
        result = calibrate_noise(data)
    with args.output.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Saved: {args.output}')
    if not args.template:
        print(f'Point-mean width noise: {result["report"]["noise_std_mm"]:.8g} mm')
        for name, sd in result['report'].get('charge_window_std_nc', {}).items():
            print(f'{name.upper()} repeat-window standard deviation: {sd*1000:.8g} pC')


if __name__ == '__main__':
    main()
