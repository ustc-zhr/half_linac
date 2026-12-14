#!/usr/bin/env python3
"""Run the offline model adapter without tailing IMPACT-T's live log.

Same arguments as run_emit_multipoint_model.py. Stage messages remain enabled;
the original process wait, timeout, cancellation and exit validation are kept.
The execution policy and this wrapper's hash are added to upstream manifests.
No frozen model source or physical input is modified.
"""
from functools import wraps
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_emit_multipoint_model as adapter


def install_policy(module):
    original_import, original_save = module.import_model, module.save
    policy = dict(mode='stage_only_impact_progress', wrapper_path=str(Path(__file__).resolve()),
                  wrapper_sha256=module.digest(__file__),
                  scope='Disable live IMPACT-T log reads; keep original solver wait, timeout, cancellation and exit checks')

    @wraps(original_import)
    def import_model(repository):
        root, impact = original_import(repository)
        if getattr(impact.run_impact, '_stage_only_progress', False) is not True:
            original_run = impact.run_impact

            @wraps(original_run)
            def run_impact(*args, **kwargs):
                kwargs['progress'] = None
                return original_run(*args, **kwargs)

            run_impact._stage_only_progress = True
            impact.run_impact = run_impact
        return root, impact

    @wraps(original_save)
    def save(path, value):
        if Path(path).name == 'algorithm_test.json' and value.get('command') == 'upstream':
            value = dict(value, execution_policy=dict(policy))
        return original_save(path, value)

    module.import_model, module.save = import_model, save


def main():
    install_policy(adapter)
    adapter.main()


if __name__ == '__main__':
    main()
