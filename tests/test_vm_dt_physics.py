"""An evidence audit may not turn simulation agreement into machine accuracy."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts import check_vm_dt_physics as audit
from scripts.check_wp2_01_contract import load_json


@pytest.fixture(autouse=True)
def no_live_operations(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Offline physics audit attempted a live operation')
    for name in ('PV', 'caget', 'caput', 'caget_many', 'caput_many'):
        monkeypatch.setattr('epics.' + name, forbidden)
    monkeypatch.setattr('subprocess.Popen', forbidden)


def test_empty_protocol_is_incomplete_and_diagnostics_keep_definitions():
    report = audit.audit(include_local_validation=True)
    assert report['numerical']['status'] == 'not_supplied'
    assert report['physics_status'] == 'insufficient_evidence'
    assert report['protocol']['groups']['calibration']['required'] == 7
    assert report['protocol']['groups']['validation']['required'] == 6
    assert report['protocol']['groups']['validation']['supplied'] == 0
    assert report['handoff']['pending'] == ['diagnostic_planes']
    rows = {r['key']: r for r in report['diagnostics']['scalars']}
    assert rows['PRF06/sigx']['measured_definition'] == 'gaussian_sigma'
    assert rows['PRF07/sigx']['measured_definition'] == 'gaussian_sigma'
    assert all(not row['direct_accuracy_residual'] for row in rows.values())
    assert report['handoff']['physical_alignment_status'] == 'not_certified'


@pytest.mark.parametrize('change', ['drift', 'missing', 'empty_document', 'duplicate', 'corrupt_file'])
def test_handoff_evidence_cannot_be_promoted_without_consistent_inputs(tmp_path, change):
    basis = load_json(audit.BASIS)
    if change == 'drift':
        basis['nominal']['extra_drift_m'] = .1
    elif change == 'missing':
        basis['requirements'].pop()
    elif change == 'duplicate':
        basis['requirements'][0] = deepcopy(basis['requirements'][1])
    else:
        row = basis['requirements'][0]
        row['status'] = 'documented'
        if change == 'corrupt_file':
            proof = tmp_path / 'proof.txt'
            proof.write_text('recorded evidence')
            row['evidence'] = [dict(path=proof.name, sha256=audit.file_digest(proof))]
            proof.write_text('altered evidence')
    path = tmp_path / 'basis.json'
    path.write_text(json.dumps(basis))
    with pytest.raises(ValueError):
        audit.check_basis(path)


def test_document_presence_does_not_certify_physics(tmp_path):
    basis = load_json(audit.BASIS)
    proof = tmp_path / 'proof.txt'
    proof.write_text('Fixture; not a physical measurement')
    for row in basis['requirements']:
        row.update(status='documented', evidence=[dict(path=proof.name, sha256=audit.file_digest(proof))])
    path = tmp_path / 'basis.json'
    path.write_text(json.dumps(basis))
    result = audit.audit(basis=path)
    assert result['handoff']['pending'] == []
    assert result['physics_status'] == 'insufficient_evidence'
    assert result['physics_blockers']


def test_partial_numerical_arguments_rejected():
    with pytest.raises(ValueError, match='together'):
        audit.audit(p0_run=Path('unread'))


def test_missing_freeze_never_triggers_implicit_fitting(monkeypatch):
    monkeypatch.setattr(audit, 'evaluate_holdout', lambda *a: pytest.fail('Unexpected holdout read'))
    assert audit.audit(include_local_validation=True)['holdout']['analysis_status'] == 'not_supplied'


def test_html_escapes_external_evidence_and_labels_missing_results():
    report = audit.audit()
    report['handoff']['requirements'][0]['detail'] = '<script>unsafe()</script>'
    output = audit.render_html(report)
    assert '<script>' not in output
    assert '&lt;script&gt;' in output
    assert '尚未提供 P0/P1' in output
    assert '证据不足' in output
    assert 'https://' not in output


def test_synthetic_calibration_and_holdout_remain_separate(tmp_path):
    from test_wp2_01_analysis import write_synthetic_session
    from scripts.analyze_wp2_01 import freeze_calibration
    root = tmp_path / 'source'
    protocol, manifest = write_synthetic_session(root)
    full = load_json(manifest)
    calibration = deepcopy(full)
    calibration['samples'] = [s for s in full['samples'] if s['group'] == 'calibration']
    calibration_path = root / 'calibration-only.json'
    calibration_path.write_text(json.dumps(calibration))
    frozen = root / 'frozen.json'
    frozen.write_text(json.dumps(freeze_calibration(protocol, calibration_path)))
    result = audit.audit(protocol=protocol, manifest=manifest, frozen=frozen, include_local_validation=True)
    assert result['holdout']['analysis_status'] == 'complete'
    assert len(result['holdout']['points']) == 6
    assert result['holdout']['data_origin'] == 'synthetic'
    assert result['physics_status'] == 'insufficient_evidence'
    assert 'synthetic_data_is_not_machine_validation' in result['physics_blockers']
    # Reuse a calibration frame in holdout: the campaign must refuse the leak.
    calibration_row = next(s for s in full['samples'] if s['group'] == 'calibration')
    validation_row = next(s for s in full['samples'] if s['group'] == 'validation')
    validation_row['frames'][0] = deepcopy(calibration_row['frames'][0])
    manifest.write_text(json.dumps(full))
    with pytest.raises(ValueError, match='Repeated'):
        audit.audit(protocol=protocol, manifest=manifest, frozen=frozen, include_local_validation=True)


def test_deferred_scope_does_not_read_local_inputs_or_report_them_missing(monkeypatch):
    monkeypatch.setattr(audit, 'protocol_readiness', lambda *a: pytest.fail('Deferred local inputs read'))
    report = audit.audit(protocol=Path('absent'), manifest=Path('absent'))
    assert report['protocol'] is None
    assert report['holdout']['analysis_status'] == 'deferred'
    assert set(report['deferred']) == {'handoff:mechanical_datum', 'handoff:field_map_registration',
                                       'handoff:rf_clock', 'local_validation'}
    assert report['handoff']['nominal']['native_z_m'] == 9.2994809
    assert report['handoff']['nominal']['extra_drift_m'] == 0
    assert not set(report['deferred']) & set(report['physics_blockers'])
    assert not any(code.startswith('wp2:') for code in report['physics_blockers'])
    assert 'handoff:rf_clock' not in report['physics_blockers']
    assert 'independent_holdout_not_evaluated' not in report['physics_blockers']
    assert '本阶段暂不纳入' in audit.render_html(report)
    with pytest.raises(ValueError, match='include-local-validation'):
        audit.audit(frozen=Path('unread'))
