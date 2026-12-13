"""Opt-in sampled IMPACT-T → ELEGANT acceptance with an isolated loopback IOC.

Run with repo_python.py and an empty output directory. All runtime mutations and
failure injection stay in that directory; production inputs are read-only.
"""
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_vm_tracking_acceptance import private_ca, private_runtime, stop


def acceptance(directory, *, particles=5000, timeout=7200):
    private_ca()
    os.environ.pop('HALF_VM_ARCHIVE_FIXTURE', None)
    import epics
    from half_linac.src.shared.digital_shadow.beam_state import load_beam_state
    from half_linac.src.shared.digital_shadow.session import file_digest
    from half_linac.src.shared.elegant_backend import build_vm_publish_plan
    from half_linac.src.shared.machine_profile import resolve_machine_runtime
    from half_linac.src.shared.runtime_state import read_runtime_state, update_runtime_state, write_runtime_state
    from half_linac.src.shared.tracking.archive import export_run, verify_package
    from half_linac.src.shared.tracking.stages import attach_stage_results
    from half_linac.src.virtual_machine.beam_source import bootstrap_runtime_state
    from half_linac.src.virtual_machine.tracking.diagnostics import channels
    from half_linac.src.virtual_machine.tracking.jobs import ACTIVE, clear_request, submit
    from half_linac.src.virtual_machine.workbench_data import display_result, input_version, observation_dir

    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    workdir = directory / 'vm'
    workdir.mkdir()  # Refuse to overwrite a previous acceptance run.
    runtime = private_runtime(workdir)
    original = resolve_machine_runtime('half').vm.bootstrap_lattice.parent
    for name in ('lattice_ini.lte', 'one_ini.ele', 'one', 'cleanUp', 'Sz_5um_10mm.sdds', 'Sx_5um_10mm.sdds'):
        shutil.copy2(original / name, workdir / name)
    state = bootstrap_runtime_state(runtime)
    live = runtime.vm.runtime_json
    write_runtime_state(live, state)
    observations = observation_dir(live)
    tracking = observations / 'tracking'
    targets = channels(build_vm_publish_plan(runtime.profile), state)
    db = workdir / 'private.db'
    db.write_text('\n'.join(
        f'record(waveform,"{ch.pv}") {{field(FTVL,"DOUBLE") field(NELM,"{ch.size}")}}'
        if ch.size > 1 else f'record(ao,"{ch.pv}") {{}}' for ch in targets))
    settings = {'0': dict(benchmark=os.environ['HALF_IMPACT_BENCHMARK'],
                          library=os.environ['HALF_IMPACT_LIB_DIR'], macroparticles=str(particles))}
    report = dict(status='running', started_at=datetime.now(timezone.utc).isoformat(), particles=particles,
                  checks={}, events=[], isolation={key: os.environ[key] for key in (
                      'EPICS_CA_ADDR_LIST', 'EPICS_CA_AUTO_ADDR_LIST', 'EPICS_CAS_INTF_ADDR_LIST',
                      'EPICS_CA_SERVER_PORT', 'EPICS_CA_REPEATER_PORT')})
    def event(message):
        row = dict(at=datetime.now(timezone.utc).isoformat(), message=message)
        report['events'].append(row)
        write_runtime_state(directory / 'acceptance.json', report)
        print(row['at'], message, flush=True)
    read_cache = {}
    def read(path):
        try:
            stat = path.stat()
            stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            previous = read_cache.get(path)
            if previous is None or previous[0] != stamp:
                read_cache[path] = (stamp, read_runtime_state(path))
            return read_cache[path][1]
        except FileNotFoundError:
            return {}

    with ExitStack() as stack:
        log = stack.enter_context((directory / 'services.log').open('w'))
        def launch(command):
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop, process)
            return process
        launch(['caRepeater'])
        launch(['softIoc', '-d', str(db)])
        width = next(t for t in targets if t.device == 'PRF04' and t.name == 'sigx')
        pv = epics.PV(width.pv, auto_monitor=False)
        assert pv.wait_for_connection(timeout=15), 'Private IOC did not connect'
        worker_command = [sys.executable, str(Path(__file__).with_name('test_vm_tracking_acceptance.py')),
                          '--worker', str(workdir)]
        worker = launch(worker_command)

        def wait(predicate, seconds, label, *, allow_failure=False):
            deadline, last_notice = time.monotonic() + seconds, 0
            while time.monotonic() < deadline:
                assert worker.poll() is None, 'Worker exited; inspect services.log'
                job, status = read(tracking / 'status.json'), read(observations / 'status.json')
                result = read(observations / 'result.json')
                current = read(live)
                value = predicate(current, status, result, job)
                if value:
                    return value
                if not allow_failure:
                    assert job.get('phase') != 'Failed', job
                    assert status.get('phase') != 'Failed', status
                if time.monotonic() - last_notice > 30:
                    event(f'{label}: {job.get("message", status.get("phase", "starting"))}')
                    last_notice = time.monotonic()
                time.sleep(.25)
            raise AssertionError(f'Timed out: {label}; inspect {directory}')

        def ready(matches, seconds=120, **kwargs):
            return wait(lambda current, status, result, job: result if (
                status.get('phase') == 'Ready' and result.get('input_version') == input_version(current)
                and status.get('result_version') == result.get('input_version') and matches(result)) else None,
                seconds, 'Waiting for ready result', **kwargs)

        initial = ready(lambda result: ACTIVE not in result['input_state'])
        event('Initial generated-beam calculation and private IOC publication passed')
        started = time.monotonic()
        token = submit(runtime, settings)
        wait(lambda current, status, result, job: job.get('id') == token and 'step ' in job.get('message', ''),
             180, 'Starting real IMPACT-T')
        assert ACTIVE not in read(live)
        assert read(observations / 'result.json') == initial
        nominal = state['lattice']['QT02']['K1']
        def change_quad(value):
            def update(current):
                current['lattice']['QT02']['K1'] = value
                return True
            update_runtime_state(live, update)
        change_quad('1.552247')
        ready(lambda result: ACTIVE not in result['input_state'] and
              result['input_state']['lattice']['QT02']['K1'] == '1.552247')
        event('Pending upstream retained the active beam while downstream settings changed')
        coupled = ready(lambda result: result['input_state'].get(ACTIVE, {}).get('id') == token, timeout)
        report['elapsed_first_chain_s'] = time.monotonic() - started
        assert coupled['input_state']['lattice']['QT02']['K1'] == '1.552247'
        assert all(read(observations / 'status.json')['publication'].values())
        record = coupled['input_state'][ACTIVE]
        upstream = tracking / record['stages'][0]['directory']
        entrance = load_beam_state(tracking / record['beam'])
        handoff = read(upstream / 'injector/handoff.json')
        if particles < 40000:
            selected = read(upstream / 'injector/particle-selection.json')['source_particle_ids']
            assert len(selected) == len(set(selected)) == particles and selected[0] == 1
        else:
            assert read(upstream / 'injector/result.json')['numerical_settings']['sampling'] == 'original'
        assert handoff['input_macroparticles'] == particles
        assert handoff['selected_particles'] == len(entrance.payload.coordinates) <= particles
        assert abs(handoff['selected_charge_pC'] - abs(entrance.bunch_charge_c) * 1e12) < 1e-9
        header = (upstream / 'injector/impact/ImpactT.in').read_text().splitlines()[8].split()
        source_charge = float(header[0]) / float(header[4]) * 1e12
        assert abs(handoff['per_macro_pC'] * particles - source_charge) < 1e-9
        report['source_charge_pc'] = source_charge
        view = coupled['stage_results'][0]
        assert view['upstream_id'] == token and view['source_manifest_sha256'] == record['stages'][0]['manifest_sha256']
        assert view['summary']['particles'] == len(entrance.payload.coordinates)
        assert set(view['curves']) == {'Orbit', 'Beam Size', 'Normalized Emittance', 'Kinetic Energy'}
        assert view['screens']['plane-264']['projections'].keys() == {'X phase space', 'Y phase space', 'Time–energy'}
        assert all(max(curve['s']) <= handoff['native_z_m'] for curve in view['curves'].values())
        report['exit_statistics'] = view['summary']
        report['upstream_timing'] = read(upstream / 'injector/timing.json')
        report['checks']['fresh_chain_latest_settings_and_stage_identity'] = True
        event('Fresh sampled IMPACT-T → ELEGANT chain activated successfully')
        change_quad(nominal)
        coupled = ready(lambda result: result['input_state'].get(ACTIVE) == record and
                        result['input_state']['lattice']['QT02']['K1'] == nominal)
        screen = next(s for s in coupled['screens'].values() if s['name'] == 'PRF04')
        assert abs(pv.get(use_monitor=False) - screen['sx']) < 1e-12
        report['checks']['published_prf04_rms'] = True
        protected = deepcopy(coupled)

        # A second real upstream process is interrupted after it starts tracking.
        cancelled = submit(runtime, {'0': dict(settings['0'], macroparticles=str(particles - 1))})
        wait(lambda current, status, result, job: job.get('id') == cancelled and 'step ' in job.get('message', ''),
             180, 'Starting cancellation case')
        assert read(live)[ACTIVE] == record and read(observations / 'result.json') == protected
        clear_request(live, cancelled)
        wait(lambda current, status, result, job: job.get('id') == cancelled and job.get('phase') == 'Cancelled',
             30, 'Cancelling real IMPACT-T')
        assert read(live)[ACTIVE] == record and read(observations / 'result.json') == protected
        assert any(p.read_text().strip() != '0' for p in tracking.glob('jobs/*/1-impact_t/injector/impact/exit-status.txt'))
        report['checks']['cancel_running_solver_retains_previous_chain'] = True
        event('Cancelled real upstream process; previous successful chain retained')

        before = sorted(str(p) for p in tracking.glob('jobs/*/1-impact_t'))
        started = time.monotonic()
        cached_token = submit(runtime, settings)
        cached = ready(lambda result: result['input_state'].get(ACTIVE, {}).get('id') == cached_token)
        cached_record = cached['input_state'][ACTIVE]
        assert cached_record['beam'] == record['beam']
        assert cached_record['stages'][0]['preparation'] == 'cached'
        assert sorted(str(p) for p in tracking.glob('jobs/*/1-impact_t')) == before
        assert cached['stage_results'][0]['summary'] == view['summary']
        report['elapsed_cached_chain_s'] = time.monotonic() - started
        report['checks']['cache_reuse_without_upstream_execution'] = True
        event('Cache reuse passed without starting IMPACT-T')

        failed = submit(runtime, {'0': dict(settings['0'], gun_kv='-1')})
        wait(lambda current, status, result, job: job.get('id') == failed and job.get('phase') == 'Failed',
             30, 'Upstream validation failure', allow_failure=True)
        assert read(live)[ACTIVE] == cached_record and read(observations / 'result.json') == cached
        report['checks']['upstream_failure_retains_previous_chain'] = True

        change_quad('INVALID_ACCEPTANCE_VALUE')
        failed = submit(runtime, settings)
        wait(lambda current, status, result, job: job.get('id') == failed and job.get('phase') == 'Failed',
             120, 'Deliberate private ELEGANT failure', allow_failure=True)
        assert read(live)[ACTIVE] == cached_record and read(observations / 'result.json') == cached
        shown = display_result(observations, read(observations / 'status.json'))
        assert shown['input_state'][ACTIVE] == cached_record and shown['stage_results'][0]['upstream_id'] == cached_token
        report['checks']['downstream_failure_retains_previous_chain_and_view'] = True
        change_quad(nominal)
        restored = ready(lambda result: result['input_state'].get(ACTIVE) == cached_record, allow_failure=True)
        event('Upstream and downstream failures retained the previous matching chain; recovery passed')

        old_session = restored['session']
        stop(worker)
        worker = launch(worker_command)
        restored = ready(lambda result: result['session'] != old_session and
                         result['input_state'].get(ACTIVE) == cached_record, allow_failure=True)
        assert sorted(str(p) for p in tracking.glob('jobs/*/1-impact_t')) == before
        assert restored['stage_results'][0]['summary'] == view['summary']
        report['checks']['restart_retains_active_beam'] = True
        stop(worker)
        event('Worker restart restored the same upstream beam')

        package = export_run(restored['archive'], directory / 'complete-run.zip')
        with zipfile.ZipFile(package) as archive:
            archive.extractall(directory / 'exported')
        exported = verify_package(directory / 'exported')
        workdir.rename(directory / 'vm-unmounted')
        relocated = attach_stage_results(read(exported / 'result.json'), exported)
        assert relocated['stage_results'][0]['summary'] == view['summary']
        assert relocated['stage_results'][0]['curves'] == view['curves']
        export_run(exported, directory / 'reexported.zip')
        report['checks']['export_move_reopen_and_reexport'] = True
        report.update(status='passed', finished_at=datetime.now(timezone.utc).isoformat(),
                      export_sha256=file_digest(package), final_result=str(exported / 'result.json'))
        event('PASS: complete sampled chain acceptance, including relocated export')
    return report


@pytest.mark.skipif(os.getenv('HALF_VM_SAMPLING_ACCEPTANCE') != '1', reason='Requires real solvers and private IOC')
def test_sampled_vm_chain(tmp_path):
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tmp_path)], check=True, timeout=7800)


if __name__ == '__main__':
    import argparse
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'scripts/python_imports'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--particles', type=int, default=5000)
    parser.add_argument('--timeout', type=float, default=7200)
    args = parser.parse_args()
    if not 3 <= args.particles <= 40000:
        parser.error('--particles must be between 3 and 40000 (the cancellation case uses N−1)')
    invocation_ns = time.time_ns()
    try:
        acceptance(args.directory, particles=args.particles, timeout=args.timeout)
    except BaseException as exc:
        from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
        report_path = args.directory / 'acceptance.json'
        if report_path.is_file() and report_path.stat().st_mtime_ns >= invocation_ns:
            report = read_runtime_state(report_path)
            report.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                          finished_at=datetime.now(timezone.utc).isoformat())
            write_runtime_state(report_path, report)
        raise
