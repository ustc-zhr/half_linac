"""Frozen application contracts for continuous BAX and camera-independent recovery."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .algorithms.multipoint_bax import Config, Domain, FrozenSimulationPrior, make_scan_objective
from .algorithms.multipoint_bax.types import fingerprint
from .algorithms.multipoint_bax.physics_prior import require_offline_prior
from .control import emittance_lease
from .frame_archive import DEFAULT_FRAME_POLICY, validate_frame_policy
from .infobax_framework import grid_for_parameters, measurement_contract
from .infobax_ict1 import monitor_settings
from .measurement_service import MeasurementSnapshot, prepare_measurement
from .multipoint_machine import FrameworkMultipointMachine
from .multipoint_workflow import ExperimentConfig, MultipointExperiment
from .multipoint_transport import FrozenScanTransport, freeze_scan_transport
from .multipoint_noise import bind_charge_noise, validate_noise_calibration
from .multipoint_conditions import resolve_conditions, validate_conditions
from .optimization import ChargeConstraint, OptimizationVariable

CONTRACT_FILE = 'multipoint_framework.json'
CONTRACT_SCHEMA = 'half_multipoint_framework_v1'


def _json(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _objective(contract):
    domain = Domain(**contract['domain'])
    rows = contract['projections']
    grid = np.asarray(contract['scan_k1'])

    def transport(k1, plane):
        if not np.array_equal(k1, grid):
            raise ValueError('This experiment uses the frozen fixed virtual scan')
        return np.asarray(rows[plane])

    config = Config(**contract['config']['numerical'])
    if config.scan_backend != 'fixed':
        transport = FrozenScanTransport(contract['continuous_transport'])
        if (tuple(transport.k1[[0, -1]]) != domain.k1_bounds
                or set(transport.rows) != set(domain.planes)
                or any(not np.allclose(transport(grid, p), rows[p], rtol=1e-12, atol=1e-14) for p in domain.planes)):
            raise ValueError('Continuous transport and validation scan disagree')
    return make_scan_objective(domain, transport, transport_id=fingerprint(contract), config=config)


def _validate_prior_scope(prior, domain, contract):
    labels = dict(current_low='lower current bounds', current_high='upper current bounds',
                  k1_bounds='K1 bounds', energy_mev='beam energy', target='target planes')
    for field, label in labels.items():
        if getattr(prior.domain, field) != getattr(domain, field):
            raise ValueError(f'Prior {label} must match this experiment')
    expected = dict(machine_id=contract['machine_id'],
                    variables=[v['element_id'] for v in contract['variables']],
                    quad=contract['measurement_contract']['quad'], screen=contract['measurement_contract']['screen'])
    provenance = prior.to_dict()['provenance']
    mismatches = [name for name, value in expected.items() if provenance.get(name) != value]
    if mismatches:
        raise ValueError(f'Prior provenance differs from this experiment ({", ".join(mismatches)})')
    return provenance


def _validate_prior(prior, contract):
    if prior is None:
        return
    provenance = _validate_prior_scope(prior, Domain(**contract['domain']), contract)
    if isinstance(prior, FrozenSimulationPrior):
        description = prior.to_dict()
        measurement = _json(contract['measurement_contract']['measurement'])
        if (description['width_definition']['method'] != measurement['method']
                or provenance.get('measurement') != measurement):
            raise ValueError('Simulation prior width method or measurement processing differs from this experiment')
    if 'operating_conditions' in contract:
        spec = validate_conditions(provenance.get('operating_conditions'))
        if spec != contract['operating_conditions']['spec']:
            raise ValueError('Prior operating conditions differ from the frozen experiment')


def _bind_conditions(context, contract, *, prior_provenance=None, explicit=None, calibration=None):
    sources = []
    if prior_provenance is not None:
        sources.append(validate_conditions(prior_provenance.get('operating_conditions')))
    if explicit is not None:
        sources.append(validate_conditions(explicit))
    if calibration is not None:
        validate_noise_calibration(calibration)
        bound = calibration['export']['context'].get('operating_conditions')
        if bound is not None:
            sources.append(validate_conditions(bound['spec']))
    if sources:
        if any(s != sources[0] for s in sources[1:]):
            raise ValueError('Prior, noise calibration and explicit operating conditions disagree')
        moving = {contract['measurement_contract']['quad'], *(v['element_id'] for v in contract['variables'])}
        contract['operating_conditions'] = resolve_conditions(context, sources[0], moving)


def _preflight_contract(paras, variables, target, *, prior=None, conditions=None, calibration=None):
    """Resolve declared settings before camera/model preparation or directory creation."""
    context = paras.app_context
    backend = context.control_backend.name
    require_offline_prior(prior, backend)
    contract = dict(machine_id=context.profile.machine.id, backend=backend,
                    variables=[asdict(v) for v in variables],
                    measurement_contract=dict(quad=paras.quad_name, screen=paras.flag_name))
    provenance = None
    if prior is not None:
        k1_bounds = prior.domain.k1_bounds
        # A relative range is resolved after reading the initial quadrupole setting.
        if str(paras.k1_mode or 'absolute').strip().lower() == 'absolute':
            grid = grid_for_parameters(paras, None)
            k1_bounds = (grid[0], grid[-1])
        requested = Domain(tuple(v.low for v in variables), tuple(v.high for v in variables),
                           k1_bounds, paras.EnergyMeV, target)
        provenance = _validate_prior_scope(prior, requested, contract)
    _bind_conditions(context, contract, prior_provenance=provenance, explicit=conditions, calibration=calibration)
    return contract


def _model_checks(paras, variables):
    excluded = {paras.quad_name, *(v.element_id for v in variables)}
    return {f['source_pv']: f['source_value'] for f in
        (getattr(paras, 'model_snapshot_metadata', None) or {}).get('fields', [])
        if f['element_id'] not in excluded and f.get('source_pv')}


def _charge_settings(paras, primary, secondary):
    if primary is not None and primary.element_id != 'ICT01':
        raise ValueError('Primary constraint must use ICT1')
    if secondary is not None and (primary is None or secondary.element_id != 'ICT02'):
        raise ValueError('Enable ICT1 before adding ICT2')
    return {name: monitor_settings(paras, constraint) for name, constraint in
            (('ict1', primary), ('ict2', secondary)) if constraint is not None}


def build_noise_capture(paras, variables, directory, *, target='x', solenoid_settle=2.,
                        windows=20, interval_s=1., max_minutes=10., lease=None,
                        prepare=prepare_measurement, machine_options=None,
                        progress=None, frame_progress=None, check=lambda: None,
                        physics_prior=None, operating_conditions=None, noise_calibration=None,
                        ict1_enabled=False, ict2_enabled=False):
    """Freeze the same physical/acquisition context, without virtual scans or motion."""
    from .multipoint_noise_capture import NoiseCapture
    variables = tuple(variables)
    if not variables:
        raise ValueError('Select tuning currents and bounds before measuring noise')
    if Path(directory).exists():
        raise ValueError('Use a new directory for noise sampling')
    charges = _charge_settings(paras, ChargeConstraint('ICT01') if ict1_enabled else None,
                               ChargeConstraint('ICT02') if ict2_enabled else None)
    for settings in charges.values():
        settings.pop('retention')
    contract = _preflight_contract(paras, variables, target, prior=physics_prior,
                                   conditions=operating_conditions, calibration=noise_calibration)
    with emittance_lease(paras.app_context, lease):
        check()
        if paras.defer_measurement_prepare:
            prepare(paras)
        check()
        grid = grid_for_parameters(paras, paras.restore_quad.initial_k1)
        domain = Domain(tuple(v.low for v in variables), tuple(v.high for v in variables),
                        (grid[0], grid[-1]), paras.EnergyMeV, target)
        contract.update(domain=asdict(domain), measurement_contract=measurement_contract(paras),
                        exposure_pv=getattr(paras, 'flagExposurePV', None), solenoid_settle=solenoid_settle,
                        model_checks=_model_checks(paras, variables))
        contract = _json(contract)
        _validate_prior(physics_prior, contract)
        # The adapter supplies verified readbacks. Its write transport is disabled
        # even though the acquisition path never calls any motion method.
        def no_write(*args, **kwargs):
            raise RuntimeError('Noise capture cannot write device values')
        options = dict(machine_options or {}); options['put'] = no_write
        config = ExperimentConfig(Config(query_budget=2*len(grid)+10, virtual_scan_points=len(grid)),
                                  charge_settings_json=json.dumps(charges))
        machine = FrameworkMultipointMachine(paras.app_context, variables, domain,
            MeasurementSnapshot.from_parameters(paras), config, scan_quad=paras.quad_name,
            exposure_pv=contract['exposure_pv'], model_checks=contract['model_checks'],
            operating_conditions=contract.get('operating_conditions'),
            settle_time=solenoid_settle, **options)
        return NoiseCapture(machine, contract, directory, windows=windows, interval_s=interval_s,
            max_minutes=max_minutes, progress=progress, frame_progress=frame_progress, lease=lease)


def build_multipoint_experiment(paras, variables, run_dir, *, numerical=None, target='x',
                               max_minutes=120., solenoid_settle=2., physics_prior=None,
                               ict1_constraint=None, ict2_constraint=None, progress=None,
                               lease=None, backend_factory=None, prepare=prepare_measurement,
                               machine_options=None, check=lambda: None, noise_calibration=None,
                               operating_conditions=None, measurement_scan='fixed', conditions_prior=None,
                               raw_frame_policy=DEFAULT_FRAME_POLICY):
    """Bind live state under the shared lease; this function never moves devices.

    Preparation can read the camera/model. The saved table is used only for
    reconstruction; both current and K1 measurement proposals remain continuous.
    An ordinary run can bind the fixed conditions from a prior via conditions_prior.
    """
    from half_linac.src.shared.machine_profile import build_model_backend
    variables = tuple(variables)
    numerical = numerical or Config()
    validate_frame_policy(raw_frame_policy)
    if not variables:
        raise ValueError('Select tuning currents')
    charges = _charge_settings(paras, ict1_constraint, ict2_constraint)
    directory = Path(run_dir)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Use a new empty directory for a new experiment')
    if conditions_prior is not None and (numerical.model_mode != 'ordinary' or physics_prior is not None):
        raise ValueError('A conditions-only prior requires ordinary GP mode')
    scope_prior = physics_prior if conditions_prior is None else conditions_prior
    contract = _preflight_contract(paras, variables, target, prior=scope_prior,
                                   conditions=operating_conditions, calibration=noise_calibration)
    if (numerical.model_mode == 'physics_mean') != (physics_prior is not None):
        raise ValueError('Select a frozen prior for the physics-mean model only')
    with emittance_lease(paras.app_context, lease):
        check()
        if paras.defer_measurement_prepare:
            prepare(paras)
        grid = grid_for_parameters(paras, paras.restore_quad.initial_k1)
        if grid[-1] <= grid[0]:
            raise ValueError('Continuous BAX needs an increasing nonzero K1 range')
        numerical = replace(numerical, virtual_scan_points=len(grid))
        config = ExperimentConfig(numerical, max_minutes, json.dumps(charges, sort_keys=True),
                                  measurement_scan=measurement_scan, raw_frame_policy=raw_frame_policy)
        domain = Domain(tuple(v.low for v in variables), tuple(v.high for v in variables),
                        (grid[0], grid[-1]), paras.EnergyMeV, target)
        contract.update(schema=CONTRACT_SCHEMA, domain=asdict(domain), config=asdict(config),
                        measurement_contract=measurement_contract(paras), exposure_pv=getattr(paras, 'flagExposurePV', None),
                        solenoid_settle=solenoid_settle, scan_k1=grid, model_checks=_model_checks(paras, variables))
        _validate_prior(scope_prior, contract)
        if noise_calibration is not None:
            sigma = validate_noise_calibration(noise_calibration, contract)
            numerical = replace(numerical, noise_std_mm=sigma)
            calibrated_charges = bind_charge_noise(noise_calibration, charges)
            config = replace(config, numerical=numerical, charge_settings_json=json.dumps(calibrated_charges))
            contract.update(config=asdict(config), noise_calibration=noise_calibration)
        backend = (backend_factory or build_model_backend)(paras.app_context, energy_mev=paras.EnergyMeV,
                                                          line_name=paras.model_line)
        def evaluate(k1):
            check()
            matrix = np.asarray(backend.get_map(paras.quad_name, paras.flag_name, k1=k1,
                lattice_overrides=paras.model_lattice_overrides, seq='ent2exit', twiss_only=True), dtype=float)
            if matrix.ndim != 2 or min(matrix.shape) < 4 or not np.all(np.isfinite(matrix)):
                raise ValueError('Invalid transverse transport matrix')
            # The reconstruction fits projected 2x2 moments. Coupled optics need
            # a different inverse problem and must not be silently truncated.
            if np.max(np.abs(matrix[:2, 2:4])) > 1e-10 or np.max(np.abs(matrix[2:4, :2])) > 1e-10:
                raise ValueError('Coupled scan-to-screen transport is not supported by projected reconstruction')
            result = {}
            for plane in domain.planes:
                offset = 0 if plane == 'x' else 2
                result[plane] = matrix[offset, offset:offset+2].tolist()
            return result
        if numerical.scan_backend == 'fixed':
            evaluated = [evaluate(k1) for k1 in grid]
            projections = {p: [r[p] for r in evaluated] for p in domain.planes}
        else:
            contract['continuous_transport'] = freeze_scan_transport(evaluate, grid, domain.planes, check=check)
            frozen = FrozenScanTransport(contract['continuous_transport'])
            projections = {p: frozen(grid, p).tolist() for p in domain.planes}
        contract['projections'] = projections
        contract = _json(contract)
        measurement = MeasurementSnapshot.from_parameters(paras)
        machine = _machine(paras.app_context, contract, measurement, machine_options)
        workflow = MultipointExperiment(config, _objective(contract), machine, directory,
                                       physics_prior=physics_prior, progress=progress, control_lease=lease)
        directory.mkdir(parents=True, exist_ok=True)
        if measurement.background is not None:
            np.save(directory/'background.npy', measurement.background, allow_pickle=False)
        # The contract exists before any workflow can save a motion intent.
        with (directory/CONTRACT_FILE).open('x') as stream:
            json.dump(contract, stream, sort_keys=True, indent=2, allow_nan=False)
        return workflow


def read_contract(run_dir):
    contract = json.loads((Path(run_dir)/CONTRACT_FILE).read_text())
    if contract.get('schema') != CONTRACT_SCHEMA:
        raise ValueError('Unsupported continuous BAX framework archive')
    return contract


def _machine(context, contract, measurement, options=None, *, recovery_only=False):
    checks = dict(contract['model_checks'])
    bound = contract.get('operating_conditions')
    if bound is not None and not recovery_only:
        moving = {contract['measurement_contract']['quad'], *(v['element_id'] for v in contract['variables'])}
        if resolve_conditions(context, bound['spec'], moving) != bound:
            raise ValueError('Operating condition channel mapping changed')
    config = ExperimentConfig.from_archive(contract['config'])
    calibration = contract.get('noise_calibration')
    charges = config.charge_settings
    if calibration is not None:
        sigma = validate_noise_calibration(calibration, contract)
        if sigma != config.numerical.noise_std_mm:
            raise ValueError('Archived noise value differs from the calibration')
        if contract['exposure_pv']:
            checks[contract['exposure_pv']] = calibration['export']['exposure']
    if any('repeat_window_sd_nc' in settings for settings in charges.values()):
        if calibration is None or bind_charge_noise(calibration, charges) != charges:
            raise ValueError('Archived charge noise differs from the calibration')
        if not recovery_only:
            params = SimpleNamespace(app_context=context, samples=measurement.samples,
                                     sample_interval=measurement.sample_interval)
            active = {name: monitor_settings(params, ChargeConstraint.from_settings(settings))
                      for name, settings in charges.items() if 'repeat_window_sd_nc' in settings}
            bind_charge_noise(calibration, active)
    return FrameworkMultipointMachine(context, tuple(OptimizationVariable(**v) for v in contract['variables']),
        Domain(**contract['domain']), measurement, config,
        scan_quad=contract['measurement_contract']['quad'], exposure_pv=contract['exposure_pv'],
        operating_conditions=None if recovery_only else bound,
        model_checks=checks, settle_time=contract['solenoid_settle'], **(options or {}))


def load_multipoint_experiment(context, run_dir, *, recovery_only=False, progress=None, lease=None,
                              machine_options=None):
    """Load the frozen archive without reading camera/model or device PVs.

    Normal resume uses archived acquisition settings (including ROI/background).
    Recovery can ignore missing images/background and changed nonmoving model
    settings; channel mappings and device limits are still validated.
    """
    from half_linac.src.shared.beam_diagnostics.roi import ImageROI
    directory = Path(run_dir)
    contract = read_contract(directory)
    if (contract['machine_id'], contract['backend']) != (context.profile.machine.id, context.control_backend.name):
        raise ValueError('Machine/backend differs from the archived experiment')
    mc = contract['measurement_contract']
    recovery_devices = {mc['quad'], *(v['element_id'] for v in contract['variables'])}
    for name, archived in mc['channels'].items():
        if recovery_only and name not in recovery_devices:
            continue
        element = context.profile.get_element(name)
        actual = dict(channels=element.channels, limits=element.limits, geometry=element.image_geometry)
        if _json(actual) != archived:
            raise ValueError(f'Device mapping or limits changed: {name}')
    metadata = dict(mc['measurement'])
    background_hash = metadata.pop('background_sha256')
    metadata.pop('freshness')
    metadata['roi'] = None if metadata['roi'] is None else ImageROI(**metadata['roi'])
    metadata['pixel_shape'] = tuple(metadata['pixel_shape'])
    metadata['extent'] = tuple(metadata['extent'])
    if background_hash is not None and not recovery_only:
        metadata['background'] = np.load(directory/'background.npy', allow_pickle=False)
    measurement = MeasurementSnapshot(**metadata)
    if not recovery_only and _json(measurement.metadata()) != mc['measurement']:
        raise ValueError('Archived measurement/background changed')
    machine = _machine(context, contract, measurement, machine_options, recovery_only=recovery_only)
    if recovery_only:
        saved = json.loads((directory/MultipointExperiment.filename).read_text())
        # This handle cannot measure/apply. Retain archived acquisition identity
        # while checking recovery against the currently resolved device channels.
        machine.fingerprint = saved['machine_fingerprint']
        machine.recovery_only = True
        machine.model_checks = {}
        machine.exposure_pv = None
        verify = machine.verify_snapshot
        machine.verify_snapshot = lambda initial: verify(dict(initial, exposure=None))
    workflow = MultipointExperiment.load(ExperimentConfig.from_archive(contract['config']), _objective(contract), machine,
                                        directory, progress=progress, control_lease=lease)
    _validate_prior(workflow.physics_prior, contract)
    if workflow.physics_prior is not None and 'operating_conditions' not in contract and not recovery_only:
        # Legacy archives remain inspectable/recoverable. They cannot silently
        # authorize another physical experiment without declared model conditions.
        machine.operating_conditions_required = True
    return workflow
