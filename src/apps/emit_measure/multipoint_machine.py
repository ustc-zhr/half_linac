"""HALF device adapter for continuous BAX, using the shared image/charge path.

Construction resolves configuration only. Reads and writes occur only through
explicit experiment methods. The default profile is not changed to real mode;
the caller must supply a real context, or injected devices for offline testing.
"""
from dataclasses import asdict
import copy
import math
from pathlib import Path

import numpy as np

from .infobax_ict1 import ICT1WindowSampler
from .measurement_service import PointAcquirer
from .multipoint_workflow import ExperimentInterrupted, MeasurementRejected, point_widths
from .optimization import EpicsVariableGroup, OptimizationConfig, VerifiedQuadRestore
from .algorithms.multipoint_bax.types import fingerprint
from .multipoint_conditions import check_conditions


class FrameworkMultipointMachine:
    def __init__(self, context, variables, domain, measurement, config, *, scan_quad,
                 exposure_pv=None, model_checks=None, settle_time=2., motion_timeout=10., tolerance=.01,
                 get=None, put=None, charge_samplers=None, operating_conditions=None):
        from half_linac.src.shared.machine_profile import resolve_channel,resolve_write_target
        if domain.dimension!=len(variables) or tuple(v.low for v in variables)!=domain.current_low or tuple(v.high for v in variables)!=domain.current_high:
            raise ValueError('Current variables must match the continuous domain in order and bounds')
        if measurement.samples<3:raise ValueError('Continuous BAX needs at least three image frames')
        if not all(math.isfinite(v) for v in (settle_time,motion_timeout,tolerance)) or settle_time<0 or motion_timeout<=0 or tolerance<=0:
            raise ValueError('Invalid motion settings')
        self.context,self.domain,self.measurement,self.config=context,domain,measurement,config
        self.machine_id,self.backend=context.profile.machine.id,context.control_backend.name
        # The existing device group's plane field is irrelevant to current I/O.
        movement=OptimizationConfig(tuple(variables),'x',None,settle_time=settle_time,
            motion_timeout=motion_timeout,readback_tolerance=tolerance)
        self.device=EpicsVariableGroup(context,movement,get=get,put=put)
        self.device.validate(read_values=False)
        self.quad_pvs={name:resolve_channel(context,scan_quad,name) for name in ('K1','current_set','current_readback')}
        self.k1_target=resolve_write_target(context,scan_quad,quantity='K1',unit='1/m^2')
        self.scan_quad,self.exposure_pv=scan_quad,exposure_pv
        self.timeout,self.tolerance=motion_timeout,tolerance
        self.model_checks=dict(model_checks or {})
        self.operating_conditions=copy.deepcopy(operating_conditions)
        self.operating_conditions_required=False
        self.last_condition_values={}
        self.samplers=(dict(charge_samplers) if charge_samplers is not None else
                       {name:ICT1WindowSampler(dict(settings,allow_zero=True)) for name,settings in config.charge_settings.items()})
        if set(self.samplers)!=set(config.charge_settings):raise ValueError('Charge samplers do not match enabled monitors')
        self.quad,self.initial,self.archive_dir=None,None,None
        self.frame_progress=None
        identity=dict(adapter='half-continuous-shared-measurement-v1',
            machine_id=self.machine_id,backend=self.backend,variables=[asdict(v) for v in variables],domain=asdict(domain),
            measurement=measurement.metadata(),charge_settings=config.charge_settings,
            channels=[(t.pv_name,pv) for t,pv in self.device.channels],quad=self.quad_pvs,
            exposure_pv=exposure_pv,motion=[settle_time,motion_timeout,tolerance],model_checks=self.model_checks)
        if self.operating_conditions is not None:
            identity['operating_conditions']=self.operating_conditions
        self.fingerprint=fingerprint(identity)

    def _read(self,pv):return self.device.read(pv)

    def _model_check(self):
        if self.operating_conditions_required:
            raise RuntimeError('Legacy physics prior has no operating conditions; export a bound prior for a new run')
        for pv,value in self.model_checks.items():
            if not math.isclose(self._read(pv),value,rel_tol=1e-8,abs_tol=1e-6):
                raise RuntimeError(f'Frozen model setting changed: {pv}')
        if self.operating_conditions is not None:
            self.last_condition_values=check_conditions(self.operating_conditions,self._read)

    def _close(self,a,b):
        return len(a)==len(b) and all(abs(x-y)<=self.tolerance for x,y in zip(a,b))

    def snapshot(self):
        return self._snapshot()

    def _snapshot(self, *, check_model=True, read_exposure=True):
        if check_model:self._model_check()
        current=self.device.initial()
        if not self._close(current,self.device.readback()):raise RuntimeError('Solenoid is not at its setpoint')
        result=dict(current_a=list(current),scan_k1=self._read(self.quad_pvs['K1']),
            quad_current_a=self._read(self.quad_pvs['current_set']),quad_readback_a=self._read(self.quad_pvs['current_readback']),
            exposure=None if self.exposure_pv is None or not read_exposure else self._read(self.exposure_pv))
        if check_model and self.operating_conditions is not None:
            result['operating_condition_values']=dict(self.last_condition_values)
        if abs(result['quad_current_a']-result['quad_readback_a'])>self.tolerance:
            raise RuntimeError('Scan quadrupole is not at its setpoint')
        return result

    def verify_snapshot(self,expected):
        actual=self.snapshot()
        return self._verify_snapshot_values(expected,actual)

    def verify_restored(self,expected):
        # Verify only the devices this workflow moved. Changed RF/model/camera
        # conditions must not prevent recovery of the original magnet settings.
        return self._verify_snapshot_values(dict(expected,exposure=None),
            self._snapshot(check_model=False,read_exposure=False))

    def _verify_snapshot_values(self,expected,actual):
        if not self._close(actual['current_a'],expected['current_a']):raise RuntimeError('Current settings drifted')
        for name in ('scan_k1','quad_current_a','quad_readback_a'):
            if abs(actual[name]-expected[name])>(1e-6 if name=='scan_k1' else self.tolerance):
                raise RuntimeError(f'Device setting drifted: {name}')
        if actual['exposure']!=expected['exposure']:raise RuntimeError('Camera exposure changed')
        return actual

    def prepare(self,initial,directory):
        from .profile_runtime import effective_k1_scan_limit
        self.device.validate(read_values=False)
        low,high=self.domain.k1_bounds
        limits=effective_k1_scan_limit(self.context,self.scan_quad,low,high,'absolute','1/m^2',initial['scan_k1'])
        if not limits.contains(low) or not limits.contains(high):
            raise ValueError('Requested K1 domain exceeds machine limits')
        self.initial=copy.deepcopy(initial)
        self.archive_dir=Path(directory)
        # Rehydrate the established verified restore helper from the ORIGINAL
        # snapshot; never take a new restoration target after an interruption.
        quad=object.__new__(VerifiedQuadRestore)
        quad.get,quad.put=self.device.get,self.device.put
        quad.timeout,quad.tolerance,quad.quad_name=self.timeout,self.tolerance,self.scan_quad
        quad.k1_pv=self.quad_pvs['K1'];quad.current_pv=self.quad_pvs['current_readback'];quad.set_pv=self.quad_pvs['current_set']
        quad.initial_k1,quad.initial_current,quad.initial_readback=initial['scan_k1'],initial['quad_current_a'],initial['quad_readback_a']
        self.quad=quad
        if self.measurement.background is not None:
            np.save(self.archive_dir/'background.npy',self.measurement.background,allow_pickle=False)

    def _verify_query(self,current,k1):
        actual=self.snapshot()
        if not self._close(actual['current_a'],current) or abs(actual['scan_k1']-k1)>1e-6:
            raise RuntimeError('Device drifted during point acquisition')
        if self.initial is None or actual['exposure']!=self.initial['exposure']:
            raise RuntimeError('Camera exposure differs from the saved experiment')

    def apply_current(self,current,check):
        self._model_check()
        self.device.move(current,check)

    def acquire_charge(self,current,k1,check):
        self._verify_query(current,k1)
        windows={}
        self.capture_charge_windows(windows,check)
        self._verify_query(current,k1)
        return windows

    def capture_charge_windows(self,windows,check):
        """Read the enabled monitors at settings verified by the caller."""
        for name,sampler in self.samplers.items():
            windows[name]=dict(samples=[],completed=False)
            sampler.capture(windows[name],check)
            windows[name]['completed']=True

    def acquire(self,current,k1,measurement_id,check,directory,*,on_image_received=None):
        from half_linac.src.shared.machine_profile import require_workflow_write_allowed
        self.domain.normalize(current,k1)
        require_workflow_write_allowed(self.context,'emit_measure','Continuous BAX point')
        if self.quad is None:raise RuntimeError('Prepare original snapshot before device motion')
        self.apply_current(current,check)
        measurement=dict(charge_windows={})
        images_started=False

        def before_images(value):
            nonlocal images_started
            self._verify_query(current,value)
            self.capture_charge_windows(measurement['charge_windows'],check)
            self._verify_query(current,value)
            images_started=True
            return measurement_id

        # R0 can timestamp the array before image fitting and disk I/O. This is
        # a host receipt, not a camera source timestamp or a pulse identifier.
        get_image = self.device.get
        if on_image_received is not None:
            def get_image(pv, **kwargs):
                image = self.device.get(pv, **kwargs)
                if image is not None:
                    on_image_received()
                return image

        acquirer=PointAcquirer(self.measurement,move=self.quad.move,check=check,get=get_image,
                              progress=self.frame_progress,archive_dir=None if directory is None else Path(directory)/'frames',
                              before_images=before_images)
        try:
            result=acquirer.acquire_point(k1)
            self._verify_query(current,k1)
            measurement.update(point_widths(result,self.domain.planes,self.config.numerical.noise_std_mm))
            if self.operating_conditions is not None:
                measurement['operating_condition_values']=dict(self.last_condition_values)
            return measurement
        except ExperimentInterrupted as error:
            error.measurement=measurement
            raise
        except Exception as error:
            if isinstance(error,MeasurementRejected):
                measurement.update(error.measurement)
            if images_started:
                try:self._verify_query(current,k1)
                except Exception as drift:
                    for window in measurement['charge_windows'].values():window['completed']=False
                    drift.measurement=measurement
                    raise
                raise MeasurementRejected(str(error),measurement) from error
            error.measurement=measurement
            raise

    def restore(self,initial):
        from half_linac.src.shared.machine_profile import require_workflow_write_allowed
        errors=[]
        for operation in (lambda:self.device.restore(initial['current_a']),lambda:self.quad(initial['scan_k1'])):
            try:
                require_workflow_write_allowed(self.context,'emit_measure','Continuous BAX restore')
                operation()
            except Exception as error:errors.append(str(error))
        if errors:raise RuntimeError('; '.join(errors))
