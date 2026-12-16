"""Durable continuous BAX experiment lifecycle; device access is injected.

Baseline, search and independent verification share one total point budget.
Every motion intent is saved first. The cooperative emittance lease is held
through restoration, and an interrupted operation must be recovered explicitly.
No Qt, EPICS or live model access occurs on import or workflow construction.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
import copy
import fcntl
import json
import math
import os
from pathlib import Path
from threading import Event
import time

import numpy as np

from .algorithms.multipoint_bax import ChargeLimit, Config, load_physics_prior, MultipointBAX, Observation
from .algorithms.multipoint_bax.charge import ChargeBaseline, baseline_mean_error
from .algorithms.multipoint_bax.physics_prior import require_offline_prior
from .algorithms.multipoint_bax.types import fingerprint
from .control import emittance_lock
from .frame_archive import DEFAULT_FRAME_POLICY, archived_frame_policy, keep_raw_frames, validate_frame_policy
from .infobax_ict1 import scan_charge_summary
from .optimization import ChargeConstraint


class ExperimentInterrupted(RuntimeError):
    def __init__(self, status, *, detail=None):
        super().__init__(status)
        self.detail = detail

    @classmethod
    def at_measurement(cls, status, record):
        reason = record.get('error') or 'Interrupted measurement'
        return cls(status, detail=f"K₁ = {record['k1']:g} m⁻² · {reason}")


class MeasurementRejected(RuntimeError):
    """Usable charge data can accompany an unusable image."""
    def __init__(self, message, measurement=None):
        super().__init__(message)
        self.measurement = measurement or {}


@dataclass(frozen=True)
class ExperimentConfig:
    numerical: Config = field(default_factory=Config)
    max_minutes: float = 120.
    charge_settings_json: str = '{}'
    charge_noise_floor_nc: float = .001
    max_consecutive_measurement_failures: int = 3
    measurement_scan: str = 'fixed'
    raw_frame_policy: str = DEFAULT_FRAME_POLICY

    @classmethod
    def from_archive(cls, settings):
        return cls(**dict(settings, raw_frame_policy=archived_frame_policy(settings)))

    def __post_init__(self):
        validate_frame_policy(self.raw_frame_policy)
        if isinstance(self.numerical,dict):
            object.__setattr__(self,'numerical',Config(**self.numerical))
        c=self.numerical
        if self.measurement_scan not in ('fixed', 'adaptive_pyemittance'):
            raise ValueError('Unknown independent measurement scan protocol')
        if self.measurement_scan == 'adaptive_pyemittance' and c.scan_backend != 'adaptive_pyemittance':
            raise ValueError('Adaptive measurements require the matching virtual scan backend')
        if c.ict1 is not None or c.ict2 is not None:
            raise ValueError('Resolve experiment charge limits from baseline settings, not numerical config')
        if c.query_budget < 2*self.scan_budget('x')+c.initial_queries:
            raise ValueError('Total budget must cover baseline, initialization and independent verification')
        if not math.isfinite(self.max_minutes) or self.max_minutes<=0 or not math.isfinite(self.charge_noise_floor_nc) or self.charge_noise_floor_nc<=0:
            raise ValueError('Positive time budget and charge noise floor required')
        if type(self.max_consecutive_measurement_failures) is not int or self.max_consecutive_measurement_failures<1:
            raise ValueError('Positive consecutive measurement failure limit required')
        settings=json.loads(self.charge_settings_json)
        if not isinstance(settings,dict) or set(settings)-{'ict1','ict2'} or ('ict2' in settings and 'ict1' not in settings):
            raise ValueError('Charge settings must enable ICT1 before ICT2')
        if settings and c.information_estimator!='mixture_marginal':
            raise ValueError('Charge-constrained experiments require joint mixture information')
        for name,setting in settings.items():
            constraint=ChargeConstraint.from_settings(setting)
            if constraint.element_id != {'ict1':'ICT01','ict2':'ICT02'}[name] or constraint.channel!='charge':
                raise ValueError('Charge monitor identity differs from constraint')
            if str(setting.get('unit','')).lower()!='nc':
                raise ValueError('Charge windows must use nC')
            count,minimum=setting.get('sample_count'),setting.get('minimum_samples',3)
            if type(count) is not int or type(minimum) is not int or not 3<=minimum<=count:
                raise ValueError('Charge windows require at least three samples')
            if not 0<float(setting.get('minimum_valid_fraction',.8))<=1:
                raise ValueError('Invalid charge window coverage requirement')
            scatter=setting.get('repeat_window_sd_nc',0.)
            if isinstance(scatter,bool) or not isinstance(scatter,(int,float)) or not math.isfinite(scatter) or scatter<0:
                raise ValueError('Charge repeat-window standard deviation must be finite and nonnegative')
        object.__setattr__(self,'charge_settings_json',json.dumps(settings,sort_keys=True,allow_nan=False))

    @property
    def charge_settings(self):
        return json.loads(self.charge_settings_json)

    def scan_budget(self, target):
        if self.measurement_scan == 'fixed':
            return self.numerical.virtual_scan_points
        from .algorithms.multipoint_bax.adaptive_scan import COARSE_POINTS, FINE_POINTS
        return COARSE_POINTS+FINE_POINTS*(2 if target == 'xy' else 1)

    @property
    def fingerprint(self):
        return fingerprint(asdict(self))


def point_widths(result, planes, noise_floor_mm):
    """Mean width and repeatability SEM from the shared image-fit frames.

    This intentionally uses width samples, not the legacy mean squared width.
    A calibrated configured noise floor prevents identical frames giving zero
    training error. Image freshness metadata is retained without upgrading it.
    """
    frames=result.frames
    if len(frames)<3:
        raise MeasurementRejected('At least three image frames are required')
    widths,errors={},{}
    for plane in planes:
        values=np.array([r.get('sig'+plane,np.nan) for r in frames],dtype=float)
        if not np.all(np.isfinite(values)&(values>0)):
            raise MeasurementRejected(f'{plane.upper()} image width is missing or invalid')
        for index, frame in enumerate(frames, start=1):
            quality=frame.get('quality',{}).get(plane,{})
            if not quality.get('usable',False):
                reason=quality.get('status','quality unavailable').replace('_',' ')
                raise MeasurementRejected(f'{plane.upper()} image frame {index}: {reason}',
                                          dict(metadata=result.to_dict()))
        widths[plane]=float(values.mean())
        errors[plane]=max(noise_floor_mm,float(values.std(ddof=1)/np.sqrt(len(values))))
    return dict(widths_mm=widths,errors_mm=errors,metadata=result.to_dict())


def validate_verification_outcome(data):
    """Check a finished scan's outcome and return its historical improvement."""
    baseline,verification = data['baseline_fit'],data['verification_fit']
    feasible = all(s['passed'] for s in data['verification_charge'].values())
    if baseline is None or verification is None or (data['status']=='completed')!=feasible:
        raise ValueError('Stored outcome disagrees with independent verification')
    improved = feasible and verification<baseline
    confirmed = data['confirmed_improvement']
    if confirmed!=improved:
        # A later failed device action clears application eligibility. It does
        # not change the completed scans or their recorded charge decisions.
        revoked = improved and confirmed is False and any(
            action.get('kind') in ('apply','restore') and action.get('state')=='failed'
            for action in data['actions'])
        if not revoked:
            raise ValueError('Stored outcome disagrees with independent verification')
    return improved


def charge_window_error(summaries):
    details = [f"{name.upper()}: {summary.get('error') or 'Invalid charge samples'}"
               for name,summary in summaries.items() if summary['status'] != 'valid']
    if details:
        return 'Required charge window is invalid · ' + ' · '.join(details)
    return None


class MultipointExperiment:
    filename='multipoint_experiment.json'
    schema='half_multipoint_experiment_v1'

    def __init__(self, config, objective, machine, run_dir, *, physics_prior=None,
                 progress=None, clock=time.monotonic, control_lease=None):
        self.config,self.objective,self.machine=config,objective,machine
        self.domain=objective.domain
        if config.numerical.query_budget < 2*config.scan_budget(self.domain.target)+config.numerical.initial_queries:
            raise ValueError('Total budget must cover both independent scans and initialization for the target')
        # Validate model/scan identity without fitting or touching a device.
        MultipointBAX(self.domain,objective,config.numerical,physics_prior=physics_prior)
        self.physics_prior=physics_prior
        self.run_dir=Path(run_dir)
        self.progress,self.clock,self.control_lease=progress,clock,control_lease
        self.pause_requested,self.cancelled=Event(),Event()
        self.status,self.error,self.restoration_status='ready',None,'not_required'
        self.phase='baseline'
        self.initial=self.core=self.recommendation=None
        self.baseline_fit=self.verification_fit=None
        self.baseline_charge,self.verification_charge={},{}
        self.use_charge_baseline = bool(config.charge_settings) and config.numerical.scan_backend == 'fixed'
        self.scan_summaries={}
        self.confirmed_improvement=False
        self.records,self.actions=[],[]
        self.elapsed_seconds=0.
        self._started=None
        self._content=None

    @property
    def path(self):return self.run_dir/self.filename

    def elapsed(self):
        return self.elapsed_seconds+(0. if self._started is None else max(0.,self.clock()-self._started))

    def request_pause(self):self.pause_requested.set()
    def request_cancel(self):self.cancelled.set()

    def check(self):
        if self.cancelled.is_set():raise ExperimentInterrupted('cancelled')
        if self.pause_requested.is_set():raise ExperimentInterrupted('paused')
        if self.elapsed()>=self.config.max_minutes*60:raise ExperimentInterrupted('time_budget_exhausted')

    def payload(self):
        return dict(schema=self.schema,config=asdict(self.config),config_fingerprint=self.config.fingerprint,
            domain=asdict(self.domain),objective_fingerprint=self.objective.fingerprint,
            machine_fingerprint=self.machine.fingerprint,
            physics_prior=None if self.physics_prior is None else self.physics_prior.to_dict(),
            physics_prior_fingerprint=None if self.physics_prior is None else self.physics_prior.fingerprint,
            initial=self.initial,core=None if self.core is None else self.core.to_checkpoint(),
            records=self.records,actions=self.actions,recommendation=self.recommendation,
            baseline_fit=self.baseline_fit,verification_fit=self.verification_fit,
            baseline_charge=self.baseline_charge,verification_charge=self.verification_charge,
            use_charge_baseline=self.use_charge_baseline,
            scan_summaries=self.scan_summaries,
            confirmed_improvement=self.confirmed_improvement,status=self.status,phase=self.phase,error=self.error,
            restoration_status=self.restoration_status,elapsed_seconds=self.elapsed(),
            cost=dict(attempted_points=len(self.records),total_budget=self.config.numerical.query_budget))

    def save(self):
        self.run_dir.mkdir(parents=True,exist_ok=True)
        temporary=self.path.with_suffix('.tmp')
        with temporary.open('w') as stream:
            json.dump(self.payload(),stream,allow_nan=False,indent=2,sort_keys=True)
            stream.flush();os.fsync(stream.fileno())
        temporary.replace(self.path)
        self._content=self.path.read_bytes()

    def emit(self):
        if self.progress:self.progress(copy.deepcopy(self.payload()))

    @contextmanager
    def exclusive(self):
        from half_linac.src.shared.machine_profile.control_lock import MachineControlLock
        self.run_dir.mkdir(parents=True,exist_ok=True)
        with (self.run_dir/'.workflow.lock').open('a+') as stream:
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                if (self.path.read_bytes() if self.path.exists() else None)!=self._content:
                    raise ValueError('Run changed; load its checkpoint before continuing')
                expected=emittance_lock(self.machine.machine_id,self.machine.backend)
                inherited=self.control_lease
                if inherited is not None and (not isinstance(inherited,MachineControlLock)
                        or inherited.path!=expected.path or inherited._stream is None):
                    raise RuntimeError('A matching held emittance lease is required')
                with (expected if inherited is None else nullcontext(inherited)):
                    yield
            finally:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

    def _charge(self, measurement):
        summaries,values,errors={},{},{}
        windows=measurement.get('charge_windows',{})
        for name,settings in self.config.charge_settings.items():
            window=windows.get(name)
            if not isinstance(window,dict) or not window.get('completed'):
                summaries[name]=dict(status='invalid',error='Missing or incomplete stable charge window')
                continue
            summary=scan_charge_summary(settings,[window])
            summaries[name]=summary
            if summary['status']=='valid':
                values[name]=summary['value']
                errors[name]=max(self.config.charge_noise_floor_nc,settings.get('repeat_window_sd_nc',0.),
                                 summary['standard_error_nc'])
        return summaries,values,errors

    def _commit(self, record):
        if record['phase']!='search':return
        measurement=record.get('measurement',{})
        _,charges,errors=self._charge(measurement)
        if record['state']=='observed':
            observation=Observation(record['measurement_id'],record['current_a'],record['k1'],
                measurement['widths_mm'],measurement.get('errors_mm'),charges,errors)
            if record['measurement_id'] in self.core._ids:
                stored=next((o for o in self.core.observations if o.measurement_id==record['measurement_id']),None)
                if stored!=observation:raise ValueError('Measurement journal disagrees with numerical observations')
                return
            self.core.observe(observation)
        else:
            if record['measurement_id'] in self.core._ids:
                stored=next((r for r in self.core.failures if r['measurement_id']==record['measurement_id']),None)
                if (stored is None or tuple(stored['current_a'])!=tuple(record['current_a']) or stored['k1']!=record['k1']
                        or stored.get('charges_nc',{})!=charges or stored.get('charge_errors_nc',{})!=errors):
                    raise ValueError('Measurement journal disagrees with numerical failures')
                return
            self.core.record_failure(record['measurement_id'],record['current_a'],record['k1'],
                record.get('error','Interrupted measurement'),charges_nc=charges,charge_errors_nc=errors)

    def _point(self, current, k1, phase, index=None, *, scan_request=None):
        self.check()
        if len(self.records)>=self.config.numerical.query_budget:
            raise ExperimentInterrupted('measurement_budget_exhausted')
        self.domain.normalize(current,k1)
        record=dict(measurement_id=f'point-{len(self.records)}',current_a=list(current),k1=float(k1),
                    phase=phase,scan_index=index,state='pending')
        if scan_request is not None:
            record['scan_request']=asdict(scan_request)
        self.records.append(record)
        self.restoration_status='pending'
        self.status=phase
        self.save()  # A crash from here is a billed, possibly executed operation.
        try:
            self.emit();self.check()
            started_at=time.time()
            try:
                archive = self.run_dir if keep_raw_frames(self.config.raw_frame_policy, phase) else None
                measurement=self.machine.acquire(current,k1,record['measurement_id'],self.check,archive)
            finally:
                finished_at=time.time()
                if finished_at>started_at:
                    record['acquisition_interval_s']=[started_at,finished_at]
            record['measurement']=measurement
            summaries,charges,errors=self._charge(measurement)
            record['charge']=summaries
            if error := charge_window_error(summaries):
                raise RuntimeError(error)
            Observation(record['measurement_id'],current,k1,measurement['widths_mm'],
                        measurement.get('errors_mm'),charges,errors)
            if any(p not in measurement['widths_mm'] for p in self.domain.planes):
                raise MeasurementRejected('Missing target plane',measurement)
            record['state']='observed'
        except MeasurementRejected as error:
            record.update(state='failed',error=str(error),measurement=error.measurement)
        except BaseException as error:
            if hasattr(error,'measurement'):record['measurement']=error.measurement
            record.update(state='interrupted' if isinstance(error,ExperimentInterrupted) else 'failed',error=str(error))
            self.save()
            if phase=='search':self._commit(record)
            self.save()
            raise
        summaries,_,_=self._charge(record.get('measurement',{}))
        record['charge']=summaries
        if error := charge_window_error(summaries):
            record.update(state='failed',error=error)
            self.save()
            if phase=='search':self._commit(record)
            self.save()
            raise RuntimeError(error)
        self.save()  # Measurement is durable independently of the numerical commit.
        if phase=='search':self._commit(record)
        self.save()
        self.emit()
        return record

    def _scan(self, phase, current):
        if self.config.measurement_scan == 'adaptive_pyemittance':
            return self._adaptive_scan(phase, current)
        n=len(self.objective.k1)
        accepted={r['scan_index']:r for r in self.records if r['phase']==phase and r['state']=='observed'}
        for index,k1 in enumerate(self.objective.k1):
            if index not in accepted:
                record=self._point(current,k1,phase,index)
                if record['state']!='observed':
                    raise ExperimentInterrupted.at_measurement(f'{phase}_measurement_failed',record)
                accepted[index]=record
        if set(accepted)!=set(range(n)):raise ValueError('Malformed scan records')
        records=[accepted[i] for i in range(n)]
        fit=self._fit_fixed_scan(records)
        if fit is None:raise ExperimentInterrupted(f'{phase}_fit_failed')
        return float(fit),self._scan_charge(phase,records)

    def _fit_fixed_scan(self,records):
        return self.objective.reconstruct({p:[r['measurement']['widths_mm'][p] for r in records]
                                           for p in self.domain.planes})

    def _scan_charge(self,phase,records):
        charge={}
        for name,settings in self.config.charge_settings.items():
            windows=[r['measurement']['charge_windows'].get(name,{}) for r in records]
            if not all(w.get('completed') for w in windows):
                raise ExperimentInterrupted(f'{phase}_charge_failed')
            summary=scan_charge_summary(settings,windows)
            if summary['status']!='valid':
                raise ExperimentInterrupted(f'{phase}_charge_failed')
            charge[name]=summary
        return charge

    def replay_measurement_scan(self, phase, current):
        """Rebuild an adaptive scan from durable observations, without device I/O."""
        if self.config.measurement_scan != 'adaptive_pyemittance':
            raise ValueError('This experiment has a fixed independent scan')
        normalized=self.domain.normalize(current, self.domain.k1_bounds[0])[:-1]
        scan=self.objective.measurement_scan(normalized)
        for record in (r for r in self.records if r['phase']==phase):
            request=scan.next_request()
            if (request is None or record['scan_index']!=request.index
                    or record['k1']!=request.k1
                    or fingerprint(record.get('scan_request'))!=fingerprint(asdict(request))
                    or tuple(record['current_a'])!=request.current):
                raise ValueError('Measurement does not match the adaptive scan plan')
            if record['state']=='observed':
                scan.observe(request, record['measurement']['widths_mm'])
                if scan.summary()['status']=='measurement_failed':
                    raise ValueError('Observed scan record has invalid widths')
            else:
                scan.observe(request, error=record.get('error') or 'Interrupted measurement')
        return scan

    def _adaptive_scan(self, phase, current):
        scan=self.replay_measurement_scan(phase, current)
        while (request:=scan.next_request()) is not None:
            try:
                self._point(request.current,request.k1,phase,request.index,scan_request=request)
            finally:
                # Rebuild from the authoritative journal, including any billed
                # intent that failed before a numerical scan commit.
                scan=self.replay_measurement_scan(phase,current)
                self.scan_summaries[phase]=scan.summary()
                self.save()
        summary=scan.summary()
        self.scan_summaries[phase]=summary
        records=[r for r in self.records if r['phase']==phase]
        if summary['status']=='measurement_failed':
            raise ExperimentInterrupted.at_measurement(f'{phase}_measurement_failed',records[-1])
        if summary['status']!='complete':
            raise ExperimentInterrupted(f'{phase}_fit_failed')
        return summary['emittance_mm_mrad'],self._scan_charge(phase,records)

    def _charge_baseline(self):
        if not self.use_charge_baseline:
            return None
        records = [r for r in self.records if r['phase'] == 'baseline' and r['state'] == 'observed']
        if [r['scan_index'] for r in records] != list(range(len(self.objective.k1))):
            raise ValueError('Incomplete baseline charge scan')
        windows = [self._charge(r['measurement']) for r in records]
        if any(summary != record['charge'] or charge_window_error(summary)
               for (summary, _, _), record in zip(windows, records)):
            raise ValueError('Baseline charge window disagrees with raw readings')
        if self._scan_charge('baseline', records) != self.baseline_charge:
            raise ValueError('Baseline charge summary disagrees with raw readings')
        values = {name: summary['value'] for name, summary in self.baseline_charge.items()}
        errors = {name: baseline_mean_error([q[name] for _, q, _ in windows],
                                            [err[name] for _, _, err in windows])
                  for name in values}
        return ChargeBaseline(self.initial['current_a'], values, errors)

    def _resolved_config(self):
        limits={}
        below_minimum = []
        for name,settings in self.config.charge_settings.items():
            baseline=self.baseline_charge[name]['value']
            if baseline<=0:
                raise ValueError(f'Baseline {name.upper()} charge must be positive ({baseline:.6g} nC).')
            minimum=ChargeConstraint.from_settings(settings).minimum_at(baseline)
            if baseline<minimum:
                below_minimum.append(f'Baseline {name.upper()} charge {baseline:.6g} nC is below {minimum:.6g} nC.')
                continue
            # Predict one future window, not the much more precise full-scan mean.
            window_errors=[r['charge'][name]['standard_error_nc'] for r in self.records
                           if r['phase']=='baseline' and r['state']=='observed']
            limits[name]=ChargeLimit(minimum,max(self.config.charge_noise_floor_nc,settings.get('repeat_window_sd_nc',0.),
                                                 float(np.median(window_errors))))
        if below_minimum:
            raise ExperimentInterrupted('baseline_charge_below_limit',detail=' '.join(below_minimum))
        remaining=self.config.numerical.query_budget-len([r for r in self.records if r['phase']=='baseline'])-self.config.scan_budget(self.domain.target)
        if remaining<self.config.numerical.initial_queries:raise ExperimentInterrupted('insufficient_search_budget')
        return replace(self.config.numerical,query_budget=remaining,**limits)

    def _restore(self):
        self.machine.restore(self.initial)
        getattr(self.machine,'verify_restored',self.machine.verify_snapshot)(self.initial)
        self.restoration_status='succeeded'

    def run(self):
        """Explicit start/resume authorizes this run's bounded measurements."""
        require_offline_prior(self.physics_prior, self.machine.backend)
        with self.exclusive():
            if self.status=='completed':return self.payload()
            if self.initial is not None and self.restoration_status not in ('succeeded','not_required'):
                raise RuntimeError('Recover the initial device settings before resuming')
            if getattr(self.machine,'recovery_only',False):raise RuntimeError('Restore-only device handle')
            if getattr(self.machine,'operating_conditions_required',False):
                raise RuntimeError('Legacy physics archive is view/restore only; export a prior with operating conditions')
            self._started=self.clock()
            self.error=None
            try:
                self.check()
                if self.initial is None:
                    self.initial=copy.deepcopy(self.machine.snapshot())
                    self.domain.normalize(self.initial['current_a'],sum(self.domain.k1_bounds)/2)
                else:self.machine.verify_snapshot(self.initial)
                self.machine.prepare(self.initial,self.run_dir)
                self.save()
                if self.baseline_fit is None:
                    self.phase='baseline'
                    self.baseline_fit,self.baseline_charge=self._scan('baseline',self.initial['current_a'])
                    self.save()
                if self.core is None:
                    self.core = MultipointBAX(self.domain, self.objective, self._resolved_config(),
                                              physics_prior=self.physics_prior, charge_baseline=self._charge_baseline())
                    self.save()
                self.phase='search'
                while self.recommendation is None and self.core.attempts<self.core.config.query_budget:
                    self.check();self.status='selecting';self.emit()
                    suggestion=self.core.propose()
                    self.check()
                    if suggestion.status!='ready':
                        self.actions.append(dict(kind='search_stop',status=suggestion.status,diagnostics=suggestion.diagnostics))
                        break
                    self._point(suggestion.current_a,suggestion.k1,'search')
                    recent=[r for r in self.records if r['phase']=='search'][-self.config.max_consecutive_measurement_failures:]
                    if len(recent)==self.config.max_consecutive_measurement_failures and all(r['state']!='observed' for r in recent):
                        raise ExperimentInterrupted.at_measurement('repeated_measurement_failures',recent[-1])
                if self.recommendation is None:
                    self.recommendation=asdict(self.core.recommend());self.save()
                if self.recommendation['current_a'] is None:
                    raise ExperimentInterrupted(self.recommendation['status'])
                self.phase='verification'
                self.verification_fit,self.verification_charge=self._scan('verification',self.recommendation['current_a'])
                feasible=True
                for name,summary in self.verification_charge.items():
                    summary['minimum_nc']=self.core.charge_limits[name].minimum_nc
                    summary['passed']=summary['value']>=summary['minimum_nc']
                    feasible &= summary['passed']
                self.confirmed_improvement=bool(feasible and self.verification_fit<self.baseline_fit)
                self.status='completed' if feasible else 'verification_charge_failed'
            except ExperimentInterrupted as error:self.status,self.error=str(error),error.detail
            except Exception as error:self.status,self.error='failed',str(error)
            finally:
                if self.initial is not None and self.restoration_status=='pending':
                    try:self._restore()
                    except Exception as error:
                        self.status,self.error,self.restoration_status='restore_failed',str(error),'failed'
                        self.confirmed_improvement=False
                self.elapsed_seconds=self.elapsed();self._started=None
                self.pause_requested.clear()
                self.save();self.emit()
            return self.payload()

    def _check_apply_evidence(self):
        if self.core is None or self.recommendation is None or self.recommendation.get('current_a') is None:
            raise ValueError('Archived verification has no recommendation or numerical limits')
        fits={}
        for phase,current in (('baseline',self.initial['current_a']),
                              ('verification',self.recommendation['current_a'])):
            records=[r for r in self.records if r['phase']==phase and r['state']=='observed']
            if self.config.measurement_scan=='adaptive_pyemittance':
                summary=self.replay_measurement_scan(phase,current).summary()
                fit=summary['emittance_mm_mrad'] if summary['status']=='complete' else None
            else:
                records.sort(key=lambda r:r['scan_index'])
                if (len(records)!=len(self.objective.k1)
                        or any(r['scan_index']!=i or r['k1']!=k1 or tuple(r['current_a'])!=tuple(current)
                               for i,(r,k1) in enumerate(zip(records,self.objective.k1)))):
                    raise ValueError(f'Archived {phase} does not match the frozen scan')
                fit=self._fit_fixed_scan(records)
            stored_fit=getattr(self,phase+'_fit')
            if fit is None or stored_fit is None or not math.isclose(fit,stored_fit,rel_tol=1e-10,abs_tol=1e-12):
                raise ValueError(f'Archived {phase} emittance differs from its measurements')
            fits[phase]=fit
            try:
                charge=self._scan_charge(phase,records)
            except ExperimentInterrupted as error:
                raise ValueError(f'Archived {phase} charge windows are invalid') from error
            if phase=='verification':
                for name,summary in charge.items():
                    minimum=self.core.charge_limits[name].minimum_nc
                    if summary['value']<minimum:
                        raise ValueError('Archived verification charge is below its minimum')
                    summary.update(minimum_nc=minimum,passed=True)
            if charge!=getattr(self,phase+'_charge'):
                raise ValueError(f'Archived {phase} charge differs from its measurements')
        if fits['verification']>=fits['baseline']:
            raise ValueError('Archived verification does not demonstrate an improvement')

    def manual_move(self, *, apply_verified=False):
        """Explicit recovery or application; optimization never leaves a new setting."""
        if apply_verified:
            require_offline_prior(self.physics_prior, self.machine.backend)
        with self.exclusive():
            if self.initial is None:raise ValueError('No saved initial device state')
            if apply_verified and getattr(self.machine,'operating_conditions_required',False):
                raise RuntimeError('Legacy physics archive is view/restore only; export a prior with operating conditions')
            if apply_verified and (not self.confirmed_improvement or self.restoration_status!='succeeded'
                                   or getattr(self.machine,'recovery_only',False)):
                raise ValueError('No verified improvement can be applied')
            if apply_verified:
                self._check_apply_evidence()
            action=dict(kind='apply' if apply_verified else 'restore',state='pending')
            self.actions.append(action)
            previous_restoration = self.restoration_status
            motion_requested = False
            try:
                self.machine.prepare(self.initial,self.run_dir)
                if apply_verified:
                    self.machine.verify_snapshot(self.initial)
                self.restoration_status='pending'
                self.save()  # Record the intent before the first possible device write.
                motion_requested = True
                if apply_verified:
                    self.machine.apply_current(self.recommendation['current_a'],lambda:None)
                    expected=copy.deepcopy(self.initial)
                    expected['current_a']=list(self.recommendation['current_a'])
                    self.machine.verify_snapshot(expected)
                    if self.config.charge_settings:
                        windows=self.machine.acquire_charge(self.recommendation['current_a'],self.initial['scan_k1'],lambda:None)
                        summaries,values,_=self._charge(dict(charge_windows=windows))
                        action['charge']=summaries
                        if error := charge_window_error(summaries):
                            raise ValueError(f'Applied workpoint failed charge verification · {error}')
                        below = [f'{name.upper()} charge {values[name]:.6g} nC is below {limit.minimum_nc:.6g} nC'
                                 for name,limit in self.core.charge_limits.items() if values[name]<limit.minimum_nc]
                        if below:
                            raise ValueError('Applied workpoint failed charge verification · '+' · '.join(below))
                    self.restoration_status='not_at_initial'
                else:
                    self._restore()
                    if self.status in ('restore_failed','recovery_required'):self.status,self.error='paused',None
                action['state']='completed'
            except Exception as error:
                action.update(state='failed',error=str(error));self.confirmed_improvement=False
                if motion_requested:
                    try:self._restore()
                    except Exception as restore_error:
                        self.status,self.error,self.restoration_status='restore_failed',str(restore_error),'failed'
                else:
                    self.restoration_status = previous_restoration
                raise
            finally:self.save();self.emit()
            return self.payload()

    @classmethod
    def load(cls, config, objective, machine, run_dir, *, physics_prior=None, **kwargs):
        path=Path(run_dir)/cls.filename
        content=path.read_bytes();data=json.loads(content)
        stored_config = ExperimentConfig.from_archive(data['config'])
        if (data.get('schema')!=cls.schema or data['config_fingerprint']!=fingerprint(data['config']) or stored_config!=config
                or fingerprint(data['domain'])!=fingerprint(asdict(objective.domain))
                or data['objective_fingerprint']!=objective.fingerprint or data['machine_fingerprint']!=machine.fingerprint):
            raise ValueError('Experiment configuration, transport or device identity changed')
        stored=data.get('physics_prior')
        if stored is not None:
            archived=load_physics_prior(stored)
            if archived.fingerprint!=data['physics_prior_fingerprint'] or (physics_prior is not None and physics_prior.fingerprint!=archived.fingerprint):
                raise ValueError('Physics prior identity changed')
            physics_prior=archived
        elif physics_prior is not None or data.get('physics_prior_fingerprint') is not None:
            raise ValueError('Physics prior missing from experiment')
        obj=cls(config,objective,machine,run_dir,physics_prior=physics_prior,**kwargs)
        # Archives created before charge-only baselines must resume with their
        # original training policy, including runs paused during the first scan.
        use_baseline = data.get('use_charge_baseline', False)
        if type(use_baseline) is not bool or (use_baseline and not obj.use_charge_baseline):
            raise ValueError('Invalid baseline charge policy')
        obj.use_charge_baseline = use_baseline
        for name in ('initial','records','actions','recommendation','baseline_fit','verification_fit','baseline_charge',
                     'verification_charge','confirmed_improvement','status','phase','error','restoration_status','elapsed_seconds'):
            setattr(obj,name,data[name])
        obj.scan_summaries=copy.deepcopy(data.get('scan_summaries',{}))
        if len(obj.records)>config.numerical.query_budget or len({r['measurement_id'] for r in obj.records})!=len(obj.records):
            raise ValueError('Invalid experiment measurement accounting')
        for record in obj.records:
            obj.domain.normalize(record['current_a'],record['k1'])
            if record['phase'] not in ('baseline','search','verification') or record['state'] not in ('pending','observed','failed','interrupted'):
                raise ValueError('Unknown measurement phase/state')
            if record['phase']!='search':
                index=record['scan_index']
                if type(index) is not int or not 0<=index<config.scan_budget(obj.domain.target):
                    raise ValueError('Invalid independent scan index')
                if config.measurement_scan=='fixed' and record['k1']!=objective.k1[index]:
                    raise ValueError('Measurement does not match frozen verification grid')
                expected=(obj.initial['current_a'] if record['phase']=='baseline' else
                          None if obj.recommendation is None else obj.recommendation['current_a'])
                if expected is None or (config.measurement_scan=='fixed' and tuple(record['current_a'])!=tuple(expected)):
                    raise ValueError('Scan current differs from its baseline/recommendation')
        if config.measurement_scan=='adaptive_pyemittance':
            for phase,current in (('baseline',None if obj.initial is None else obj.initial['current_a']),
                                  ('verification',None if obj.recommendation is None else obj.recommendation['current_a'])):
                if current is None:
                    continue
                summary=obj.replay_measurement_scan(phase,current).summary()
                stored=getattr(obj,phase+'_fit')
                if stored is not None and (summary['status']!='complete' or
                        not math.isclose(stored,summary['emittance_mm_mrad'],rel_tol=1e-10,abs_tol=1e-12)):
                    raise ValueError('Stored emittance disagrees with adaptive scan observations')
                obj.scan_summaries[phase]=summary
        if data['core'] is not None:
            obj.core=MultipointBAX.from_checkpoint(objective,data['core'],physics_prior=physics_prior)
            if obj.core.charge_baseline != obj._charge_baseline():
                raise ValueError('Numerical charge baseline disagrees with archived scan')
            if obj.core.config!=obj._resolved_config():raise ValueError('Numerical and experiment charge/budget settings disagree')
            if not obj.core._ids.issubset({r['measurement_id'] for r in obj.records if r['phase']=='search'}):
                raise ValueError('Numerical model contains unjournaled or verification measurements')
        if config.measurement_scan=='adaptive_pyemittance':
            for phase in ('baseline','verification'):
                if getattr(obj,phase+'_fit') is None:
                    continue
                records=[r for r in obj.records if r['phase']==phase]
                saved=getattr(obj,phase+'_charge')
                if set(saved)!=set(config.charge_settings):
                    raise ValueError('Stored charge monitors disagree with scan settings')
                for name,settings in config.charge_settings.items():
                    actual=scan_charge_summary(settings,[r['measurement']['charge_windows'][name] for r in records])
                    expected=dict(saved[name])
                    if phase=='verification':
                        if obj.core is None:raise ValueError('Verification has no numerical charge limits')
                        minimum=expected.pop('minimum_nc',None)
                        passed=expected.pop('passed',None)
                        if minimum!=obj.core.charge_limits[name].minimum_nc or passed!=(actual['value']>=minimum):
                            raise ValueError('Stored verification charge decision differs from its threshold')
                    if expected!=actual or actual['status']!='valid':
                        raise ValueError('Stored charge summary disagrees with raw scan windows')
            if obj.status in ('completed','verification_charge_failed'):
                validate_verification_outcome(data)
        for record in obj.records:
            if record['state']=='pending':record.update(state='interrupted',error='Process interrupted before measurement commit')
            if record['phase']=='search' and obj.core is not None:obj._commit(record)
        for action in obj.actions:
            if action.get('state')=='pending':action['state']='interrupted'
        if obj.initial is not None and obj.restoration_status not in ('succeeded','not_required'):
            obj.status='recovery_required';obj.confirmed_improvement=False
        obj._content=content
        return obj
