"""Declared model operating conditions, resolved through existing machine channels."""
from copy import deepcopy
import math

SCHEMA = 'half_multipoint_operating_conditions_v1'


def validate_conditions(spec):
    if (not isinstance(spec, dict) or set(spec) != {'schema', 'source', 'checks'}
            or spec['schema'] != SCHEMA or not isinstance(spec['source'], str) or not spec['source'].strip()
            or not isinstance(spec['checks'], list)):
        raise ValueError('Declare operating conditions with schema, source and checks')
    result, seen = deepcopy(spec), set()
    required = {'element_id', 'channel', 'value', 'absolute_tolerance', 'units'}
    for check in result['checks']:
        if not isinstance(check, dict) or not required <= set(check) or set(check)-required-{'period'}:
            raise ValueError('Invalid operating condition fields')
        if any(not isinstance(check[k], str) or not check[k].strip() for k in ('element_id', 'channel')):
            raise ValueError('Operating conditions require logical element/channel names')
        if check['units'] != 'native_pv':
            raise ValueError('Operating condition values and tolerances must use native_pv units')
        key = (check['element_id'], check['channel'])
        if key in seen:
            raise ValueError('Duplicate operating condition')
        seen.add(key)
        for name in ('value', 'absolute_tolerance', 'period'):
            if name in check:
                value = check[name]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError('Operating condition values must be finite numbers')
        if check['absolute_tolerance'] < 0:
            raise ValueError('Operating condition tolerance must be nonnegative')
        if 'period' in check and (check['period'] <= 0 or check['absolute_tolerance'] >= check['period']/2):
            raise ValueError('Periodic checks require a positive period and tolerance below half a period')
    result['checks'].sort(key=lambda c: (c['element_id'], c['channel']))
    return result


def resolve_conditions(context, spec, moving_elements):
    """Pure configuration lookup: no PV reads, writes, or inferred channel names."""
    from half_linac.src.shared.machine_profile import resolve_channel
    spec = validate_conditions(spec)
    if not spec['checks']:
        raise ValueError('A machine experiment needs nonempty fixed operating condition checks')
    moving_pvs = set()
    for name in moving_elements:
        element = context.profile.get_element(name)
        for channels in element.channels.values():
            if context.control_backend.name in channels:
                moving_pvs.add(channels[context.control_backend.name])
    bindings, seen = [], set()
    for check in spec['checks']:
        name, channel = check['element_id'], check['channel']
        pv = resolve_channel(context, name, channel)
        if name in moving_elements or pv in moving_pvs:
            raise ValueError('A tuning or scan device cannot also be a fixed operating condition')
        if pv in seen:
            raise ValueError('Operating condition aliases resolve to a duplicate PV')
        seen.add(pv)
        bindings.append(dict(element_id=name, channel=channel, pv=pv))
    return dict(spec=spec, bindings=bindings)


def check_conditions(bound, read):
    values = {}
    for check, binding in zip(bound['spec']['checks'], bound['bindings']):
        actual = float(read(binding['pv']))
        delta = actual-check['value']
        if 'period' in check:
            period = check['period']
            delta = (delta+period/2) % period-period/2
        if not math.isfinite(actual) or not math.isfinite(delta) or abs(delta) > check['absolute_tolerance']:
            raise RuntimeError(f'Operating condition changed: {check["element_id"]}.{check["channel"]} '
                               f'expected {check["value"]} ± {check["absolute_tolerance"]}, read {actual} (native PV units)')
        values[binding['pv']] = actual
    return values
