"""Raw image retention for optimization runs. Numeric samples are always kept."""

DEFAULT_FRAME_POLICY = 'scans'
FRAME_POLICIES = {
    'none': 'None',
    'scans': 'Baseline + verification',
    'all': 'All points',
}


def validate_frame_policy(policy):
    if not isinstance(policy, str) or policy not in FRAME_POLICIES:
        raise ValueError('Unknown raw frame policy')
    return policy


def archived_frame_policy(settings):
    # Runs created before the selector was introduced always stored every frame.
    return validate_frame_policy(settings.get('raw_frame_policy', 'all'))


def keep_raw_frames(policy, phase):
    return policy == 'all' or (policy == 'scans' and phase in ('baseline', 'verification'))


def frame_policy_selector():
    from PyQt5.QtWidgets import QComboBox

    selector = QComboBox()
    for key, label in FRAME_POLICIES.items():
        selector.addItem(label, key)
    selector.setCurrentIndex(selector.findData(DEFAULT_FRAME_POLICY))
    selector.setToolTip(
        'Choose which original camera images to save for this optimization. '
        'All options keep beam sizes, errors, charge readings and optimizer history. '
        'Separate noise measurements keep their own images.')
    return selector
