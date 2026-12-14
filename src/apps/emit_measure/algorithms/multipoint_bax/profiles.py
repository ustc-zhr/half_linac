"""Named, paired experiment settings; no claim of an exact paper implementation."""
from dataclasses import replace

from .types import Config

PAPER_URL = 'https://arxiv.org/html/2209.04587v5'
PROTOCOLS = ('local_fixed', 'paper_v5_adapted')


def experiment_config(protocol='local_fixed', *, base=None, **overrides):
    if protocol not in PROTOCOLS:
        raise ValueError('Unknown continuous BAX experiment protocol')
    config = replace(base or Config(), **overrides)
    if protocol == 'paper_v5_adapted':
        config = replace(config, initial_queries=10, initial_design='random',
                         scan_backend='adaptive_pyemittance', max_relative_emittance_error=.7,
                         width_noise_mode='fixed')
    return config
