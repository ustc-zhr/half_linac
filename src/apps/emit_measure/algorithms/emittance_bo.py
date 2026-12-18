"""BO entry point shared by the emittance GUI and standalone benchmarks."""

from .emittance_constrained_bo import optimize_bo as optimize_currents

__all__ = ["optimize_currents"]
