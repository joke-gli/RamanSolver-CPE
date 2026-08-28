"""High-performance Raman amplifier solver with MATLAB-compatible numerics."""

from .config import NoiseConfig, SolverConfig
from .models import NoiseResult, PumpConfiguration, SimulationResult
from .solver import RamanSolver

__all__ = [
    "NoiseConfig",
    "NoiseResult",
    "PumpConfiguration",
    "RamanSolver",
    "SimulationResult",
    "SolverConfig",
]
__version__ = "0.3.0"
