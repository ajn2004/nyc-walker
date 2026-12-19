"""Walking experiments on a synthetic Manhattan grid."""
from .comparison import paired_trials, speed_sweep
from .experiment import Study, compare_paths, rank_routes
from .grid import AVENUES, STREETS, Corner, Trip
from .model import Model
from .pedestrian import (PedestrianModel, first_arrival_uncertainty,
                         pedestrian_worlds)
from .policy import FixedRoute, Policy
from .noise import noise_sweep, noise_trials
from .resonance import timing_sweep, walk_cutoff
from .stochastic import (DeterministicRule, StochasticPolicy,
                         stochastic_rollout)
from .stochastic_experiment import (between_only_comparison,
                                    deterministic_wait_gain_curve,
                                    acceleration_sweep,
                                    correlation_sweep,
                                    fit_convolved_resonance,
                                    fit_resonance,
                                    general_comparison,
                                    resonance_sweep,
                                    signal_noise_sweep,
                                    walking_cv_sweep,
                                    within_sweep)

__all__ = [
    "AVENUES", "STREETS", "Corner", "Trip", "Model", "Study",
    "rank_routes", "compare_paths", "FixedRoute", "Policy", "paired_trials",
    "speed_sweep", "noise_sweep", "noise_trials", "timing_sweep",
    "walk_cutoff", "PedestrianModel", "pedestrian_worlds",
    "first_arrival_uncertainty", "StochasticPolicy", "DeterministicRule",
    "stochastic_rollout", "general_comparison", "between_only_comparison",
    "walking_cv_sweep", "acceleration_sweep", "within_sweep",
    "signal_noise_sweep", "correlation_sweep", "deterministic_wait_gain_curve",
    "resonance_sweep", "fit_resonance", "fit_convolved_resonance",
]
