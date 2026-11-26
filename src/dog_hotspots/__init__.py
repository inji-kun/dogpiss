"""Finite-lattice agent model of dog scent marking, memory, and hotspots."""

from .model import (
    PLAN_KEYS,
    Config,
    Result,
    WalkingPlan,
    build_plan,
    closed_route,
    departure_weights,
    field_metrics,
    jaccard,
    json_safe,
    simulate,
)
from .plots import plot_run, plot_sweep

__all__ = [
    "PLAN_KEYS",
    "Config",
    "Result",
    "WalkingPlan",
    "build_plan",
    "closed_route",
    "departure_weights",
    "field_metrics",
    "jaccard",
    "json_safe",
    "plot_run",
    "plot_sweep",
    "simulate",
]
