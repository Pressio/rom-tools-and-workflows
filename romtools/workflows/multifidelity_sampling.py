"""Pluggable sequential multifidelity acquisition and evaluation costs."""
from __future__ import annotations
from dataclasses import dataclass
from numbers import Integral
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class FixedCostEstimator:
    """Use the nominal costs provided by FidelityLevel."""

    def estimate(self, nominal_costs, runtimes):
        return np.asarray(nominal_costs, dtype=float)

    def total(self, nominal_costs, runtimes):
        return float(sum(c * len(t) for c, t in zip(nominal_costs, runtimes)))


@dataclass(frozen=True)
class MeanRuntimeCostEstimator:
    """Use cumulative observed evaluation seconds, with no extra pilot.

    Every level must have initial observations. Costs are measured from
    preparation through QoI completion, excluding worker availability waits.
    Scheduler and polling latency can be included for nonblocking models.
    """

    def estimate(self, nominal_costs, runtimes):
        return np.asarray([np.mean(t) if len(t) else c
                           for c, t in zip(nominal_costs, runtimes)], dtype=float)

    def total(self, nominal_costs, runtimes):
        return float(sum(np.sum(t) for t in runtimes))


class MultiFidelityCostEstimator(Protocol):
    def estimate(self, nominal_costs, runtimes) -> np.ndarray: ...
    def total(self, nominal_costs, runtimes) -> float: ...


@dataclass(frozen=True)
class FidelitySample:
    fidelity: int
    parameters: np.ndarray
    score: float = float("nan")


@dataclass(frozen=True)
class MultiFidelitySamplingContext:
    surrogate: object
    training_data: tuple
    parameter_space: object
    costs: np.ndarray
    remaining_budget: float
    rng: np.random.Generator
    integration_seed: int


class MultiFidelitySamplingStrategy(Protocol):
    def select_sample(self, context: MultiFidelitySamplingContext) -> FidelitySample | None:
        """Return one affordable unevaluated point, or None."""
        ...


def _draw(space, n, seed):
    x = np.asarray(space.generate_samples(n, seed=seed))
    if (x.shape != (n, space.get_dimensionality()) or
            x.dtype.kind not in "biuf" or not np.isfinite(x).all()):
        raise ValueError("acquisition requires finite real parameter samples")
    return x.astype(float)


@dataclass(frozen=True)
class IntegratedVarianceReductionSampling:
    """Greedy cost-normalized reduction of integrated HF latent variance.

    Integration points are fixed by a run-specific seed. Candidate locations
    are refreshed each round and include previous locations at other levels.
    The ParameterSpace controls the integration measure and candidate design.
    The acquisition freezes the currently fitted GP hyperparameters.
    """

    num_candidates: int = 1024
    num_integration_points: int = 1024
    candidate_chunk_size: int = 128

    def __post_init__(self):
        for name in ("num_candidates", "num_integration_points",
                     "candidate_chunk_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def select_sample(self, context):
        affordable = np.flatnonzero(context.costs <= context.remaining_budget)
        if not len(affordable):
            return None
        gp = context.surrogate
        for method in ("posterior_covariance", "posterior_variance",
                       "observation_noise_variance"):
            if not callable(getattr(gp, method, None)):
                raise TypeError(f"integrated variance reduction requires {method}()")
        z = _draw(context.parameter_space, self.num_integration_points,
                  context.integration_seed)
        x = _draw(context.parameter_space, self.num_candidates,
                  int(context.rng.integers(0, 2**32)))
        x = np.unique(np.vstack([x] + [d.parameters for d in context.training_data]),
                      axis=0)
        best = None
        high = len(context.training_data) - 1
        for level in affordable:
            seen = {tuple(row) for row in context.training_data[level].parameters}
            eligible = x[[tuple(row) not in seen for row in x]]
            for start in range(0, len(eligible), self.candidate_chunk_size):
                block = eligible[start:start + self.candidate_chunk_size]
                cross = gp.posterior_covariance(z, block, high, int(level))
                denominator = (gp.posterior_variance(block, int(level)) +
                               gp.observation_noise_variance(int(level)))
                scores = np.divide(np.mean(cross**2, axis=0), denominator,
                                   out=np.zeros(len(block)), where=denominator > 0)
                scores /= context.costs[level]
                if not np.isfinite(scores).all():
                    raise ValueError("nonfinite integrated variance reduction")
                i = int(np.argmax(scores))
                if best is None or scores[i] > best.score:
                    best = FidelitySample(int(level), block[i].copy(), float(scores[i]))
        return best
