# Sequential adaptive multifidelity sampling

On the multifidelity feature branch, the default `adaptive_sampling_strategy="random"`
retains the fixed initial and per-round allocations and nominal costs. To select
a single location and fidelity per adaptive iteration, use:

```python
from romtools.workflows.multifidelity import (
    IntegratedVarianceReductionSampling, MeanRuntimeCostEstimator,
    run_adaptive_multifidelity,
)

# Supply fidelities, a compatible GP builder, parameter space, work directory
# and a validation tolerance as for the random workflow.
result = run_adaptive_multifidelity(
    fidelities, surrogate_builder, parameter_space, absolute_work_dir, tolerance,
    initial_samples=[20, 10, 5],
    pair_fidelity_samples=False,
    adaptive_sampling_strategy=IntegratedVarianceReductionSampling(),
    cost_estimator=MeanRuntimeCostEstimator(),
    max_total_cost=3600,
)
```

The acquisition maximizes integrated latent high-fidelity posterior variance
reduction per estimated evaluation cost. The integration points follow the
ParameterSpace sampling measure and remain fixed throughout the run; candidate
points are refreshed each iteration and include existing locations at other
fidelities. The GP hyperparameters are frozen for acquisition scoring, and
refitted by the configured builder after each accepted observation. K-fold
validation remains the convergence criterion. The default acquisition uses
1024 candidates and 1024 integration points, evaluated in chunks.

Measured cost is cumulative wall-clock seconds of model preparation, execution
through completion, and QoI read, not CPU-core seconds or overall workflow time.
The initial design is mandatory even if it overruns the measured budget; the
costs are unknown beforehand. Subsequent evaluations are admitted using their
current running-mean cost, so the final actual runtime can exceed the budget.
Nonblocking timing includes scheduler/polling latency; worker availability
before preparation is excluded. Fixed nominal costs remain the default.

The result and NPZ store per-level runtimes, cumulative and estimated costs,
selected fidelities (-1 for fixed rounds), acquisition scores, surrogate
training, validation, acquisition times, and elapsed workflow time.

Run the three-level CDR benchmark with:

```bash
python examples/multifidelity_cdr.py --adaptive --smoke
python examples/multifidelity_cdr.py --adaptive --budget 60
```

This is a sequential algorithm, not a batch acquisition algorithm. The
current workflow does not support restart or model failure recovery.
