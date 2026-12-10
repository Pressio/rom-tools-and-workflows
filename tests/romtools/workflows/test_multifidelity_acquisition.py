"""Cross-fidelity acquisition and runtime accounting regression tests."""
import numpy as np
import pytest

from romtools.rom.multifidelity import AutoregressiveGPQoiModel, FidelityData
from romtools.workflows.multifidelity import (
    FixedCostEstimator, MeanRuntimeCostEstimator, IntegratedVarianceReductionSampling,
    MultiFidelitySamplingContext, run_adaptive_multifidelity,
)
from romtools.workflows.parameter_spaces import UniformParameterSpace
from romtools.workflows.sampling_methods import MonteCarloSampler
from romtools.rom.multifidelity import AutoregressiveGPBuilder, AutoregressiveGPConfig, GPLevelConfig
from romtools.rom.qoi_surrogates import GaussianProcessKernel
from romtools.workflows.multifidelity import FidelityLevel


def make_config(n):
    return AutoregressiveGPConfig(
        levels=[GPLevelConfig(GaussianProcessKernel(length_scale=.35),
                              rho=.75 if i else 1., noise_variance=1e-9)
                for i in range(n)], tune_hyperparameters=False)


class Model:
    def populate_run_directory(self, directory, parameters):
        pass

    def run_model(self, directory, parameters):
        return 0

    def compute_qoi(self, directory, parameters):
        return np.array([np.sin(parameters["x"])])


def make_options(tmp_path, paired=False, budget=None, max_iterations=4):
    return dict(fidelities=[FidelityLevel(Model(), "low", 1.),
                            FidelityLevel(Model(), "high", 10.)],
                surrogate_builder=AutoregressiveGPBuilder(make_config(2), ["x"]),
                parameter_space=UniformParameterSpace(["x"], [0.], [1.], MonteCarloSampler),
                absolute_work_dir=str(tmp_path), initial_samples=[6, 3],
                tolerance=0., max_iterations=max_iterations, max_total_cost=budget,
                pair_fidelity_samples=paired)


def test_posterior_covariance_update():
    data = [FidelityData(np.array([[0.], [.4], [1.]]), np.array([0., .4, 1.])),
            FidelityData(np.array([[.1], [.8]]), np.array([.1, .8]))]
    config = make_config(2)
    config.normalize_parameters = False
    gp = AutoregressiveGPQoiModel(data, config)
    x = np.array([[.65]])
    z = np.linspace(0, 1, 19)[:, None]
    cov = gp.posterior_covariance(z, x, 1, 0)[:, 0]
    np.testing.assert_allclose(cov, gp.posterior_covariance(x, z, 0, 1)[0])
    np.testing.assert_allclose(gp.posterior_variance(z, 1),
                               np.diag(gp.posterior_covariance(z, z, 1, 1)), atol=1e-12)
    reduction = cov**2 / (gp.posterior_variance(x, 0)[0] +
                          gp.observation_noise_variance(0) + 1e-12)
    updated = [FidelityData(np.vstack((data[0].parameters, x)),
                            np.append(data[0].qois, .9)), data[1]]
    new_gp = AutoregressiveGPQoiModel(updated, config)
    np.testing.assert_allclose(gp.posterior_variance(z, 1) -
                               new_gp.posterior_variance(z, 1), reduction, atol=1e-10)


def test_cost_selection_and_disconnected_fidelities():
    data = tuple(FidelityData(np.array([[0.], [1.]]), np.array([0., 1.]))
                 for _ in range(2))
    config = make_config(2)
    config.levels[1].rho = 0.
    gp = AutoregressiveGPQoiModel(data, config)
    space = UniformParameterSpace(["x"], [0.], [1.], MonteCarloSampler)
    strategy = IntegratedVarianceReductionSampling(32, 32, 8)
    context = MultiFidelitySamplingContext(
        gp, data, space, np.array([.001, 1.]), 2., np.random.default_rng(1), 12)
    choice = strategy.select_sample(context)
    assert choice.fidelity == 1
    assert choice.score > 0
    assert not np.any(data[1].parameters[:, 0] == choice.parameters[0])
    assert strategy.select_sample(MultiFidelitySamplingContext(
        gp, data, space, context.costs, .0001, context.rng, 12)) is None


def test_measured_cost_workflow(tmp_path):
    options = make_options(tmp_path, paired=False, max_iterations=4)
    options.update(batch_sizes=None,
                   adaptive_sampling_strategy=IntegratedVarianceReductionSampling(32, 32, 8),
                   cost_estimator=MeanRuntimeCostEstimator(),
                   validation_strategy=lambda context: 1.0)
    result = run_adaptive_multifidelity(**options)
    np.testing.assert_array_equal(np.diff(result.sample_counts.sum(axis=1)), [1, 1, 1])
    assert result.selected_fidelities[0] == -1
    assert np.all(result.selected_fidelities[1:] >= 0)
    assert all(np.all(t > 0) for t in result.model_runtimes)
    assert result.total_cost == pytest.approx(sum(t.sum() for t in result.model_runtimes))
    np.testing.assert_allclose(result.estimated_cost_history[-1],
                               [t.mean() for t in result.model_runtimes])
    assert len(result.training_times) == len(result.validation_times) == 4
    assert result.elapsed_time >= result.training_times.sum()
    with np.load(tmp_path / "multifidelity_stats.npz") as stats:
        np.testing.assert_allclose(stats["cost_history"], result.cost_history)


def test_initial_measured_budget_can_overrun(tmp_path):
    options = make_options(tmp_path, paired=False, budget=1e-15, max_iterations=4)
    options.update(batch_sizes=None, cost_estimator=MeanRuntimeCostEstimator(),
                   adaptive_sampling_strategy=IntegratedVarianceReductionSampling(8, 8),
                   validation_strategy=lambda context: 1.)
    result = run_adaptive_multifidelity(**options)
    assert result.termination_reason == "max_total_cost"
    assert result.total_cost > options["max_total_cost"]
    assert len(result.cost_history) == 1


def test_cost_estimators():
    times = ([1., 3.], [5., 7., 9.])
    nominal = [2., 10.]
    np.testing.assert_allclose(MeanRuntimeCostEstimator().estimate(nominal, times), [2., 7.])
    assert MeanRuntimeCostEstimator().total(nominal, times) == 25.
    assert FixedCostEstimator().total(nominal, times) == 34.


def test_strongly_correlated_fidelities_favor_cheap_model():
    data = tuple(FidelityData(np.array([[0.], [1.]]), np.array([0., 1.]))
                 for _ in range(2))
    config = make_config(2)
    config.levels[1].rho = 1.
    config.levels[1].kernel.signal_variance = 1e-5
    gp = AutoregressiveGPQoiModel(data, config)
    space = UniformParameterSpace(["x"], [0.], [1.], MonteCarloSampler)
    strategy = IntegratedVarianceReductionSampling(32, 32, 8)
    choice = strategy.select_sample(MultiFidelitySamplingContext(
        gp, data, space, np.array([1., 100.]), 100., np.random.default_rng(1), 12))
    assert choice.fidelity == 0
    choice = strategy.select_sample(MultiFidelitySamplingContext(
        gp, data, space, np.array([100., 1.]), 100., np.random.default_rng(1), 12))
    assert choice.fidelity == 1


def test_nominal_cost_filters_expensive_choices(tmp_path):
    options = make_options(tmp_path, budget=38., max_iterations=10)
    options.update(adaptive_sampling_strategy=IntegratedVarianceReductionSampling(16, 16),
                   validation_strategy=lambda context: 1.)
    result = run_adaptive_multifidelity(**options)
    assert result.total_cost == 38.
    np.testing.assert_array_equal(result.selected_fidelities, [-1, 0, 0])
    assert result.termination_reason == "max_total_cost"
