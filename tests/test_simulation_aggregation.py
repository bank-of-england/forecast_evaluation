import numpy as np
import pandas as pd
import pytest

import forecast_evaluation as fe
from forecast_evaluation.tests.results import TestResult as ForecastTestResult


@pytest.fixture
def sim():
    paths = pd.MultiIndex.from_product([["base", "shock"], [1, 2]], names=["scenario", "draw"]).to_frame(index=False)
    levels = paths.assign(date="2020-06-30", variable="y", metric="levels", frequency="Q", value=100.0)
    points = levels.assign(vintage_date="2020-03-31", forecast_horizon=0)
    model = points.assign(source="model", value=100 - np.array([1.0, -3.0, 2.0, 4.0]))
    benchmark = points.assign(source="benchmark", value=100 - np.array([2.0, 3.0, 0.0, 0.0]))
    return fe.SimulationData(levels, pd.concat([model, benchmark]), data_check=False)


def test_accuracy_and_bias_give_each_draw_equal_weight(sim):
    sim.default_k = 1  # Unrevised outturns do not depend on the requested revision.
    accuracy = sim.accuracy(source="model")
    bias = sim.bias(source="model", k=0)
    by_draw = bias.by_draw.set_index(["scenario", "draw"]).bias_estimate
    assert by_draw.to_dict() == {("base", 1): 1.0, ("base", 2): -3.0, ("shock", 1): 2.0, ("shock", 2): 4.0}
    base = accuracy.summary.set_index("scenario").loc["base"]
    assert base.rmse == pytest.approx(np.sqrt(5))
    assert base.mse_mean == 5
    assert base.mse_sd == pytest.approx(np.sqrt(32))
    assert base.mse_se == pytest.approx(4)
    assert (base.mse_p05, base.mse_median, base.mse_p95) == pytest.approx((1.4, 5, 8.6))
    assert (base.n_paths, base.n_draws, base.n_paths_expected, base.n_draws_expected) == (2, 2, 2, 2)
    assert (base.n_observations_min, base.n_observations_max, base.n_observations_total) == (1, 1, 2)
    assert base.start_date == base.end_date == pd.Timestamp("2020-03-31")
    assert bias.summary.set_index("scenario").bias_estimate_mean.to_dict() == {"base": -1, "shock": 3}


def test_benchmark_ratios_are_paired_before_aggregation(sim):
    accuracy = sim.accuracy(source="model", benchmark_model="benchmark")
    base = accuracy.by_draw.query("scenario == 'base'").set_index("draw")
    assert base.rmse_to_benchmark.to_dict() == {1: 0.5, 2: 1.0}
    summary = accuracy.summary.set_index("scenario")
    assert summary.loc["base", "rmse_to_benchmark_mean"] == 0.75
    assert np.isnan(summary.loc["shock", "rmse_to_benchmark_mean"])
    assert summary.loc["shock", "rmse_to_benchmark_n_missing"] == 2
    assert summary.loc["shock", "mse_n"] == 2
    with pytest.raises(ValueError, match="not found"):
        sim.accuracy(benchmark_model="unknown")
    draws = sim.evaluate_accuracy()
    with pytest.raises(ValueError, match=r"sim\.accuracy"):
        fe.compare_to_benchmark(draws, "benchmark")
    single = fe.compare_to_benchmark(draws.query("draw == 1 and scenario == 'base'"), "benchmark")
    assert single.set_index("source").loc["model", "rmse_to_benchmark"] == 0.5
    with pytest.raises(ValueError, match="before aggregating"):
        fe.compare_to_benchmark(accuracy.summary.query("scenario == 'base'"), "benchmark")


def test_absent_estimates_and_excluded_paths_have_different_coverage(sim):
    frame = sim.evaluate_accuracy(source="model")
    missing_draw = frame.loc[~(frame.scenario.eq("base") & frame.draw.eq(2))]
    summary = sim.aggregate_accuracy(missing_draw).set_index("scenario")
    base = summary.loc["base"]
    assert (base.n_draws_expected, base.n_draws, base.mse_n_missing) == (2, 1, 1)
    assert np.isnan(base.mse_se)
    sim.filter(custom_filter=lambda df: df.query("draw == 1"))
    filtered = sim.accuracy().summary
    assert filtered.n_draws_expected.eq(1).all()
    assert filtered.mse_n_missing.eq(0).all()


@pytest.mark.parametrize("column", ["n_observations", "start_date", "end_date"])
def test_aggregation_rejects_mismatched_reported_samples(sim, column):
    frame = sim.evaluate_accuracy(source="model")
    frame.loc[frame.draw.eq(2), column] = 4 if column == "n_observations" else pd.Timestamp("2019-03-31")
    with pytest.raises(ValueError, match="matching observation counts and dates"):
        sim.aggregate_accuracy(frame, across=["scenario", "draw"])


def test_summary_retains_typed_empty_schema_and_custom_forecast_ids():
    outturns = fe.create_sample_simulation_outturns(draws=2)
    forecasts = fe.create_sample_simulation_forecasts(draws=2).assign(model_label="small")
    sim = fe.SimulationData(outturns, forecasts, extra_ids=["model_label"], data_check=False)
    sim.filter(metrics=["levels"], custom_filter=lambda frame: frame.query("scenario == 'shock'"))
    populated = sim.accuracy()
    assert populated.summary.n_draws.eq(2).all()
    assert set(populated.summary.scenario) == {"shock"}
    assert set(populated.summary.model_label) == {"small"}
    sim.filter(custom_filter=lambda frame: frame.iloc[:0])
    empty = sim.accuracy()
    assert empty.by_draw.empty
    pd.testing.assert_frame_equal(empty.summary, populated.summary.iloc[:0].reset_index(drop=True))
    assert empty.summary.attrs == populated.summary.attrs
    sim.clear_filter()
    assert set(sim.evaluate_accuracy().scenario) == {"baseline", "shock"}


def test_bias_regression_contract_aggregates_coefficients_not_diagnostics():
    sim = fe.SimulationData(
        fe.create_sample_simulation_outturns(draws=2), fe.create_sample_simulation_forecasts(draws=2)
    )
    sim.filter(metrics=["levels"])
    estimates = sim.evaluate(fe.bias_analysis, variable="y")
    summary = sim.aggregate_results(estimates).set_index(["scenario", "horizon"])
    expected = estimates.groupby(["scenario", "horizon"]).bias_estimate.mean()
    pd.testing.assert_series_equal(summary.bias_estimate_mean.sort_index(), expected.sort_index(), check_names=False)
    assert not {"std_error_mean", "p_value_mean", "ci_lower_mean", "hac_maxlags_mean"}.intersection(summary.columns)


@pytest.fixture
def estimates():
    return pd.DataFrame(
        {
            "draw": [1, 2, 1, 2],
            "scenario": ["base", "base", "shock", "shock"],
            "term": "beta",
            "estimate": [1.0, np.nan, 3.0, 5.0],
        }
    )


def test_explicit_contract_preserves_terms_and_counts_missing(estimates):
    sim = fe.SimulationData()
    result = pd.concat([estimates, estimates.assign(term="alpha", estimate=np.nan)])
    summary = sim.aggregate_results(result, statistics=["estimate"], group_by=["term"]).set_index(["scenario", "term"])
    beta = summary.loc["base", "beta"]
    assert (beta.estimate_n, beta.estimate_n_missing, beta.estimate_mean) == (1, 1, 1)
    assert np.isnan(beta.estimate_sd)
    alpha = summary.loc["base", "alpha"]
    assert (alpha.estimate_n, alpha.estimate_n_missing) == (0, 2)
    assert np.isnan(alpha.estimate_mean)
    pooled = sim.aggregate_results(
        ForecastTestResult(estimates), across=["draw", "scenario"], statistics=["estimate"], group_by=["term"]
    )
    assert pooled.n_paths.item() == 4 and pooled.n_draws.item() == 2
    assert pooled.estimate_mean.item() == 3.0
    assert np.isnan(pooled.estimate_se.item())
    assert pooled.attrs["se_assumption"] == "descriptive only; independence not established"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"across": "draw"}, "sequence"),
        ({"across": []}, "at least one"),
        ({"across": ["draw"] * 2}, "unique"),
        ({"across": ["other"]}, "unknown"),
        ({"statistics": []}, "statistics"),
        ({"group_by": None}, "both"),
        ({"group_by": "term"}, "sequence"),
        ({"statistics": ["estimate"] * 2}, "unique"),
        ({"group_by": ["missing"]}, "missing required"),
        ({"statistics": ["draw"]}, "overlap"),
    ],
)
def test_invalid_aggregation_axes_and_contracts(estimates, changes, message):
    options = {"group_by": ["term"], "statistics": ["estimate"], **changes}
    with pytest.raises(ValueError, match=message):
        fe.SimulationData().aggregate_results(estimates, **options)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda df: df.assign(estimate=np.inf), "infinite"),
        (lambda df: df.assign(extra=1), "undeclared"),
        (lambda df: pd.concat([df, df.iloc[:1]]), "Duplicate result"),
        (lambda df: df.drop(columns="draw"), "identifier"),
        (lambda df: pd.concat([df, df[["term"]]], axis=1), "column names"),
    ],
)
def test_invalid_explicit_result_tables(estimates, mutate, message):
    with pytest.raises(ValueError, match=message):
        fe.SimulationData().aggregate_results(mutate(estimates), statistics=["estimate"], group_by=["term"])


@pytest.mark.parametrize("name", ["n_paths", "n_draws", "estimate_mean", "estimate_n_missing"])
@pytest.mark.parametrize("empty", [True, False])
def test_generated_summary_columns_cannot_shadow_retained_dimensions(estimates, name, empty):
    frame = estimates.rename(columns={"term": name})
    if empty:
        frame = frame.iloc[:0]
    with pytest.raises(ValueError, match="conflict with generated summary columns"):
        fe.SimulationData().aggregate_results(frame, statistics=["estimate"], group_by=[name])


def test_automatic_contract_requires_a_known_analysis(estimates):
    with pytest.raises(ValueError, match="Unknown automatic result contract"):
        fe.SimulationData().aggregate_results(estimates)
