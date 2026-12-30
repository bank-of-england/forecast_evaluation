import pandas as pd
import pytest

import forecast_evaluation as fe


@pytest.fixture(scope="module")
def inputs():
    options = dict(draws=2, scenarios=("base@1", "shock:high"), periods=24, seed=7)
    outturns = fe.create_sample_simulation_outturns(**options)
    forecasts = fe.create_sample_simulation_forecasts(**options)
    forecasts = pd.concat([forecasts, forecasts.assign(source="benchmark", value=forecasts.value * 0.98)])

    def two_variables(frame):
        return pd.concat([frame, frame.assign(variable="z", value=frame.value * 2)], ignore_index=True)

    return two_variables(outturns), two_variables(forecasts)


def _path(frame, draw, scenario):
    return frame.loc[frame.draw.eq(draw) & frame.scenario.eq(scenario)].drop(columns=["draw", "scenario"])


def _ordinary_paths(outturns, forecasts, **options):
    for (draw, scenario), group in outturns.groupby(["draw", "scenario"]):
        yield (
            draw,
            scenario,
            fe.ForecastData(
                group.drop(columns=["draw", "scenario"]).assign(vintage_date=group.date),
                _path(forecasts, draw, scenario),
                outturn_vintages=False,
                data_check=False,
                **options,
            ),
        )


def _compare(actual, expected):
    # A regression model object has no value equality; its coefficients and diagnostics do.
    def ordered(frame):
        frame = frame.drop(columns="ols_model", errors="ignore")
        return frame.sort_values(list(frame.columns)).reset_index(drop=True)

    pd.testing.assert_frame_equal(ordered(actual), ordered(expected), check_like=True)


@pytest.mark.parametrize(("metric", "compute_levels"), [("levels", True), ("pop", True), ("yoy", True), ("pop", False)])
def test_each_path_matches_ordinary_transformations_and_joins(inputs, metric, compute_levels):
    outturns, forecasts = inputs
    forecasts = forecasts[forecasts.source.eq("drift_model") & forecasts.vintage_date.eq(forecasts.vintage_date.min())]
    if metric != "levels":
        forecasts = forecasts.assign(metric=metric, value=0.01 * (forecasts.draw + 1))
    sim = fe.SimulationData(outturns, forecasts, compute_levels=compute_levels, data_check=False)
    sim.clear_filter()
    for draw, scenario, ordinary in _ordinary_paths(outturns, forecasts, compute_levels=compute_levels):
        for attr in ("outturns", "forecasts", "df"):
            _compare(_path(getattr(sim, attr), draw, scenario), getattr(ordinary, attr))


@pytest.mark.parametrize(
    ("analysis", "options"),
    [
        (fe.compute_accuracy_statistics, {"variable": ["z"]}),
        (fe.bias_analysis, {"source": "drift_model", "variable": "z"}),
        (fe.weak_efficiency_analysis, {"variable": "y"}),
        (fe.forecast_errors_correlation_analysis, {"variable": "z"}),
        (fe.diebold_mariano_table, {"benchmark_model": "benchmark", "horizons": [1, 2]}),
        (fe.revision_predictability_analysis, {"variable": "z"}),
        (fe.revisions_errors_correlation_analysis, {"variable": "y"}),
    ],
)
def test_each_allowed_analysis_matches_ordinary_results(inputs, analysis, options):
    outturns, forecasts = inputs
    if analysis is fe.revision_predictability_analysis:
        # Five revisions of a target require six forecasts for that target.
        last = forecasts.loc[forecasts.forecast_horizon.eq(3)]
        forecasts = pd.concat(
            [
                forecasts,
                *[
                    last.assign(
                        date=last.date + pd.offsets.QuarterEnd(step),
                        forecast_horizon=3 + step,
                        value=last.value + 0.5 * step,
                    )
                    for step in (1, 2)
                ],
            ]
        )
    sim = fe.SimulationData(outturns, forecasts, data_check=False)
    sim.filter(metrics=["levels"])
    result = sim.evaluate(analysis, **options)
    for draw, scenario, ordinary in _ordinary_paths(outturns, forecasts):
        ordinary.filter(metrics=["levels"])
        expected = analysis(ordinary, **options).to_df()
        assert not expected.empty
        _compare(_path(result, draw, scenario), expected)


def test_benchmarks_use_selected_variables_and_each_paths_history(inputs):
    outturns, forecasts = inputs
    forecasts = forecasts[forecasts.vintage_date.eq(forecasts.vintage_date.min())]
    sim = fe.SimulationData(outturns, forecasts, data_check=False)
    options = dict(variables="z", frequency="Q", forecast_periods=2)
    sim.add_benchmarks("random_walk", **options)
    assert set(sim.forecasts.query("source == 'baseline random walk model'").variable) == {"z"}
    for draw, scenario, ordinary in _ordinary_paths(outturns, forecasts):
        ordinary.add_benchmarks("random_walk", **options)
        _compare(_path(sim.forecasts, draw, scenario), ordinary.forecasts)


def test_appending_individual_targets_matches_bulk_growth_and_accuracy():
    options = dict(draws=2, scenarios=("base",), periods=10)
    outturns = fe.create_sample_simulation_outturns(**options)
    forecasts = fe.create_sample_simulation_forecasts(**options)
    forecasts = forecasts.loc[forecasts.vintage_date.eq(forecasts.vintage_date.min())].assign(variant="small")
    bulk = fe.SimulationData(outturns, forecasts, extra_ids=["variant"], data_check=False)
    incremental = fe.SimulationData(outturns)
    for i in reversed(range(len(forecasts))):
        incremental.add_forecasts(
            forecasts.iloc[[i]], extra_ids=["variant"] if incremental.id_columns is None else None, data_check=False
        )
    for attr in ("forecasts", "df"):
        _compare(getattr(incremental, attr), getattr(bulk, attr))
    _compare(incremental.accuracy().summary, bulk.accuracy().summary)


def test_source_components_match_independently_for_each_path():
    options = dict(draws=1, periods=12)
    outturns = fe.create_sample_simulation_outturns(**options)
    forecasts = fe.create_sample_simulation_forecasts(**options)
    forecasts["source"] = forecasts.scenario.map({"baseline": "model", "shock": "baseline"})
    forecasts["variant"] = forecasts.scenario.map({"baseline": "baseline", "shock": "alternative"})
    sim = fe.SimulationData(outturns, forecasts, extra_ids=["variant"], data_check=False)
    sim.filter(metrics=["levels"])
    bias = sim.evaluate(fe.bias_analysis, source="baseline")
    sim.filter(sources="baseline")
    for draw, scenario, ordinary in _ordinary_paths(outturns, forecasts, extra_ids=["variant"]):
        ordinary.filter(metrics=["levels"], sources="baseline")
        _compare(_path(sim.df, draw, scenario), ordinary.df)
        _compare(_path(bias, draw, scenario), fe.bias_analysis(ordinary).to_df())


def test_benchmark_origins_use_outturns_only_for_the_series_without_forecasts():
    options = dict(draws=1, periods=8)
    outturns = fe.create_sample_simulation_outturns(**options)
    forecasts = fe.create_sample_simulation_forecasts(**options).query("scenario == 'baseline'")
    sim = fe.SimulationData(outturns, forecasts, data_check=False)
    sim.add_benchmarks("random_walk", forecast_periods=1)
    benchmark = sim.forecasts.query("source == 'baseline random walk model' and metric == 'levels'")
    for scenario, origins in (
        ("baseline", forecasts.vintage_date),
        ("shock", outturns.query("scenario == 'shock'").date),
    ):
        realised = sim.outturns.query("scenario == @scenario and metric == 'levels'").set_index("date").value
        expected = realised.loc[origins.unique()].sort_index()
        observed = benchmark.query("scenario == @scenario").set_index("vintage_date").value.sort_index()
        pd.testing.assert_series_equal(observed, expected, check_names=False)


@pytest.mark.parametrize("state", ["empty", "loaded", "filtered"])
def test_merge_cannot_bypass_one_shot_loading(inputs, state):
    outturns, forecasts = inputs
    other = fe.SimulationData(outturns, forecasts, data_check=False)
    target = fe.SimulationData() if state == "empty" else other.copy()
    if state == "filtered":
        target.filter(custom_filter=lambda frame: frame.query("draw == 0"))
    before = target.df
    with pytest.raises(ValueError, match="Cannot merge simulations.*raw outturns and forecasts"):
        target.merge(other)
    pd.testing.assert_frame_equal(target.df, before)
