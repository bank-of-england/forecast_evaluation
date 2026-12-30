from types import SimpleNamespace

import pandas as pd
import pytest

import forecast_evaluation as fe


@pytest.fixture
def outturns():
    paths = pd.MultiIndex.from_product([[1, 2], ["base", "shock@7"]], names=["draw", "scenario"])
    return paths.to_frame(index=False).assign(
        date="2020-06-30", variable="y", frequency="Q", value=[10.0, 20.0, 30.0, 40.0]
    )


@pytest.fixture
def forecasts(outturns):
    return outturns.assign(source="model", forecast_horizon=0, vintage_date="2020-03-31", value=outturns.value - 1)


@pytest.fixture
def sim(outturns, forecasts):
    return fe.SimulationData(outturns, forecasts, data_check=False)


def test_round_trip_arbitrary_scenario_dimensions_and_model_ids(outturns, forecasts):
    ids = ["trend", "draw", "scenario"]

    def trends(frame):
        return pd.concat([frame.assign(trend="a@0"), frame.assign(trend="a/b", value=frame.value + 11)])

    sim = fe.SimulationData(trends(outturns), simulation_ids=ids)
    sim.add_forecasts(trends(forecasts).assign(**{"model label": "small"}), extra_ids=["model label"], data_check=False)
    for frame in (
        sim.outturns,
        sim.forecasts,
        sim.df,
        sim.accuracy(variable="y").by_draw,
        sim.bias(variable=["y"]).by_draw,
    ):
        assert frame.columns[:3].tolist() == ids
        assert set(frame.variable) == {"y"}
        assert len(frame[ids].drop_duplicates()) == 8
        assert set(frame.scenario) == {"base", "shock@7"}
        assert set(frame.trend) == {"a@0", "a/b"}
        assert frame.attrs["simulation_ids"] == ids
    assert sim.id_columns == ["source", "model_label"]
    assert set(sim.accuracy().summary.model_label) == {"small"}
    assert not hasattr(sim, "panels") and not hasattr(sim, "iter_panels")
    returned = sim.outturns
    returned.loc[:, "value"] = -1
    assert (sim.outturns.value > 0).all()


@pytest.mark.parametrize("kind", ["outturn", "forecast"])
def test_separator_rejected_at_ingestion(outturns, forecasts, kind):
    sim = fe.SimulationData()
    if kind == "forecast":
        sim.add_outturns(outturns)
    with pytest.raises(ValueError, match="variable.*'@'"):
        if kind == "outturn":
            sim.add_outturns(outturns.assign(variable="y@17"))
        else:
            sim.add_forecasts(forecasts.assign(variable="y@17"))
    if kind == "outturn":
        assert sim.outturns.empty
    else:
        assert set(sim.outturns.variable) == {"y"}
    assert sim.forecasts.empty


@pytest.mark.parametrize("identifier", ["quantile", "days_in_period"])
def test_scenario_labels_are_not_coerced_by_the_forecast_schema(outturns, forecasts, identifier):
    def labelled(frame):
        path = frame.query("scenario == 'base'").drop(columns="scenario")
        return pd.concat([path.assign(**{identifier: label}) for label in ("0.5", "0.50", "stress")])

    sim = fe.SimulationData(labelled(outturns), labelled(forecasts), simulation_ids=("draw", identifier))
    for frame in (sim.outturns, sim.forecasts, sim.accuracy().summary):
        assert set(frame[identifier]) == {"0.5", "0.50", "stress"}


@pytest.mark.parametrize("bad_ids", [(), ("scenario",), ("draw", "draw"), ("draw", "forecast_error"), "draw"])
def test_invalid_simulation_ids(bad_ids):
    with pytest.raises(ValueError, match="simulation_ids|reserved"):
        fe.SimulationData(simulation_ids=bad_ids)


def test_draws_are_normalised_without_losing_integer_precision(outturns):
    ids = ["9007199254740992.0", "9007199254740993", str(2**63 - 1)]
    sim = fe.SimulationData(outturns.iloc[:3].assign(draw=ids, scenario="base"))
    assert set(sim.outturns.draw) == {2**53, 2**53 + 1, 2**63 - 1}
    for invalid in [None, -1, 2**63, 1.5, "invalid", "9007199254740992.1", float(2**53)]:
        with pytest.raises(ValueError, match="draw"):
            fe.SimulationData(outturns.assign(draw=invalid))
    with pytest.raises(ValueError, match="rounded"):
        fe.SimulationData(outturns.assign(draw=pd.Series([2**24] * 4, dtype="float32")))


@pytest.mark.parametrize("label", [None, "", "   "])
def test_missing_scenario_label_rejected(outturns, label):
    with pytest.raises(ValueError, match="scenario"):
        fe.SimulationData(outturns.assign(scenario=label))


@pytest.mark.parametrize(
    ("kind", "change"),
    [
        ("outturn", "date"),
        ("outturn", "drop"),
        ("forecast", "drop"),
        ("forecast", "model_label"),
        ("forecast", "forecast_horizon"),
        ("forecast", "vintage_date"),
    ],
)
def test_outturn_schedules_checked_on_load_and_forecast_schedules_on_evaluation(outturns, forecasts, kind, change):
    outturns = pd.concat([outturns, outturns.assign(date="2020-09-30")], ignore_index=True)
    forecasts = pd.concat([forecasts, forecasts.assign(date="2020-09-30")], ignore_index=True).assign(model_label="s")
    frame = forecasts if kind == "forecast" else outturns
    if change == "drop":
        frame.drop(index=7, inplace=True)
    else:
        frame.loc[7, change] = {
            "date": "2021-03-31",
            "model_label": "m",
            "forecast_horizon": 2,
            "vintage_date": "2020-01-31",
        }[change]
    if kind == "forecast":
        sim = fe.SimulationData(outturns, forecasts, extra_ids=["model_label"], data_check=False)
    with pytest.raises(ValueError, match=rf"{kind} schedule.*draw.*2.*shock@7.*found .*expected .*Missing key"):
        if kind == "outturn":
            fe.SimulationData(outturns)
        else:
            sim.accuracy()


@pytest.mark.parametrize("constructor", [True, False])
def test_outturns_loaded_once_but_runner_can_append_forecasts(outturns, forecasts, constructor):
    if constructor:
        sim = fe.SimulationData(outturns, forecasts, data_check=False)
    else:
        sim = fe.SimulationData()
        with pytest.raises(ValueError, match="outturns before forecasts"):
            sim.add_forecasts(forecasts)
        sim.add_outturns(outturns)
        sim.add_forecasts(forecasts, data_check=False)
    before = sim.accuracy(source="model").summary
    with pytest.raises(ValueError, match="outturns can only be loaded once"):
        sim.add_outturns(outturns.assign(date="2020-09-30"))
    predictions = forecasts.assign(source="runner", value=outturns.value)
    sim.add_forecasts(predictions.iloc[:1])
    pd.testing.assert_frame_equal(sim.accuracy(source="model").summary, before)
    with pytest.raises(ValueError, match="Mismatched forecast schedule"):
        sim.accuracy(source="runner")
    sim.add_forecasts(predictions)  # Includes an identical retry and three new paths.
    assert len(sim.forecasts.query("source == 'runner'")) == len(predictions)
    assert sim.accuracy(source="runner").summary.rmse.eq(0).all()


@pytest.mark.filterwarnings("error")
def test_identical_forecast_retry_is_silent_but_negative_horizons_still_warn(sim, forecasts):
    before = sim.df
    sim.add_forecasts(forecasts, data_check=False)
    pd.testing.assert_frame_equal(sim.df, before)

    with pytest.warns(UserWarning, match="No forecasts available after filtering/validation"):
        sim.add_forecasts(forecasts.assign(forecast_horizon=-1), data_check=False)


def test_conflicting_append_rejects_the_whole_batch_even_for_hidden_paths(sim, forecasts):
    sim.filter(custom_filter=lambda frame: frame.query("draw == 1"))
    hidden = forecasts.loc[forecasts.draw.eq(2)].assign(date="2020-05-01")
    before = sim.df
    with pytest.raises(ValueError, match="Duplicate forecast records with different values"):
        sim.add_forecasts(pd.concat([hidden.assign(source="new"), hidden.assign(value=hidden.value + 0.000001)]))
    pd.testing.assert_frame_equal(sim.df, before)
    sim.clear_filter()
    assert set(sim.forecasts.source) == {"model"}
    assert len(sim.forecasts) == len(forecasts)


@pytest.mark.parametrize("kind", ["forecast", "outturn"])
def test_duplicate_checks_use_normalised_identity_and_allow_retry(outturns, forecasts, kind):
    original = forecasts if kind == "forecast" else outturns
    changed = original.assign(date="2020-05-01", value=original.value + 0.000001, ignored_column="ignored")
    sim = fe.SimulationData(outturns if kind == "forecast" else None)
    load = sim.add_forecasts if kind == "forecast" else sim.add_outturns
    with pytest.raises(ValueError, match="Duplicate.*different values"):
        load(pd.concat([original, changed]))
    load(pd.concat([original, original.assign(draw=original.draw.astype(str))]))
    loaded = sim.forecasts if kind == "forecast" else sim.outturns
    assert len(loaded.query("metric == 'levels'")) == len(original)


def test_vintage_inference_uses_last_release_of_each_path_and_variable(outturns, forecasts):
    later = outturns.query("scenario == 'shock@7'").assign(date="2020-09-30")
    history = pd.concat([outturns, later, outturns.assign(variable="z", date="2020-03-31")])
    future = forecasts.drop(columns="vintage_date").assign(date="2020-12-31")
    sim = fe.SimulationData(history)
    with pytest.raises(ValueError, match="Supply vintage_date"):
        sim.add_forecasts(pd.concat([future, future.assign(forecast_horizon=1)]))
    with pytest.raises(ValueError, match="historical forecasts"):
        sim.add_forecasts(future.assign(date="2020-06-30"))
    sim.add_forecasts(pd.concat([future, future.assign(variable="z")]))
    levels = sim.forecasts.query("metric == 'levels'")
    assert set(levels.loc[levels.variable.eq("z"), "vintage_date"]) == {pd.Timestamp("2020-03-31")}
    assert levels.query("draw == 1 and variable == 'y'").set_index("scenario").vintage_date.to_dict() == {
        "base": pd.Timestamp("2020-06-30"),
        "shock@7": pd.Timestamp("2020-09-30"),
    }
    assert sim.df.empty
    assert sim.outturns.vintage_date.equals(sim.outturns.date)


def test_rejects_revisions_unknown_forecast_paths_and_missing_horizons(outturns, forecasts):
    sim = fe.SimulationData()
    with pytest.raises(ValueError, match="vintage_date"):
        sim.add_outturns(outturns.assign(vintage_date=None))
    with pytest.raises(ValueError, match="one value per date"):
        fe.SimulationData(outturn_vintages=True)
    sim.add_outturns(outturns)
    with pytest.raises(ValueError, match="no outturns"):
        sim.add_forecasts(forecasts.iloc[:1].assign(draw=3))
    with pytest.raises(ValueError, match="forecast_horizon"):
        sim.add_forecasts(forecasts.drop(columns="forecast_horizon"))
    with pytest.raises(ValueError, match="pseudo-vintages"):
        sim.create_pseudo_vintages()


def test_adding_forecasts_inherits_conversion_policy_and_normalised_model_ids(outturns, forecasts):
    sim = fe.SimulationData(outturns, compute_levels=False)
    growth = forecasts.assign(metric="pop", value=0.1)
    for options in ({"compute_levels": True}, {"extra_ids": ["draw"]}):
        with pytest.raises(ValueError, match="compute_levels|extra_ids"):
            sim.add_forecasts(growth, **options)
    models = pd.concat([growth.assign(**{"model label": size}) for size in ("small", "large")])
    sim.add_forecasts(models, extra_ids=["model label"], data_check=False)
    sim.clear_filter()
    assert set(sim.forecasts.metric) == {"pop"}
    assert set(sim.forecasts.model_label) == {"small", "large"}


def test_outturn_only_and_empty_simulations_can_be_reset(outturns):
    for sim in (fe.SimulationData(), fe.SimulationData(outturns)):
        before = sim.outturns
        sim.filter(custom_filter=lambda frame: frame.iloc[:0])
        sim.clear_filter()
        pd.testing.assert_frame_equal(sim.outturns, before)
        assert sim.df.empty and sim.evaluate_accuracy().empty
        if before.empty:
            sim.add_outturns(outturns)
            assert not sim.outturns.empty
        else:
            with pytest.raises(ValueError, match="outturns can only be loaded once"):
                sim.add_outturns(outturns)


def test_custom_filter_keeps_the_latest_date_of_each_path(outturns, forecasts):
    def extend_base(frame):
        return pd.concat([frame, frame.query("scenario == 'base'").assign(date="2020-09-30")])

    sim = fe.SimulationData(extend_base(outturns), extend_base(forecasts), data_check=False)
    sim.filter(metrics=["levels"], custom_filter=lambda path: path.loc[path.date.eq(path.date.max())])
    for frame in (sim.outturns, sim.forecasts, sim.df):
        assert frame.set_index(["scenario", "draw"]).date.to_dict() == {
            (scenario, draw): pd.Timestamp("2020-09-30" if scenario == "base" else "2020-06-30")
            for scenario in ("base", "shock@7")
            for draw in (1, 2)
        }


@pytest.mark.parametrize("table", ["outturn", "forecast", "evaluation"])
def test_unbalanced_custom_filter_is_atomic(sim, table):
    def remove_one(frame):
        kind = "evaluation" if "forecast_error" in frame else "forecast" if "source" in frame else "outturn"
        assert set(frame.variable) == {"y"}
        if kind == table:
            return frame.loc[~(frame.draw.eq(2) & frame.scenario.eq("base"))]
        return frame

    before = sim.df
    with pytest.raises(ValueError, match=rf"{table} schedule.*base"):
        sim.filter(custom_filter=remove_one)
    pd.testing.assert_frame_equal(sim.df, before)


def test_filter_accepts_undefined_growth_but_rejects_invented_rows(outturns, forecasts):
    march = outturns.assign(date="2020-03-31", value=outturns.draw - 1)
    sim = fe.SimulationData(pd.concat([march, outturns]), forecasts, data_check=False)
    sim.filter(start_date="2020-03-31")
    assert set(sim.outturns.query("metric == 'pop'").draw) == {2}
    assert set(sim.accuracy().summary.query("metric == 'pop'").mse_n_missing) == {1}
    with pytest.raises(ValueError, match="only select existing"):
        sim.filter(custom_filter=lambda frame: pd.concat([frame, frame]))
    with pytest.raises(ValueError, match="its own path"):
        sim.filter(custom_filter=lambda frame: frame.assign(draw=3 - frame.draw))
    sim.filter(custom_filter=lambda frame: frame.query("draw == 1"))
    assert set(sim.accuracy().summary.n_draws_expected) == {1}
    sim.clear_filter()
    assert set(sim.df.draw) == {1, 2}


@pytest.mark.parametrize("reset", [False, True])
def test_filtering_preserves_the_view_across_forecast_and_benchmark_appends(outturns, forecasts, reset):
    sim = fe.SimulationData(outturns)
    sim.filter(custom_filter=lambda frame: frame.query("scenario == 'base'"))
    sim.filter(metrics=["levels"])
    if reset:
        sim.clear_filter()
    sim.add_forecasts(forecasts.assign(vintage_date="2020-06-30", date="2020-09-30"))
    sim.add_benchmarks("random_walk", forecast_periods=1)
    expected = {"base", "shock@7"} if reset else {"base"}
    assert set(sim.outturns.scenario) == set(sim.forecasts.scenario) == expected
    assert set(sim.forecasts.source) == {"model", "baseline random walk model"}
    sim.clear_filter()
    assert set(sim.forecasts.scenario) == {"base", "shock@7"}


def test_latest_date_filter_allows_partial_appends_until_evaluation(outturns, forecasts):
    sim = fe.SimulationData(outturns, forecasts, data_check=False)
    sim.filter(custom_filter=lambda frame: frame.loc[frame.date.eq(frame.date.max())])
    later = forecasts.assign(date="2020-09-30", forecast_horizon=1)
    sim.add_forecasts(later.loc[later.draw.eq(1)])
    with pytest.raises(ValueError, match="Mismatched forecast schedule"):
        sim.evaluate_accuracy()
    sim.add_forecasts(later.loc[later.draw.eq(2)])
    assert set(sim.forecasts.date) == {pd.Timestamp("2020-09-30")}
    sim.evaluate_accuracy()


@pytest.mark.parametrize(
    "analysis",
    [
        fe.strong_efficiency_analysis,
        fe.blanchard_leigh_horizon_analysis,
        fe.rolling_analysis,
        fe.fluctuation_tests,
        fe.create_outturn_revisions,
        lambda data: data.df.mean(),
    ],
)
def test_unsupported_analyses_never_receive_stacked_data(sim, analysis):
    with pytest.raises(ValueError, match="Only known analyses.*variable by variable"):
        sim.evaluate(analysis)


def test_ordinary_analyses_cannot_pool_simulation_paths(sim):
    with pytest.raises(ValueError, match=r"sim\.evaluate"):
        fe.weak_efficiency_analysis(sim)
    with pytest.raises(ValueError, match=r"sim\.bias"):
        fe.bias_analysis(sim.df)
    untagged = sim.df
    untagged.attrs.clear()
    for function in (
        fe.compute_intra_period_bias,
        fe.compute_intra_period_accuracy,
        fe.plot_intra_period_bias,
        fe.plot_intra_period_accuracy,
    ):
        for data in (sim, sim.df, untagged, SimpleNamespace(df=sim.df)):
            with pytest.raises(ValueError, match=r"sim\.accuracy\(\) or sim\.bias\(\)"):
                function(data, variable="y")


def test_core_diagnostic_identifies_the_real_variable_and_path(sim):
    with pytest.raises(ValueError, match="Insufficient data for y .*draw.*scenario") as caught:
        sim.evaluate(fe.weak_efficiency_analysis)
    assert "y@0" not in str(caught.value)


def test_core_warnings_and_verbose_output_use_public_labels(outturns, forecasts, capsys):
    sim = fe.SimulationData(outturns)
    with pytest.warns(UserWarning, match=r"no corresponding outturns:[\s\S]*z .*draw.*scenario"):
        sim.add_forecasts(forecasts.assign(variable="z"), data_check=False)
    history = fe.SimulationData(
        fe.create_sample_simulation_outturns(draws=1), fe.create_sample_simulation_forecasts(draws=1), data_check=False
    )
    history.filter(metrics=["levels"])
    history.evaluate(fe.bias_analysis, verbose=True)
    output = capsys.readouterr().out
    assert "Bias test for y {'draw': 0, 'scenario': 'baseline'}" in output
    assert "y@0" not in output
