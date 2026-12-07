import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import forecast_evaluation as fe
from forecast_evaluation.data.DensityForecastData import DensityForecastData
from forecast_evaluation.data.ForecastData import ForecastData
from forecast_evaluation.density.oos_errors import add_density_from_oos_errors
from forecast_evaluation.tests.results import TestResult

FIRST_TARGET = pd.Period("2000Q1", freq="Q")
FIRST_ROUND = pd.Period("2004Q1", freq="Q")
N_ROUNDS = 24
HORIZONS = range(4)
# Outturn vintage in quarter P covers targets up to P - 1, so the last one covers 2009Q4.
LAST_OUTTURN_VINTAGE = pd.Period("2010Q1", freq="Q")
SOURCE = "mpr"
OOS_SOURCE = "mpr oos"
LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]
DIAGNOSTIC_COLUMNS = [
    "source",
    "unique_id",
    "variable",
    "metric",
    "frequency",
    "vintage_date",
    "horizon",
    "n_errors",
    "bias",
    "sigma",
    "window_start",
    "window_end",
    "status",
]
STATUSES = {"ok", "skipped_min_obs", "skipped_zero_spread", "sur_incomplete_fallback_ols", "sur_negative_fallback_ols"}


def _end(period: pd.Period) -> pd.Timestamp:
    return period.end_time.normalize()


def _round_date(r: int) -> pd.Timestamp:
    return (FIRST_ROUND + r).start_time + pd.Timedelta(days=40)


def _outturn_vintage(period: pd.Period) -> pd.Timestamp:
    return period.start_time + pd.Timedelta(days=30)


def _truth(period: pd.Period) -> float:
    return 100.0 + 0.5 * (period - FIRST_TARGET).n


def _errors() -> dict[tuple[int, int], float]:
    """Forecast error (outturn - forecast) of round r at horizon h."""
    rng = np.random.default_rng(1)
    return {(r, h): float(rng.normal(scale=1.0 + 0.5 * h) + 0.2) for r in range(N_ROUNDS) for h in HORIZONS}


def _outturns(shift_after: pd.Timestamp | None = None, shift: float = 0.0) -> pd.DataFrame:
    rows = []
    for vintage_period in pd.period_range(FIRST_TARGET + 1, LAST_OUTTURN_VINTAGE, freq="Q"):
        vintage = _outturn_vintage(vintage_period)
        bump = shift if shift_after is not None and vintage > shift_after else 0.0
        for target in pd.period_range(FIRST_TARGET, vintage_period - 1, freq="Q"):
            rows.append(
                {
                    "date": _end(target),
                    "vintage_date": vintage,
                    "variable": "gdp",
                    "frequency": "Q",
                    "metric": "levels",
                    "value": _truth(target) + bump,
                }
            )
    return pd.DataFrame(rows)


def _point(r: int, h: int) -> float:
    return _truth(FIRST_ROUND + r + h) - _errors()[(r, h)]


def _points(**extra) -> pd.DataFrame:
    rows = [
        {
            "date": _end(FIRST_ROUND + r + h),
            "vintage_date": _round_date(r),
            "variable": "gdp",
            "frequency": "Q",
            "metric": "levels",
            "source": SOURCE,
            "forecast_horizon": h,
            "value": _point(r, h),
            **extra,
        }
        for r in range(N_ROUNDS)
        for h in HORIZONS
    ]
    return pd.DataFrame(rows)


def _data(**outturn_kwargs) -> DensityForecastData:
    data = DensityForecastData(outturns_data=_outturns(**outturn_kwargs))
    data.add_forecasts(_points(), data_check=False)
    return data


def _observable(r: int, h: int) -> np.ndarray:
    """Errors observable at round r for horizon h: rounds s < r whose target s + h is published, s + h <= r - 1."""
    errors = _errors()
    return np.array([errors[(s, h)] for s in range(r - h)])


def _density(data: DensityForecastData, r: int, h: int, source: str = OOS_SOURCE) -> pd.Series:
    d = data.density_forecasts
    sel = d[
        (d["source"] == source)
        & (d["vintage_date"] == _round_date(r))
        & (d["forecast_horizon"] == h)
        & (d["metric"] == "levels")
    ]
    return sel.sort_values("quantile").set_index("quantile")["value"]


def _diag_row(result: TestResult, r: int, h: int) -> pd.Series:
    df = result.to_df()
    row = df[(df["vintage_date"] == _round_date(r)) & (df["horizon"] == h)]
    assert len(row) == 1
    return row.iloc[0]


def test_add_density_end_to_end_synthetic():
    data = _data()

    result = add_density_from_oos_errors(data, metric="levels", min_observations=3, quantiles=LEVELS)

    assert isinstance(result, TestResult)
    assert set(data.density_forecasts["source"]) == {OOS_SOURCE}
    r, h = 20, 2
    errors = _observable(r, h)
    sigma = np.sqrt(np.mean(errors**2))
    got = _density(data, r, h)
    assert got.index.tolist() == pytest.approx(LEVELS)
    np.testing.assert_allclose(got.to_numpy(), _point(r, h) + norm.ppf(LEVELS) * sigma)
    assert got.loc[0.5] == pytest.approx(_point(r, h))
    row = _diag_row(result, r, h)
    assert row["n_errors"] == len(errors)
    assert row["sigma"] == pytest.approx(sigma)
    assert row["bias"] == pytest.approx(errors.mean())
    assert row["status"] == "ok"


def test_default_quantile_grid():
    data = _data()

    add_density_from_oos_errors(data, min_observations=3)

    got = _density(data, 20, 1)
    assert len(got) == 99
    assert got.index.min() == pytest.approx(0.01)
    assert got.index.max() == pytest.approx(0.99)
    assert got.loc[0.5] == pytest.approx(_point(20, 1))


def test_quantiles_always_include_median():
    data = _data()

    add_density_from_oos_errors(data, min_observations=3, quantiles=[0.1, 0.9])

    assert _density(data, 20, 1).index.tolist() == pytest.approx([0.1, 0.5, 0.9])


def test_min_observations_skips():
    data = _data()

    result = add_density_from_oos_errors(data, min_observations=10, quantiles=LEVELS)

    # Round 5, horizon 0 has 5 observable errors; round 20, horizon 0 has 20; round 0 has none.
    assert _diag_row(result, 5, 0)["status"] == "skipped_min_obs"
    assert _diag_row(result, 5, 0)["n_errors"] == 5
    assert _diag_row(result, 0, 0)["status"] == "skipped_min_obs"
    assert _diag_row(result, 0, 0)["n_errors"] == 0
    assert _diag_row(result, 20, 0)["status"] == "ok"
    assert _density(data, 5, 0).empty
    assert _density(data, 0, 0).empty
    assert not _density(data, 20, 0).empty
    skipped = result.to_df().query("status == 'skipped_min_obs'")
    assert (skipped["n_errors"] < 10).all()


def test_no_lookahead_end_to_end():
    r = 12
    vintage = _round_date(r)
    base = _data()
    perturbed = _data(shift_after=vintage, shift=5.0)

    for data in (base, perturbed):
        add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS)

    for h in HORIZONS:
        pd.testing.assert_series_equal(_density(base, r, h), _density(perturbed, r, h))
    # Later vintages see the perturbed outturns.
    assert not np.allclose(_density(base, 20, 0), _density(perturbed, 20, 0))


def test_centre_bias_corrected():
    data = _data()

    result = add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS, centre="bias_corrected")

    r, h = 20, 1
    errors = _observable(r, h)
    bias = errors.mean()
    scale = np.sqrt(np.mean(errors**2) - bias**2)
    np.testing.assert_allclose(_density(data, r, h).to_numpy(), _point(r, h) + bias + norm.ppf(LEVELS) * scale)
    assert _diag_row(result, r, h)["sigma"] == pytest.approx(scale)


def test_distribution_empirical():
    data = _data()

    add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS, distribution="empirical")

    r, h = 20, 3
    abs_errors = np.abs(_observable(r, h))
    q = np.asarray(LEVELS)
    expected = _point(r, h) + np.sign(q - 0.5) * np.quantile(abs_errors, np.abs(2 * q - 1))
    np.testing.assert_allclose(_density(data, r, h).to_numpy(), expected)


def test_scale_mae():
    data = _data()

    add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS, scale="mae")

    r, h = 18, 2
    sigma = np.mean(np.abs(_observable(r, h))) * np.sqrt(np.pi / 2)
    np.testing.assert_allclose(_density(data, r, h).to_numpy(), _point(r, h) + norm.ppf(LEVELS) * sigma)


def test_window_limits_rounds():
    data = _data()

    result = add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS, window=8)

    # Window counts the 8 rounds before round 20 (12..19); horizon 0 errors of all of them are published.
    r, h = 20, 0
    errors = _observable(r, h)[-8:]
    np.testing.assert_allclose(
        _density(data, r, h).to_numpy(), _point(r, h) + norm.ppf(LEVELS) * np.sqrt(np.mean(errors**2))
    )
    row = _diag_row(result, r, h)
    assert row["n_errors"] == 8
    assert row["window_start"] == _round_date(12)
    assert row["window_end"] == _round_date(19)


def test_estimator_sur_requires_window_and_rmse():
    data = _data()
    with pytest.raises(ValueError, match="window"):
        add_density_from_oos_errors(data, estimator="sur")
    with pytest.raises(ValueError, match="rmse"):
        add_density_from_oos_errors(data, estimator="sur", window=8, scale="mae")
    assert data.density_forecasts.empty


def test_estimator_sur_runs():
    data = _data()

    result = add_density_from_oos_errors(data, min_observations=1, quantiles=LEVELS, estimator="sur", window=8)

    status = result.to_df()["status"]
    assert set(status) <= STATUSES
    assert (status == "ok").any()
    assert not data.density_forecasts.empty
    assert _density(data, 20, 1).loc[0.5] == pytest.approx(_point(20, 1))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scale": "std"}, "scale"),
        ({"estimator": "gls"}, "estimator"),
        ({"distribution": "student_t"}, "distribution"),
        ({"centre": "mean"}, "centre"),
        ({"min_observations": 0}, "min_observations"),
        ({"min_observations": 2.5}, "min_observations"),
        ({"min_observations": True}, "min_observations"),
        ({"window": 0}, "window"),
        ({"k": "12"}, "k"),
        ({"estimator": "sur", "window": None}, "sur"),
        ({"estimator": "sur", "window": 8, "scale": "mae"}, "sur"),
        ({"estimator": "sur", "window": 8, "distribution": "empirical"}, "sur"),
        ({"distribution": "empirical", "centre": "bias_corrected"}, "empirical"),
        ({"quantiles": [0.0, 0.5]}, "quantiles"),
        ({"quantiles": [0.5, 1.2]}, "quantiles"),
        ({"quantiles": []}, "quantiles"),
        ({"source_suffix": ""}, "source_suffix"),
        ({"source_suffix": "  "}, "source_suffix"),
        ({"source_suffix": 3}, "source_suffix"),
        ({"sources": "unknown"}, "point forecasts"),
    ],
)
def test_invalid_combinations_raise(kwargs, match):
    data = _data()
    with pytest.raises(ValueError, match=match):
        add_density_from_oos_errors(data, **kwargs)
    assert data.density_forecasts.empty


def test_exclude_must_be_callable():
    with pytest.raises(TypeError, match="exclude"):
        add_density_from_oos_errors(_data(), exclude="covid")


def test_exclude_callable_applied():
    data = _data()

    def exclude(df: pd.DataFrame) -> pd.DataFrame:
        return df[df["vintage_date_forecast"] != _round_date(15)]

    result = add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS, exclude=exclude)

    assert _diag_row(result, 20, 0)["n_errors"] == 19
    assert result._metadata["parameters"]["exclude"] is True


def test_requires_density_forecast_data():
    fd = ForecastData(outturns_data=_outturns())
    fd.add_forecasts(_points(), data_check=False)
    with pytest.raises(TypeError, match="DensityForecastData"):
        add_density_from_oos_errors(fd)


def test_diagnostics_columns_and_status():
    data = _data()

    result = add_density_from_oos_errors(data, min_observations=5, quantiles=LEVELS, window=12)

    df = result.to_df()
    assert set(DIAGNOSTIC_COLUMNS) <= set(df.columns)
    assert set(df["status"]) <= STATUSES
    assert {"ok", "skipped_min_obs"} <= set(df["status"])
    assert not df.duplicated(["unique_id", "variable", "metric", "frequency", "vintage_date", "horizon"]).any()
    assert len(df) == N_ROUNDS * len(HORIZONS)
    assert (df["source"] == SOURCE).all()
    ok = df[df["status"] == "ok"]
    assert (ok["window_start"] <= ok["window_end"]).all()
    assert (ok["window_end"] < ok["vintage_date"]).all()
    params = result._metadata["parameters"]
    assert params["k"] == data.default_k
    assert params["window"] == 12
    assert params["min_observations"] == 5
    assert params["scale"] == "rmse"
    assert params["estimator"] == "ols"
    assert params["distribution"] == "normal"
    assert params["centre"] == "point"
    assert params["exclude"] is False
    assert result._metadata["test_name"] == "add_density_from_oos_errors"


def test_zero_spread_skipped():
    outturns = _outturns()
    data = DensityForecastData(outturns_data=outturns)
    perfect = _points()
    perfect["value"] = [_truth(FIRST_ROUND + r + h) for r in range(N_ROUNDS) for h in HORIZONS]
    data.add_forecasts(perfect, data_check=False)

    with pytest.warns(UserWarning, match="No densities"):
        result = add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS)

    assert _diag_row(result, 20, 0)["status"] == "skipped_zero_spread"
    assert data.density_forecasts.empty


def test_source_suffix():
    data = _data()

    add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS, source_suffix=" realtime")

    assert set(data.density_forecasts["source"]) == {"mpr realtime"}
    assert not _density(data, 20, 0, source="mpr realtime").empty


def test_extra_ids_preserved():
    data = DensityForecastData(outturns_data=_outturns())
    data.add_forecasts(_points(region="UK"), extra_ids=["region"], data_check=False)

    result = add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS)

    density = data.density_forecasts
    assert set(density["source"]) == {OOS_SOURCE}
    assert set(density["region"]) == {"UK"}
    assert set(density["unique_id"]) == {f"{OOS_SOURCE} + UK"}
    df = result.to_df()
    assert set(df["region"]) == {"UK"}
    assert set(df["source"]) == {SOURCE}


def test_future_targets_get_densities():
    data = _data()
    r, h = N_ROUNDS - 1, 3
    target = _end(FIRST_ROUND + r + h)
    assert not (data.df["date"] == target).any()

    result = add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS)

    got = _density(data, r, h)
    sigma = np.sqrt(np.mean(_observable(r, h) ** 2))
    np.testing.assert_allclose(got.to_numpy(), _point(r, h) + norm.ppf(LEVELS) * sigma)
    assert _diag_row(result, r, h)["status"] == "ok"


def test_method_matches_function():
    by_function, by_method = _data(), _data()
    kwargs = {"min_observations": 3, "quantiles": LEVELS, "window": 10, "centre": "bias_corrected"}

    expected = add_density_from_oos_errors(by_function, **kwargs)
    got = by_method.add_density_from_oos_errors(**kwargs)

    assert isinstance(got, TestResult)
    pd.testing.assert_frame_equal(got.to_df(), expected.to_df())
    pd.testing.assert_frame_equal(by_method.density_forecasts, by_function.density_forecasts)


def test_exported_from_package():
    from forecast_evaluation.density import add_density_from_oos_errors as from_density

    assert fe.add_density_from_oos_errors is add_density_from_oos_errors
    assert from_density is add_density_from_oos_errors
    assert "add_density_from_oos_errors" in fe.__all__


def test_output_usable_by_density_evaluation():
    data = _data()
    add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS)

    fitted = data.to_distribution("normal")
    table = fe.build_density_eval_table(fitted)
    pit = fe.compute_pit(fitted)

    assert not table.empty
    assert table["pit"].between(0, 1).all()
    assert len(pit) > 0


def test_estimator_sur_values_match_weights():
    from forecast_evaluation.density.oos_errors import _sur_weights

    data = _data()
    window, r = 8, 20

    result = add_density_from_oos_errors(data, min_observations=1, quantiles=LEVELS, estimator="sur", window=window)

    # The staircase is the last 8 rounds with observable errors, 12..19: cells with s + h <= r - 1.
    errors = _errors()
    cells = [(s, h) for h in HORIZONS for s in range(r - window, r) if s + h <= r - 1]
    horizons = np.array([h for _, h in cells])
    targets = np.array([s + h for s, h in cells])
    sigma2 = _sur_weights(horizons, targets) @ np.array([errors[c] ** 2 for c in cells])
    for h in HORIZONS:
        row = _diag_row(result, r, h)
        if sigma2[h] > 0:
            assert row["status"] == "ok"
            assert row["sigma"] == pytest.approx(np.sqrt(sigma2[h]))
        else:
            assert row["status"] == "sur_negative_fallback_ols"


def test_estimator_sur_hole_falls_back_to_ols():
    data = _data()

    def exclude(df: pd.DataFrame) -> pd.DataFrame:
        return df[df["vintage_date_forecast"] != _round_date(15)]

    result = add_density_from_oos_errors(
        data, min_observations=1, quantiles=LEVELS, estimator="sur", window=8, exclude=exclude
    )

    assert _diag_row(result, 20, 1)["status"] == "sur_incomplete_fallback_ols"


def test_rerun_same_settings_keeps_densities():
    data = _data()
    add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS)
    before = data.density_forecasts.copy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        add_density_from_oos_errors(data, min_observations=3, quantiles=LEVELS)

    pd.testing.assert_frame_equal(data.density_forecasts.reset_index(drop=True), before.reset_index(drop=True))


def test_add_density_fer_minimal(fer_minimal_fd):
    data = DensityForecastData()
    data.merge(fer_minimal_fd)
    variable = data.forecasts["variable"].iloc[0]

    result = add_density_from_oos_errors(data, variables=variable, k=12, min_observations=5)

    df = result.to_df()
    assert set(df["status"]) <= STATUSES
    assert (df["status"] == "ok").any()
    density = data.density_forecasts
    median = density[np.isclose(density["quantile"], 0.5)]
    points = data.forecasts.assign(source=data.forecasts["source"] + " oos")
    merged = median.merge(points, on=["date", "vintage_date", "variable", "metric", "source"], suffixes=("", "_point"))
    assert not merged.empty
    np.testing.assert_allclose(merged["value"], merged["value_point"])
