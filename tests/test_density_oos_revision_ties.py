"""Real-time OOS densities must count forecast errors, not releases."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from forecast_evaluation.data.DensityForecastData import DensityForecastData
from forecast_evaluation.density.oos_errors import _observable_errors


def _data(*, shuffled=False, nonfinite=False):
    outturns = pd.DataFrame(
        [
            ("2025-03-31", "2025-04-29", 110.0),
            ("2025-03-31", "2025-06-20", 113.0),
            ("2025-03-31", "2025-07-21", 500.0),  # later maturity, not a k=0 tie
            ("2025-06-30", "2025-07-20", 202.0),
            ("2025-06-30", "2025-09-15", np.inf if nonfinite else 208.0),
        ],
        columns=["date", "vintage_date", "value"],
    )
    forecasts = pd.DataFrame(
        [
            ("2025-03-31", "2025-01-16", 100.0),
            ("2025-06-30", "2025-05-15", 200.0),
            ("2025-09-30", "2025-08-10", 300.0),
            ("2025-12-31", "2025-10-15", 400.0),
        ],
        columns=["date", "vintage_date", "value"],
    )
    for frame in (outturns, forecasts):
        frame["date"] = pd.to_datetime(frame["date"])
        frame["vintage_date"] = pd.to_datetime(frame["vintage_date"])
        frame["variable"], frame["frequency"], frame["metric"] = "gdp", "Q", "levels"
    forecasts = forecasts.assign(source="mpr", forecast_horizon=0)
    if shuffled:
        outturns = outturns.sample(frac=1, random_state=47).reset_index(drop=True)
        forecasts = forecasts.sample(frac=1, random_state=48).reset_index(drop=True)
    data = DensityForecastData(outturns_data=outturns)
    data.add_forecasts(forecasts, data_check=False)
    return data


@pytest.mark.parametrize("shuffled", [False, True])
def test_density_uses_latest_eligible_release_of_the_selected_maturity(shuffled):
    data = _data(shuffled=shuffled)
    levels = [0.1, 0.5, 0.9]
    summary = data.add_density_from_oos_errors(k=0, min_observations=1, quantiles=levels).to_df()
    summary = summary.set_index("vintage_date")
    by_date = {
        # June revision was not known in May.
        "2025-05-15": (200.0, [10.0]),
        # September revision was not known in August; the July revision of Q1
        # is in a later maturity bucket, so the June revision still wins.
        "2025-08-10": (300.0, [13.0, 2.0]),
        "2025-10-15": (400.0, [13.0, 8.0]),
    }
    for when, (point, errors) in by_date.items():
        x = np.array(errors)
        bias = x.mean()
        sigma = np.sqrt(np.mean(x**2))
        row = summary.loc[pd.Timestamp(when)]
        assert row["n_errors"] == len(x)
        assert row["bias"] == pytest.approx(bias)
        assert row["sigma"] == pytest.approx(sigma)
        assert row["status"] == "ok"
        result = data.density_forecasts
        actual = result.loc[result["vintage_date"] == when].sort_values("quantile")
        np.testing.assert_allclose(actual["value"], point + norm.ppf(levels) * sigma)

    # k=1 uses the later Q1 revision and falls back to k=0 for Q2.
    other = _data(shuffled=shuffled)
    row = (
        other.add_density_from_oos_errors(k=1, min_observations=1, quantiles=levels)
        .to_df()
        .set_index("vintage_date")
        .loc[pd.Timestamp("2025-10-15")]
    )
    assert row["n_errors"] == 2
    assert row["bias"] == pytest.approx((400 + 8) / 2)


def test_releases_cannot_satisfy_minimum_observations():
    data = _data()
    with pytest.warns(UserWarning, match="No densities were added"):
        result = data.add_density_from_oos_errors(k=0, min_observations=3)
    row = result.to_df().set_index("vintage_date").loc[pd.Timestamp("2025-10-15")]
    assert row["n_errors"] == 2
    assert row["status"] == "skipped_min_obs"
    assert data.density_forecasts.empty


def test_nonfinite_selected_release_is_not_an_observation():
    data = _data(nonfinite=True)
    result = data.add_density_from_oos_errors(k=0, min_observations=2).to_df().set_index("vintage_date")
    row = result.loc[pd.Timestamp("2025-10-15")]
    assert row["n_errors"] == 1
    assert row["status"] == "skipped_min_obs"
    assert not (data.density_forecasts["vintage_date"] == "2025-10-15").any()


def test_one_release_keeps_different_origins_targets_and_series():
    data = _data()
    main = data.df
    base = main.query("metric == 'levels' and k == 0").copy()
    subset = base[base["date"] == "2025-03-31"].copy()
    origin = subset.assign(vintage_date_forecast=pd.Timestamp("2025-02-03"))
    series = subset.assign(unique_id="mpr + another model")
    expanded = pd.concat([base, origin, series], ignore_index=True)
    # Coalesce an exact retransmission of the latest release, independent of
    # row order; do not merge a different origin or series.
    latest = subset[subset["vintage_date_outturn"] == "2025-06-20"]
    assert len(latest) == 1
    repeated = pd.concat([expanded, latest], ignore_index=True)
    seen = _observable_errors(repeated.sample(frac=1, random_state=5), "2025-10-15", k=0)
    got = set(
        zip(
            seen["vintage_date_forecast"].dt.strftime("%Y-%m-%d"),
            seen["date"].dt.strftime("%Y-%m-%d"),
            seen["unique_id"],
        )
    )
    assert got == {
        ("2025-01-16", "2025-03-31", "mpr"),
        ("2025-02-03", "2025-03-31", "mpr"),
        ("2025-01-16", "2025-03-31", "mpr + another model"),
        ("2025-05-15", "2025-06-30", "mpr"),
    }
    assert len(seen) == len(got)
    assert seen.loc[seen["date"] == "2025-03-31", "forecast_error"].tolist() == [13.0] * 3
    conflict = pd.concat([seen, seen.iloc[[0]].assign(forecast_error=1234.0)], ignore_index=True)
    for order in (conflict, conflict.iloc[::-1]):
        with pytest.raises(ValueError, match="Conflicting matched rows"):
            _observable_errors(order, "2025-10-15", k=0)


def test_release_accounting_and_strict_dated_mode():
    data = _data(nonfinite=True)
    result = (
        data.add_density_from_oos_errors(k=0, min_observations=1, include_support=True, require_outturn_vintages=True)
        .to_df()
        .set_index("vintage_date")
    )
    keys = ["n_release_rows", "n_repeated_release_rows", "n_nonfinite_errors", "n_errors"]
    assert result.loc[pd.Timestamp("2025-01-16"), keys].tolist() == [0, 0, 0, 0]
    assert result.loc[pd.Timestamp("2025-05-15"), keys].tolist() == [1, 0, 0, 1]
    assert result.loc[pd.Timestamp("2025-08-10"), keys].tolist() == [3, 1, 0, 2]
    assert result.loc[pd.Timestamp("2025-10-15"), keys].tolist() == [4, 2, 1, 1]

    undated = DensityForecastData(outturn_vintages=False)
    with pytest.raises(ValueError, match="require_outturn_vintages"):
        undated.add_density_from_oos_errors(require_outturn_vintages=True)


def test_window_uses_issued_rounds_even_without_a_future_match():
    data = _data()
    result = (
        data.add_density_from_oos_errors(k=0, window=2, min_observations=1, include_support=True)
        .to_df()
        .set_index("vintage_date")
    )
    row = result.loc[pd.Timestamp("2025-10-15")]
    # September has no matched release, ever, but occupies one of the last
    # two issued rounds. Q1 does not backfill the window.
    assert row["n_errors"] == 1
    assert row["n_release_rows"] == 2
    assert row["n_repeated_release_rows"] == 1
    assert row["window_start"] == row["window_end"] == pd.Timestamp("2025-05-15")
    assert row["sigma"] == pytest.approx(8.0)


def test_maturity_fallback_is_per_forecast_after_exclusion():
    data = _data()
    rows = data.df.loc[data.df["date"] == "2025-03-31"]
    two_origins = pd.concat([rows, rows.assign(vintage_date_forecast=pd.Timestamp("2025-02-03"))])
    filtered = _observable_errors(
        two_origins,
        "2025-10-15",
        k=1,
        exclude=lambda d: d.loc[(d["vintage_date_forecast"] == "2025-01-16") | (d["k"] < 1)],
    ).set_index("vintage_date_forecast")
    assert filtered.loc[pd.Timestamp("2025-01-16"), "forecast_error"] == 400.0
    assert filtered.loc[pd.Timestamp("2025-02-03"), "forecast_error"] == 13.0


def test_exclusion_callback_cannot_inspect_future_release_vintage():
    data = _data()
    allowed = pd.Timestamp("2025-05-15")
    row = (
        data.add_density_from_oos_errors(
            k=0,
            min_observations=1,
            exclude=lambda d: d.loc[d["latest_vintage"] <= allowed],
        )
        .to_df()
        .set_index("vintage_date")
        .loc[allowed]
    )
    # The latest visible release of 2025Q1 was on 29 April. The June and
    # July releases cannot change the callback's view in May.
    assert row["n_errors"] == 1
    assert row["sigma"] == pytest.approx(10.0)


def test_strict_mode_rejects_mixed_observed_and_missing_dates(monkeypatch):
    data = _data()
    outturns = data.outturns.copy()
    # Normal ingestion already rejects missing dated vintages. The view is
    # mutable, so validate what the strict workflow is actually about to use,
    # before the matched table can discard NaT.
    outturns.loc[outturns.index[0], "vintage_date"] = pd.NaT
    monkeypatch.setattr(DensityForecastData, "outturns", property(lambda _: outturns))
    with pytest.raises(ValueError, match="require_outturn_vintages"):
        data.add_density_from_oos_errors(require_outturn_vintages=True)
    assert data.density_forecasts.empty


def test_support_is_visible_even_with_no_finite_errors_in_horizon():
    data = _data(nonfinite=True)
    result = (
        data.add_density_from_oos_errors(
            k=0, min_observations=1, include_support=True, exclude=lambda d: d[d["date"] == "2025-06-30"]
        )
        .to_df()
        .set_index("vintage_date")
    )
    row = result.loc[pd.Timestamp("2025-10-15")]
    assert row[["n_release_rows", "n_repeated_release_rows", "n_nonfinite_errors", "n_errors"]].tolist() == [2, 1, 1, 0]
    assert row["status"] == "skipped_min_obs"
    assert pd.isna(row["sigma"])


def test_latest_release_seen_by_callback_is_not_defined_by_window_membership():
    data = _data()
    initial = data.df.loc[(data.df["date"] == "2025-03-31") & (data.df["k"] == 0)]
    recent = initial.loc[initial["vintage_date_outturn"] == "2025-04-29"].assign(
        vintage_date_forecast=pd.Timestamp("2025-02-03")
    )
    rows = pd.concat([initial, recent], ignore_index=True)
    selected = _observable_errors(
        rows,
        "2025-06-21",
        k=0,
        window=1,
        exclude=lambda d: d[d["latest_vintage"] == "2025-06-20"],
    )
    assert selected["vintage_date_forecast"].tolist() == [pd.Timestamp("2025-02-03")]
    assert selected["vintage_date_outturn"].tolist() == [pd.Timestamp("2025-04-29")]
