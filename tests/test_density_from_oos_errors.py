from types import SimpleNamespace

import pandas as pd
import pytest

from forecast_evaluation.core.main_table import compute_k
from forecast_evaluation.density.oos_errors import _observable_errors, _resolve_k
from forecast_evaluation.utils import filter_k

ROUNDS = pd.date_range("2015-01-01", periods=12, freq="QS")
MONTHLY_ROUNDS = pd.date_range("2015-01-01", periods=24, freq="MS")
HORIZONS = range(4)
N_OUTTURN_VINTAGES = 16
TARGET_KEYS = ["source", "unique_id", "variable", "metric", "frequency", "vintage_date_forecast", "date"]


def _period_end(period: pd.Period) -> pd.Timestamp:
    return period.end_time.normalize()


def _matched_table(rounds_by_series: dict[str, pd.DatetimeIndex] | None = None, freq: str = "Q") -> pd.DataFrame:
    """Matched table with period-end targets; the outturn at maturity k is published at the start of period +k+1."""
    if rounds_by_series is None:
        rounds_by_series = {"mpr": ROUNDS, "model": ROUNDS[::2]}
    rows = []
    for source, rounds in rounds_by_series.items():
        for vintage_forecast in rounds:
            for h in HORIZONS:
                target = vintage_forecast.to_period(freq) + h
                for k in range(N_OUTTURN_VINTAGES):
                    rows.append(
                        {
                            "date": _period_end(target),
                            "variable": "gdpkp",
                            "vintage_date_forecast": vintage_forecast,
                            "vintage_date_outturn": (target + k + 1).start_time,
                            "unique_id": source,
                            "metric": "pop",
                            "frequency": freq,
                            "forecast_horizon": h,
                            "target_minus_vintage": h,
                            "value_forecast": 1.0,
                            "value_outturn": 1.0 + 0.1 * k,
                            "k": k,
                            "latest_vintage": (target + N_OUTTURN_VINTAGES).start_time,
                            "source": source,
                        }
                    )
    df = pd.DataFrame(rows)
    df["forecast_error"] = df["value_outturn"] - df["value_forecast"]
    return df


def _no_vintage_table() -> pd.DataFrame:
    """Matched table as built with ``outturn_vintages=False``: one outturn per target, no vintage information."""
    df = _matched_table()
    df = df[df["k"] == 0].copy()
    df["vintage_date_outturn"] = pd.NaT
    df["latest_vintage"] = pd.NaT
    return df.reset_index(drop=True)


def _cut(df: pd.DataFrame, vintage: pd.Timestamp) -> pd.DataFrame:
    return df[(df["vintage_date_forecast"] < vintage) & (df["vintage_date_outturn"] <= vintage)]


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values([c for c in TARGET_KEYS if c in df.columns]).reset_index(drop=True)


def _rounds(result: pd.DataFrame, source: str) -> list[pd.Timestamp]:
    return sorted(pd.to_datetime(result.loc[result["source"] == source, "vintage_date_forecast"].unique()))


@pytest.fixture
def matched() -> pd.DataFrame:
    return _matched_table()


@pytest.mark.parametrize("freq", ["Q", "M"])
def test_fixture_k_consistent_with_compute_k(freq):
    rounds = ROUNDS if freq == "Q" else MONTHLY_ROUNDS
    df = _matched_table({"mpr": rounds}, freq=freq)

    recomputed = compute_k(df.drop(columns="k"), freq)

    assert len(recomputed) == len(df)
    assert (recomputed["k"] == df["k"]).all()
    assert df["date"].dt.is_month_end.all()


def test_observable_errors_no_lookahead(matched):
    vintage = ROUNDS[8]

    result = _observable_errors(matched, vintage, k=12)

    assert not result.empty
    assert (result["vintage_date_forecast"] < vintage).all()
    assert (result["vintage_date_outturn"] <= vintage).all()


@pytest.mark.parametrize("k", [0, 4, 12])
def test_observable_errors_k_matches_filter_k(matched, k):
    vintage = ROUNDS[8]

    result = _observable_errors(matched, vintage, k=k)

    expected = filter_k(_cut(matched, vintage), k)
    pd.testing.assert_frame_equal(_sorted(result), _sorted(expected))


def test_observable_errors_capped_k_uses_most_mature_available(matched):
    vintage = ROUNDS[6]

    result = _observable_errors(matched, vintage, k=12)

    quarters_since_target = (vintage.to_period("Q") - result["date"].dt.to_period("Q")).map(lambda x: x.n)
    assert (result["k"] == (quarters_since_target - 1).clip(upper=12)).all()
    assert result["k"].max() < 12


def test_observable_errors_k0_is_first_release(matched):
    result = _observable_errors(matched, ROUNDS[8], k=0)

    assert (result["k"] == 0).all()
    expected_release = (result["date"].dt.to_period("Q") + 1).map(lambda p: p.start_time)
    assert (result["vintage_date_outturn"] == expected_release).all()


def test_observable_errors_one_row_per_forecast_target(matched):
    result = _observable_errors(matched, ROUNDS[10], k=4)

    assert not result.duplicated(TARGET_KEYS).any()
    assert list(result.columns) == list(matched.columns)
    assert result.index.equals(pd.RangeIndex(len(result)))


def test_observable_errors_rolling_window_rounds(matched):
    result = _observable_errors(matched, ROUNDS[10], k=12, window=3)

    assert _rounds(result, "mpr") == list(ROUNDS[7:10])
    assert _rounds(result, "model") == list(ROUNDS[[4, 6, 8]])


def test_observable_errors_window_counts_unpublished_rounds(matched):
    vintage = ROUNDS[10] + pd.Timedelta(days=1)

    result = _observable_errors(matched, vintage, k=12, window=3)

    # Round 10 precedes V but none of its outturns are out yet; it still uses up a window slot.
    assert _rounds(result, "mpr") == list(ROUNDS[8:10])
    assert _rounds(result, "model") == list(ROUNDS[[6, 8]])


def test_observable_errors_window_is_per_series(matched):
    result = _observable_errors(matched, ROUNDS[11], k=12, window=2)

    assert _rounds(result, "mpr") == list(ROUNDS[9:11])
    assert _rounds(result, "model") == list(ROUNDS[[8, 10]])


def test_observable_errors_window_monthly_counts_monthly_rounds():
    df = _matched_table({"mpr": MONTHLY_ROUNDS}, freq="M")

    result = _observable_errors(df, MONTHLY_ROUNDS[20], k=12, window=12)

    assert _rounds(result, "mpr") == list(MONTHLY_ROUNDS[8:20])
    assert (result["vintage_date_outturn"] <= MONTHLY_ROUNDS[20]).all()


def test_observable_errors_window_none_is_expanding(matched):
    vintage = ROUNDS[10]

    expanding = _observable_errors(matched, vintage, k=12)
    wide_window = _observable_errors(matched, vintage, k=12, window=100)

    pd.testing.assert_frame_equal(_sorted(expanding), _sorted(wide_window))


@pytest.mark.parametrize("window", [0, -1, 2.5, True, "3"])
def test_observable_errors_invalid_window_raises(matched, window):
    with pytest.raises(ValueError, match="window"):
        _observable_errors(matched, ROUNDS[8], k=12, window=window)


def test_observable_errors_exclude_callable(matched):
    vintage = ROUNDS[10]

    def exclude(df: pd.DataFrame) -> pd.DataFrame:
        return df[df["vintage_date_forecast"] != ROUNDS[9]]

    result = _observable_errors(matched, vintage, k=12, exclude=exclude)
    windowed = _observable_errors(matched, vintage, k=12, window=3, exclude=exclude)

    expected = filter_k(exclude(_cut(matched, vintage)), 12)
    # The original latest_vintage is an all-time maximum. The callback and
    # its result see the latest release actually available at this vintage.
    pd.testing.assert_frame_equal(
        _sorted(result).drop(columns="latest_vintage"), _sorted(expected).drop(columns="latest_vintage")
    )
    assert result["latest_vintage"].between(result["vintage_date_outturn"], vintage).all()
    # The excluded round keeps its window slot; no older round is pulled in.
    assert _rounds(windowed, "mpr") == list(ROUNDS[7:9])


def test_observable_errors_no_outturn_vintages_warns_and_uses_date_cutoff():
    df = _no_vintage_table()
    vintage = ROUNDS[8]

    with pytest.warns(UserWarning, match="approximate") as record:
        result = _observable_errors(df, vintage, k=12)

    message = str(record[0].message)
    assert "target date" in message
    assert "real-time" in message
    expected = df[(df["vintage_date_forecast"] < vintage) & (df["date"] < vintage)]
    assert not result.empty
    pd.testing.assert_frame_equal(_sorted(result), _sorted(expected))


def test_observable_errors_no_outturn_vintages_window_uses_calendar_rounds():
    df = _no_vintage_table()

    with pytest.warns(UserWarning, match="approximate"):
        result = _observable_errors(df, ROUNDS[10], k=12, window=3)

    assert _rounds(result, "mpr") == list(ROUNDS[7:10])


def test_observable_errors_vintage_as_string(matched):
    vintage = ROUNDS[8]

    from_str = _observable_errors(matched, vintage.strftime("%Y-%m-%d"), k=12, window=3)
    from_ts = _observable_errors(matched, vintage, k=12, window=3)

    pd.testing.assert_frame_equal(from_str, from_ts)


@pytest.mark.parametrize("window", [None, 3])
def test_observable_errors_vintage_before_first_round_is_empty(matched, window):
    result = _observable_errors(matched, ROUNDS[0], k=12, window=window)

    assert result.empty
    assert list(result.columns) == list(matched.columns)


def test_observable_errors_empty_input_passes_through(matched):
    empty = matched.iloc[0:0]

    result = _observable_errors(empty, ROUNDS[8], k=12, window=3)

    assert result.empty
    assert list(result.columns) == list(matched.columns)


def test_observable_errors_without_latest_vintage_column(matched):
    vintage = ROUNDS[8]

    result = _observable_errors(matched.drop(columns="latest_vintage"), vintage, k=0)

    assert not result.empty
    assert (result["vintage_date_outturn"] <= vintage).all()


def test_observable_errors_does_not_mutate_input(matched):
    original = matched.copy()

    _observable_errors(matched, ROUNDS[8], k=12, window=2, exclude=lambda d: d[d["source"] == "mpr"])

    pd.testing.assert_frame_equal(matched, original)


def test_observable_errors_matches_filter_k_on_fer_minimal(fer_minimal_fd):
    df = fer_minimal_fd.df
    assert df["latest_vintage"].notna().any()
    rounds = sorted(df["vintage_date_forecast"].unique())
    vintage = pd.Timestamp(rounds[len(rounds) // 2])

    result = _observable_errors(df, vintage, k=12)

    expected = filter_k(_cut(df, vintage), 12)
    assert not result.empty
    assert (result["vintage_date_outturn"] <= vintage).all()
    pd.testing.assert_frame_equal(_sorted(result), _sorted(expected))


def test_resolve_k_none_uses_default_k(fer_minimal_fd):
    assert _resolve_k(None, fer_minimal_fd) == fer_minimal_fd.default_k
    assert _resolve_k(None, SimpleNamespace(default_k=4)) == 4


def test_resolve_k_int():
    assert _resolve_k(0, SimpleNamespace(default_k=12)) == 0
    assert _resolve_k(8, SimpleNamespace(default_k=12)) == 8


@pytest.mark.parametrize("k", [True, "12", "latest", 4.0])
def test_resolve_k_invalid_raises(k):
    with pytest.raises(ValueError, match="k"):
        _resolve_k(k, SimpleNamespace(default_k=12))
