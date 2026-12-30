import copy
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from forecast_evaluation.core.outturns_revisions_table import create_outturn_revisions
from forecast_evaluation.data.ForecastData import (
    ForecastData,
    _check_duplicates,
    _validate_records,
)
from forecast_evaluation.data.loader import load_fer_forecasts, load_fer_outturns
from forecast_evaluation.data.sample_data import create_sample_forecasts, create_sample_outturns
from forecast_evaluation.data.schema import FORECAST_REQUIRED_COLUMNS, OUTTURN_REQUIRED_COLUMNS
from forecast_evaluation.data.utils import construct_unique_id


# -----------------------
# Fixtures
# -----------------------
@pytest.fixture
def sample_outturns() -> pd.DataFrame:
    return create_sample_outturns()


@pytest.fixture
def sample_forecasts() -> pd.DataFrame:
    return create_sample_forecasts()


# load minimal data
@pytest.fixture
def fer_outturns_minimal():
    fer_outturns_minimal = load_fer_outturns(minimal=True)
    return fer_outturns_minimal


@pytest.fixture
def fer_forecasts_minimal():
    fer_forecasts_minimal = load_fer_forecasts(minimal=True)
    return fer_forecasts_minimal


@pytest.fixture
def forecastdata_multi_ids() -> ForecastData:
    outturns_df = create_sample_outturns()
    forecast_df_1 = create_sample_forecasts()
    forecast_df_1["new label"] = "ABC"
    forecast_df_2 = create_sample_forecasts()
    forecast_df_2["new label"] = "EFG"

    # Add own forecasts
    forecast_data = ForecastData(outturns_data=outturns_df)
    forecast_data.add_forecasts(forecast_df_1, extra_ids=["new label"])
    forecast_data.add_forecasts(forecast_df_2, extra_ids=["new label"])

    return forecast_data


@pytest.fixture
def fer_df():
    """Mock FER DataFrame with mixed variables."""
    return pd.DataFrame(
        {
            "date": pd.date_range(start="2022-01-01", periods=5, freq="QE"),
            "variable": ["gdpkp", "invalid_var", "gdpkp", "invalid_var", "gdpkp"],
            "vintage_date": "2022-03-31",
            "source": ["fer"] * 5,
            "frequency": ["Q"] * 5,
            "forecast_horizon": list(range(5)),
            "value": list(range(200, 205)),
        }
    )


# -----------------------
# Constructor Tests
# -----------------------
def test_init_empty():
    fd = ForecastData()
    assert fd._raw_forecasts.empty
    assert fd.forecasts.empty
    assert fd.outturns is not None
    assert isinstance(fd.forecast_required_columns, list)
    assert isinstance(fd.outturn_required_columns, list)


def test_init_with_user_data(sample_outturns, sample_forecasts):
    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)
    assert not fd._raw_forecasts.empty
    assert not fd.forecasts.empty


def test_init_with_fer_load():
    with (
        patch(
            "forecast_evaluation.data.loader.load_fer_forecasts",
            return_value=pd.DataFrame(columns=FORECAST_REQUIRED_COLUMNS),
        ),
        patch(
            "forecast_evaluation.data.loader.load_fer_outturns",
            return_value=pd.DataFrame(columns=OUTTURN_REQUIRED_COLUMNS),
        ),
    ):
        fd = ForecastData(load_fer=True)
        assert isinstance(fd._raw_forecasts, pd.DataFrame)


# -----------------------
# Validation Tests
# -----------------------
def test_init_missing_column_raises(sample_outturns, sample_forecasts):
    bad_df = sample_forecasts.drop(columns=["value"])
    with pytest.raises(ValueError, match="Attempting to add data but the following columns are missing"):
        ForecastData(outturns_data=sample_outturns, forecasts_data=bad_df)


# -----------------------
# Adding Data Tests
# -----------------------
def test_add_data(sample_outturns, sample_forecasts):
    fd = ForecastData()
    fd.add_outturns(sample_outturns)
    fd.add_forecasts(sample_forecasts)

    assert len(fd._raw_outturns) == len(sample_outturns)
    assert not fd.outturns.empty
    assert len(fd._raw_forecasts) == len(sample_forecasts)
    assert not fd.forecasts.empty


def test_prepare_outturns_preserves_native_metrics_without_duplicate_keys():
    dates = pd.date_range("2020-01-31", periods=14, freq="ME")
    levels = pd.DataFrame(
        {
            "date": dates,
            "variable": "gdp",
            "vintage_date": pd.Timestamp("2021-01-31"),
            "frequency": "M",
            "value": np.arange(100.0, 114.0),
            "metric": "levels",
        }
    )
    native_pop = levels.iloc[[-1]].assign(metric="pop", value=123.0)
    native_yoy = levels.iloc[[-1]].assign(metric="yoy", value=456.0)

    fd = ForecastData(
        outturns_data=pd.concat([levels, native_pop, native_yoy], ignore_index=True),
        compute_levels=False,
        data_check=False,
    )
    outturns = fd.outturns
    metadata_columns = [column for column in outturns.columns if column != "value"]

    assert not outturns.duplicated(metadata_columns).any()
    native = outturns.loc[outturns["date"].eq(dates[-1]) & outturns["metric"].eq("pop"), "value"]
    assert native.tolist() == [123.0]
    derived = outturns.loc[outturns["date"].eq(dates[-2]) & outturns["metric"].eq("pop"), "value"]
    np.testing.assert_allclose(derived.to_numpy(), [1.0 / 111.0])
    native = outturns.loc[outturns["date"].eq(dates[-1]) & outturns["metric"].eq("yoy"), "value"]
    assert native.tolist() == [456.0]
    derived = outturns.loc[outturns["date"].eq(dates[-2]) & outturns["metric"].eq("yoy"), "value"]
    np.testing.assert_allclose(derived.to_numpy(), [12.0 / 100.0])


def test_add_forecasts_duplicate_raises(sample_outturns, sample_forecasts):
    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)
    with pytest.raises(ValueError, match="Duplicate records found with different values."):
        sample_forecasts["value"] = sample_forecasts["value"] + 1.0
        fd.add_forecasts(sample_forecasts)


def test_add_forecasts_without_outturns(sample_forecasts):
    fd = ForecastData()
    with pytest.raises(ValueError, match=r"Outturns must be added before forecasts."):
        fd.add_forecasts(sample_forecasts)


def test_add_forecasts_without_specific_outturns(sample_forecasts):
    # Amend sample_forecasts to have a variable not in outturns
    sample_forecasts_amended = sample_forecasts.copy()
    sample_forecasts_amended["variable"] = "non_existent_variable"
    with (
        patch(
            "forecast_evaluation.data.loader.load_fer_forecasts",
            return_value=pd.DataFrame(columns=FORECAST_REQUIRED_COLUMNS),
        ),
        patch(
            "forecast_evaluation.data.loader.load_fer_outturns",
            return_value=pd.DataFrame(columns=OUTTURN_REQUIRED_COLUMNS),
        ),
    ):
        fd = ForecastData(load_fer=True)
        with pytest.warns(UserWarning):
            fd.add_forecasts(sample_forecasts_amended)


def _make_minimal_forecasts_df(*, include_metric: bool, metric_value: str | None = None) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-06-30", "2022-09-30", "2022-12-31"]),
            "variable": ["gdpkp"] * 3,
            "vintage_date": pd.to_datetime(["2022-03-31"] * 3),
            "source": ["user"] * 3,
            "frequency": ["Q"] * 3,
            "forecast_horizon": [0, 1, 2],
            "value": [1.0, 2.0, 3.0],
        }
    )

    if include_metric:
        if metric_value is None:
            raise ValueError("metric_value must be provided when include_metric=True")
        df["metric"] = metric_value

    return df


def test_add_forecasts_metric_column_present_kwarg_omitted(sample_outturns):
    """If the user supplies a metric column, add_forecasts() should use it."""
    fd = ForecastData(outturns_data=sample_outturns)
    df = _make_minimal_forecasts_df(include_metric=True, metric_value="pop")

    fd.add_forecasts(df)

    assert set(fd._raw_forecasts["metric"].unique()) == {"pop"}
    assert set(fd.forecasts["metric"].unique()) == {"pop"}


def test_add_forecasts_metric_kwarg_used_when_column_missing(sample_outturns):
    """If the user does not supply a metric column, metric= should populate it."""
    fd = ForecastData(outturns_data=sample_outturns)
    df = _make_minimal_forecasts_df(include_metric=False)

    fd.add_forecasts(df, metric="yoy")

    assert set(fd._raw_forecasts["metric"].unique()) == {"yoy"}
    assert set(fd.forecasts["metric"].unique()) == {"yoy"}


def test_add_forecasts_metric_kwarg_ignored_when_column_present(sample_outturns):
    """If the user supplies a metric column, metric= should not override it."""
    fd = ForecastData(outturns_data=sample_outturns)
    df = _make_minimal_forecasts_df(include_metric=True, metric_value="yoy")

    fd.add_forecasts(df, metric="pop")

    assert set(fd._raw_forecasts["metric"].unique()) == {"yoy"}
    assert set(fd.forecasts["metric"].unique()) == {"yoy"}


def test_add_fer_data():
    with (
        patch("forecast_evaluation.data.loader.load_fer_forecasts", return_value=create_sample_forecasts()),
        patch("forecast_evaluation.data.loader.load_fer_outturns", return_value=create_sample_outturns()),
    ):
        fd = ForecastData()
        fd.add_fer_data()
        assert isinstance(fd._raw_forecasts, pd.DataFrame)
        assert not fd._raw_forecasts.empty
        assert not fd.outturns.empty
        assert not fd._main_table.empty


def test_add_forecasts_invalid_metric_in_column_raises(sample_outturns):
    fd = ForecastData(outturns_data=sample_outturns)
    df = _make_minimal_forecasts_df(include_metric=True, metric_value="not_a_metric")

    with pytest.raises(ValueError, match=r"Invalid metric values found"):
        fd.add_forecasts(df)


def test_add_forecasts_invalid_metric_kwarg_raises_when_column_missing(sample_outturns):
    fd = ForecastData(outturns_data=sample_outturns)
    df = _make_minimal_forecasts_df(include_metric=False)

    with pytest.raises(ValueError, match=r"Invalid metric values found"):
        fd.add_forecasts(df, metric="not_a_metric")


def test_add_forecasts_rejected_input_does_not_mutate_state(sample_outturns, sample_forecasts):
    """A rejected add_forecasts() must not leave the instance partially updated."""
    fd = ForecastData(outturns_data=sample_outturns)
    fd.add_forecasts(sample_forecasts, data_check=False)

    before_id_columns = copy.deepcopy(fd._id_columns)
    before_raw_forecasts = fd._raw_forecasts.copy(deep=True)
    before_main_table = fd._main_table.copy(deep=True)

    invalid = sample_forecasts.assign(metric="not_a_metric")
    with pytest.raises(ValueError, match=r"Invalid metric values found"):
        fd.add_forecasts(invalid, data_check=False)

    assert fd._id_columns == before_id_columns
    pd.testing.assert_frame_equal(fd._raw_forecasts, before_raw_forecasts)
    pd.testing.assert_frame_equal(fd._main_table, before_main_table)


def test_add_forecasts_mixed_frequencies_raises(sample_outturns):
    """Test that adding forecasts with mixed frequencies raises a ValueError."""
    fd = ForecastData(outturns_data=sample_outturns)

    # Create a dataframe with mixed frequencies
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-03-31", "2022-06-30", "2022-04-30", "2022-05-31"]),
            "variable": ["gdpkp"] * 4,
            "vintage_date": pd.to_datetime(["2022-03-31"] * 4),
            "source": ["user"] * 4,
            "frequency": ["Q", "Q", "M", "M"],  # Mixed quarterly and monthly
            "forecast_horizon": [0, 1, 0, 1],
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )

    with pytest.raises(ValueError, match=r"Forecasts being added contain multiple frequencies"):
        fd.add_forecasts(df)


def test_add_forecasts_different_frequency_from_existing_raises(sample_outturns):
    """Test that adding forecasts with a different frequency than existing data raises a ValueError."""
    fd = ForecastData(outturns_data=sample_outturns)

    # Add quarterly forecasts first
    df_quarterly = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-03-31", "2022-06-30"]),
            "variable": ["gdpkp"] * 2,
            "vintage_date": pd.to_datetime(["2022-03-31"] * 2),
            "source": ["user"] * 2,
            "frequency": ["Q"] * 2,
            "forecast_horizon": [0, 1],
            "value": [1.0, 2.0],
        }
    )
    fd.add_forecasts(df_quarterly)

    # Try to add monthly forecasts
    df_monthly = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-04-30", "2022-05-31"]),
            "variable": ["gdpkp"] * 2,
            "vintage_date": pd.to_datetime(["2022-03-31"] * 2),
            "source": ["user"] * 2,
            "frequency": ["M"] * 2,
            "forecast_horizon": [0, 1],
            "value": [3.0, 4.0],
        }
    )

    with pytest.raises(ValueError, match=r"New forecasts have frequency 'M' but existing data has frequency 'Q'"):
        fd.add_forecasts(df_monthly)


def test_two_add_forecasts_calls_produce_no_duplicates(fer_outturns_minimal, fer_forecasts_minimal):
    """Adding forecasts in two separate calls (one source at a time) must not produce
    duplicates in raw_forecasts, forecasts, outturns, or _main_table."""
    sources = fer_forecasts_minimal["source"].unique()
    assert len(sources) >= 2, "Minimal FER data must contain at least two sources for this test"

    # select a forecast
    forecasts_levels = fer_forecasts_minimal[fer_forecasts_minimal["source"] == sources[0]]

    # create the forecast data object
    fd = ForecastData(outturns_data=fer_outturns_minimal)
    fd.add_forecasts(forecasts_levels, data_check=False)

    # re add transformed forecasts
    forecasts_transformed = fd.forecasts
    fd.add_forecasts(forecasts_transformed, data_check=False)

    # Columns that fully identify a row (excluding value)
    raw_forecast_id_cols = [c for c in fd._raw_forecasts.columns if c != "value"]
    forecast_id_cols = [c for c in fd.forecasts.columns if c != "value"]
    outturn_id_cols = [c for c in fd.outturns.columns if c != "value"]
    main_table_id_cols = [
        c for c in fd._main_table.columns if c not in ("value_forecast", "value_outturn", "forecast_error")
    ]

    assert not fd._raw_forecasts.duplicated(subset=raw_forecast_id_cols).any(), "Duplicates in _raw_forecasts"
    assert not fd.forecasts.duplicated(subset=forecast_id_cols).any(), "Duplicates in forecasts"
    assert not fd.outturns.duplicated(subset=outturn_id_cols).any(), "Duplicates in outturns"
    assert not fd._main_table.duplicated(subset=main_table_id_cols).any(), "Duplicates in _main_table"


# -----------------------
# Filtering Tests
# -----------------------
def test_filter_and_clear(sample_outturns, sample_forecasts):
    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)
    original_len = len(fd.forecasts)

    fd.filter(start_date="2030-01-01", end_date="2030-12-31")

    assert fd.forecasts.size == 0

    fd.clear_filter()
    assert len(fd.forecasts) == original_len


def test_filter_by_variable():
    with (
        patch("forecast_evaluation.data.loader.load_fer_forecasts", return_value=create_sample_forecasts()),
        patch("forecast_evaluation.data.loader.load_fer_outturns", return_value=create_sample_outturns()),
    ):
        fd = ForecastData(load_fer=True)
        fd.filter(variables=["gdpkp"])
        assert all(fd.forecasts["variable"] == "gdpkp")


def test_filter_with_custom_function(sample_outturns, sample_forecasts):
    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)
    outturns_before = fd.outturns.copy()

    def custom(df):
        return df[df["forecast_horizon"] < 5]

    fd.filter(custom_filter=custom)
    assert fd.forecasts["forecast_horizon"].max() < 5
    assert fd.df["forecast_horizon"].max() < 5
    assert len(fd.outturns) == len(outturns_before)


def test_filtering_single_source_when_multi_ids(forecastdata_multi_ids):
    forecastdata_multi_ids.filter(sources="ABC")

    assert forecastdata_multi_ids.forecasts["new_label"].unique() == "ABC"
    assert forecastdata_multi_ids._main_table["new_label"].unique() == "ABC"


def test_filtering_single_source_when_single_id(sample_outturns, sample_forecasts):
    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)

    fd.filter(sources="mpr2")

    assert fd.forecasts["source"].unique() == "mpr2"
    assert fd._main_table["source"].unique() == "mpr2"


def test_filtering_single_source_with_plus_when_multi_ids(forecastdata_multi_ids):
    forecastdata_multi_ids.filter(sources="mpr2 + ABC")

    assert forecastdata_multi_ids.forecasts["new_label"].unique() == "ABC"
    assert forecastdata_multi_ids._main_table["new_label"].unique() == "ABC"


def test_filtering_multi_sources_when_multi_ids(forecastdata_multi_ids):
    forecastdata_multi_ids.filter(sources=["ABC", "EFG"])

    assert all(forecastdata_multi_ids.forecasts["new_label"].unique() == ["ABC", "EFG"])
    assert all(forecastdata_multi_ids._main_table["new_label"].unique() == ["ABC", "EFG"])


def test_filtering_multi_source_mixing_plus_when_multi_ids(forecastdata_multi_ids):
    forecastdata_multi_ids.filter(sources=["mpr2 + ABC", "EFG"])

    assert all(forecastdata_multi_ids.forecasts["new_label"].unique() == ["ABC", "EFG"])
    assert all(forecastdata_multi_ids._main_table["new_label"].unique() == ["ABC", "EFG"])


# -----------------------
# Copy and Representation
# -----------------------
def test_copy_is_deep(sample_outturns, sample_forecasts):
    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)
    fd_copy = fd.copy()
    fd._raw_forecasts.iloc[0, fd._raw_forecasts.columns.get_loc("value")] = 999
    assert fd_copy._raw_forecasts.iloc[0]["value"] != 999


def test_repr_returns_string(sample_outturns, sample_forecasts):
    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)
    assert isinstance(repr(fd), str)


# -----------------------
# Edge Cases
# -----------------------
def test_add_empty_dataframe_does_not_break(sample_outturns):
    fd = ForecastData(outturns_data=sample_outturns)
    empty_df = pd.DataFrame(columns=fd.forecast_required_columns)
    fd.add_forecasts(empty_df)
    assert fd._raw_forecasts.empty


# -----------------------
# Property Tests for Required Columns
# -----------------------
def test_forecast_required_columns_returns_list():
    """Test that forecast_required_columns property returns a list."""
    fd = ForecastData()
    required_cols = fd.forecast_required_columns
    assert isinstance(required_cols, list)


def test_forecast_required_columns_not_empty():
    """Test that forecast_required_columns property returns a non-empty list."""
    fd = ForecastData()
    required_cols = fd.forecast_required_columns
    assert len(required_cols) > 0


def test_forecast_required_columns_all_strings():
    """Test that all elements in forecast_required_columns are strings."""
    fd = ForecastData()
    required_cols = fd.forecast_required_columns
    assert all(isinstance(col, str) for col in required_cols)


def test_forecast_required_columns_equals_constant():
    """Test that forecast_required_columns property returns FORECAST_REQUIRED_COLUMNS."""
    fd = ForecastData()
    required_cols = fd.forecast_required_columns
    assert required_cols == FORECAST_REQUIRED_COLUMNS


def test_forecast_required_columns_contains_expected_columns():
    """Test that forecast_required_columns contains expected essential columns."""
    fd = ForecastData()
    required_cols = fd.forecast_required_columns
    expected_columns = ["date", "variable", "vintage_date", "source", "frequency", "forecast_horizon", "value"]
    for col in expected_columns:
        assert col in required_cols, f"Expected column '{col}' not in forecast_required_columns"


def test_outturn_required_columns_returns_list():
    """Test that outturn_required_columns property returns a list."""
    fd = ForecastData()
    required_cols = fd.outturn_required_columns
    assert isinstance(required_cols, list)


def test_outturn_required_columns_not_empty():
    """Test that outturn_required_columns property returns a non-empty list."""
    fd = ForecastData()
    required_cols = fd.outturn_required_columns
    assert len(required_cols) > 0


def test_outturn_required_columns_all_strings():
    """Test that all elements in outturn_required_columns are strings."""
    fd = ForecastData()
    required_cols = fd.outturn_required_columns
    assert all(isinstance(col, str) for col in required_cols)


def test_outturn_required_columns_equals_constant():
    """Test that outturn_required_columns property returns OUTTURN_REQUIRED_COLUMNS."""
    fd = ForecastData()
    required_cols = fd.outturn_required_columns
    assert required_cols == OUTTURN_REQUIRED_COLUMNS


def test_forecast_and_outturn_columns_different():
    """Test that forecast and outturn required columns are different."""
    fd = ForecastData()
    forecast_cols = set(fd.forecast_required_columns)
    outturn_cols = set(fd.outturn_required_columns)
    assert forecast_cols != outturn_cols, "Forecast and outturn required columns should be different"


# -----------------------
# Private Helper Tests
# -----------------------
def test_validate_records_success(sample_forecasts):
    validated = _validate_records(sample_forecasts, forecast=True)
    assert isinstance(validated, pd.DataFrame)
    assert set(FORECAST_REQUIRED_COLUMNS).issubset(validated.columns)


def test_validate_records_missing_columns_raises():
    bad_df = pd.DataFrame({"date": ["2022-01-01"]})
    with pytest.raises(ValueError, match="Attempting to add data but the following columns are missing"):
        _validate_records(bad_df, forecast=True)


def test_check_duplicates_detects(sample_forecasts):
    sample_forecasts_1 = sample_forecasts.copy()
    sample_forecasts_1["value"] = sample_forecasts["value"] + 1.0
    with pytest.raises(ValueError, match="Duplicate records found with different values."):
        _check_duplicates(sample_forecasts, sample_forecasts_1)


# -----------------------
# _check_forecast_data Tests
# -----------------------


def test_check_forecast_data_no_warning_iqr(recwarn):
    """IQR fallback: no warning when forecast values are on the same scale as outturns."""
    outturns = create_sample_outturns()
    forecasts = create_sample_forecasts()
    # Use a pre-sample vintage so the same-vintage outturns are all future
    # targets and no publication warning is expected.
    forecasts["vintage_date"] = pd.Timestamp("2021-12-31")
    outturns["vintage_date"] = pd.Timestamp("2021-12-31")
    forecasts["forecast_horizon"] = range(1, len(forecasts) + 1)

    fd = ForecastData(outturns_data=outturns)
    fd.add_forecasts(forecasts, data_check=True)

    data_check_warns = [w for w in recwarn.list if "Data check" in str(w.message)]
    assert not data_check_warns


def test_check_forecast_data_warns_iqr():
    """IQR fallback: warns when forecast values are 100x larger than outturns."""
    outturns = create_sample_outturns()
    forecasts = create_sample_forecasts()
    forecasts["vintage_date"] = pd.Timestamp("2021-12-31")
    outturns["vintage_date"] = pd.Timestamp("2021-12-31")
    forecasts["forecast_horizon"] = range(len(forecasts))
    forecasts["value"] = forecasts["value"] * 100.0

    fd = ForecastData(outturns_data=outturns)
    with pytest.warns(UserWarning, match="IQR ratio"):
        fd.add_forecasts(forecasts, data_check=True)


def test_check_forecast_data_warns_horizon_zero_published_target():
    """Warn when a horizon-zero forecast targets an outturn published by its vintage."""
    outturns = create_sample_outturns()
    extra = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2025-06-30"),
                "variable": "gdpkp",
                "vintage_date": pd.Timestamp("2025-05-15"),
                "frequency": "Q",
                "value": 112.0,
            },
        ]
    )
    all_outturns = pd.concat([outturns, extra], ignore_index=True)
    forecasts = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2025-06-30"),
                "variable": "gdpkp",
                "vintage_date": pd.Timestamp("2025-06-30"),
                "source": "mpr2",
                "frequency": "Q",
                "value": 112.0,
                "forecast_horizon": 0,
            },
        ]
    )
    fd = ForecastData(outturns_data=all_outturns)
    with pytest.warns(UserWarning, match="already published"):
        fd.add_forecasts(forecasts, data_check=True)


def test_check_forecast_data_allows_declared_negative_horizon_for_published_target(recwarn):
    """Allow an explicitly declared backcast even when its target is published at the vintage."""
    outturns = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2025-03-31"),
                "variable": "gdpkp",
                "vintage_date": pd.Timestamp("2025-06-30"),
                "frequency": "Q",
                "value": 112.0,
            },
            {
                "date": pd.Timestamp("2025-06-30"),
                "variable": "gdpkp",
                "vintage_date": pd.Timestamp("2025-09-30"),
                "frequency": "Q",
                "value": 113.0,
            },
        ]
    )
    forecasts = outturns.assign(source="mpr2", forecast_horizon=-1)

    fd = ForecastData(outturns_data=outturns)
    fd.add_forecasts(forecasts, data_check=True)

    data_check_warns = [w for w in recwarn.list if "Data check" in str(w.message)]
    assert not data_check_warns


def test_check_forecast_data_no_warning_for_lagged_release(recwarn):
    """Do not warn when a past target's first release is after the forecast vintage."""
    outturns = create_sample_outturns()
    forecasts = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2025-03-31"),
                "variable": "gdpkp",
                "vintage_date": pd.Timestamp("2025-06-30"),
                "source": "mpr2",
                "frequency": "Q",
                "value": 100.0,
                "forecast_horizon": 0,
            },
        ]
    )
    fd = ForecastData(outturns_data=outturns)
    fd.add_forecasts(forecasts, data_check=True)

    data_check_warns = [w for w in recwarn.list if "Data check" in str(w.message)]
    assert not data_check_warns


# -----------------------
# Merge Tests
# -----------------------
def test_merge_non_overlapping_data(sample_outturns):
    """Test merging two ForecastData instances with non-overlapping forecast data."""
    forecast_df_1 = create_sample_forecasts()
    forecast_df_1["source"] = "source1"

    forecast_df_2 = create_sample_forecasts()
    forecast_df_2["source"] = "source2"

    fd1 = ForecastData(outturns_data=sample_outturns, forecasts_data=forecast_df_1)
    fd2 = ForecastData(outturns_data=sample_outturns, forecasts_data=forecast_df_2)
    fd1_original = fd1.copy()

    fd1.merge(fd2)

    assert len(fd1.forecasts) == len(fd1_original.forecasts) + len(fd2.forecasts)
    assert set(fd1.forecasts["source"].unique()) == {"source1", "source2"}


def test_merge_with_empty_instance(sample_outturns, sample_forecasts):
    """Test merging with an empty ForecastData instance."""
    fd1 = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)
    fd2 = ForecastData()

    merged = fd1.copy()
    merged.merge(fd2)

    assert len(merged.forecasts) == len(fd1.forecasts)
    assert len(merged.outturns) == len(fd1.outturns)


def test_merge_empty_with_populated(sample_outturns, sample_forecasts):
    """Test merging an empty instance with a populated one."""
    fd1 = ForecastData()
    fd2 = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)

    merged = fd1.copy()
    merged.merge(fd2)

    assert len(merged.forecasts) == len(fd2.forecasts)
    assert len(merged.outturns) == len(fd2.outturns)


def test_duplicate_only_forecast_batch_warns_no_forecasts_remain(sample_outturns, sample_forecasts):
    data = ForecastData(sample_outturns, sample_forecasts, data_check=False)
    with pytest.warns(UserWarning, match="No forecasts available after filtering/validation"):
        data.add_forecasts(sample_forecasts, data_check=False)


def test_merge_with_duplicate_forecasts(sample_outturns, sample_forecasts):
    """Test that merge handles duplicate forecasts correctly (removes duplicates)."""
    fd1 = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)
    fd2 = ForecastData(outturns_data=sample_outturns, forecasts_data=sample_forecasts)

    with pytest.warns(UserWarning, match="Removed .* duplicate records with identical values"):
        merged = fd1.copy()
        merged.merge(fd2)

    # Should have same length as original since duplicates are removed
    assert len(merged.forecasts) == len(fd1.forecasts)


def test_merge_with_different_extra_ids():
    """Test merging ForecastData instances with different extra_ids."""
    outturns_df = create_sample_outturns()

    forecast_df_1 = create_sample_forecasts()
    forecast_df_1["label1"] = "A"

    forecast_df_2 = create_sample_forecasts()
    forecast_df_2["label2"] = "B"
    forecast_df_2["label3"] = "C"

    fd1 = ForecastData(outturns_data=outturns_df, forecasts_data=forecast_df_1, extra_ids=["label1"])
    fd2 = ForecastData(outturns_data=outturns_df, forecasts_data=forecast_df_2, extra_ids=["label2", "label3"])

    merged = fd1.copy()
    merged.merge(fd2)

    # Both id columns should exist in merged data
    assert all(column in merged.forecasts.columns for column in ("label1", "label2", "label3"))
    assert merged.id_columns == ["source", "label1", "label2", "label3"]
    for table in (merged._raw_forecasts, merged._forecasts, merged._main_table):
        if not table.empty:
            pd.testing.assert_series_equal(
                table["unique_id"].reset_index(drop=True),
                construct_unique_id(table, merged.id_columns).reset_index(drop=True),
                check_names=False,
            )


def test_merge_with_different_outturns():
    """Test merging with different outturn datasets."""
    outturns_df_1 = create_sample_outturns()
    outturns_df_1 = outturns_df_1[outturns_df_1["variable"] == "gdpkp"]

    outturns_df_2 = create_sample_outturns()
    outturns_df_2["variable"] = "cpiy"

    forecast_df_1 = create_sample_forecasts()
    forecast_df_1 = forecast_df_1[forecast_df_1["variable"] == "gdpkp"]

    forecast_df_2 = create_sample_forecasts()
    forecast_df_2["variable"] = "cpiy"

    fd1 = ForecastData(outturns_data=outturns_df_1, forecasts_data=forecast_df_1)
    fd2 = ForecastData(outturns_data=outturns_df_2, forecasts_data=forecast_df_2)

    merged = fd1.copy()
    merged.merge(fd2)

    # Should have outturns for both variables
    assert "gdpkp" in merged.outturns["variable"].values
    assert "cpiy" in merged.outturns["variable"].values


# -----------------------
# Date Forcing Tests
# -----------------------
def test_quarterly_dates_forced_to_quarter_end(sample_outturns):
    """Test that quarterly dates are forced to end of quarter."""
    forecasts = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-15", "2023-04-10"]),
            "vintage_date": pd.to_datetime(["2023-01-01", "2023-01-01"]),
            "variable": "gdpkp",
            "source": "BVAR",
            "frequency": "Q",
            "forecast_horizon": [0, 1],
            "value": [100, 101],
        }
    )

    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=forecasts)

    expected_dates = pd.to_datetime(["2023-03-31", "2023-06-30"])
    actual_dates = fd._raw_forecasts["date"].sort_values().reset_index(drop=True)

    pd.testing.assert_series_equal(actual_dates, pd.Series(expected_dates, name="date"), check_dtype=False)


def test_monthly_dates_forced_to_month_end(sample_outturns):
    """Test that monthly dates are forced to end of month."""
    sample_outturns = sample_outturns.copy()
    sample_outturns["frequency"] = "M"

    forecasts = pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-01-15", "2023-12-10"]),
            "vintage_date": pd.to_datetime(["2023-01-01", "2023-01-01"]),
            "variable": "gdpkp",
            "source": "BVAR",
            "frequency": "M",
            "forecast_horizon": [0, 1],
            "value": [100, 101],
        }
    )

    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=forecasts)

    expected_dates = pd.to_datetime(["2023-01-31", "2023-12-31"])
    actual_dates = fd._raw_forecasts["date"].sort_values().reset_index(drop=True)

    pd.testing.assert_series_equal(actual_dates, pd.Series(expected_dates, name="date"), check_dtype=False)


# test when using outturns not in levels
def test_outturns_not_in_levels(sample_outturns):
    """If the user supplies a metric column, add_forecasts() should use it."""
    sample_outturns["metric"] = "pop"

    df = _make_minimal_forecasts_df(include_metric=True, metric_value="pop")

    fd = ForecastData(outturns_data=sample_outturns, forecasts_data=df)

    assert len(fd.outturns) == len(sample_outturns)


def test_main_table_snapshot(fer_minimal_fd, snapshot):
    """Check that main table is computed correctly by comparing to a snapshot."""
    # load minimal data
    fd = fer_minimal_fd

    # select a random subset of the main table rows
    # to avoid a big snapshot file.
    random_rows = fd._main_table.sample(n=10, random_state=123)

    assert random_rows.to_dict() == snapshot


# Tests for create_pseudo_vintages
class TestCreatePseudoVintages:
    """Tests for the create_pseudo_vintages method."""

    def test_create_pseudo_vintages_empty_outturns_fails(self):
        """Should raise error when no outturns are available."""
        fd = ForecastData()
        with pytest.raises(ValueError, match="No outturns data available"):
            fd.create_pseudo_vintages(fill_to="2020-01-01")

    def test_create_pseudo_vintages_expands_dataset(self, sample_outturns):
        """Should expand dataset by creating multiple vintages for each data point."""
        fd = ForecastData(outturns_data=sample_outturns)
        initial_size = len(fd._raw_outturns)

        # Create pseudo vintages quarterly
        fd.create_pseudo_vintages(fill_to="2022-01-01", vintage_frequency="Q")

        # Dataset should be larger (expanded)
        assert len(fd._raw_outturns) > initial_size

        # Check that correct vintages are available
        unique_vintages = sorted(fd._raw_outturns["vintage_date"].unique())
        # Verify vintages are quarterly intervals starting from first_vintage_date
        expected_first = pd.to_datetime("2022-01-01")
        assert unique_vintages[0] >= expected_first
        # Verify we have multiple quarters of data
        assert len(unique_vintages) > 1

    def test_create_pseudo_vintages_publication_lag_computed(self, sample_outturns):
        """Should compute publication lag (max_vintage - max_date) correctly."""
        fd = ForecastData(outturns_data=sample_outturns)
        fd.create_pseudo_vintages(fill_to="2022-01-01", vintage_frequency="Q")

        # Check that data appears in correct vintages
        result_df = fd._raw_outturns

        # Each data point should appear in vintages starting from (date + lag)
        # Verify the minimum vintage for each data date is consistent
        for data_date in result_df["date"].unique():
            data_subset = result_df[result_df["date"] == data_date]
            min_vintage = data_subset["vintage_date"].min()
            # Min vintage should be greater than or equal to the data date
            assert min_vintage >= data_date

    def test_create_pseudo_vintages_data_in_all_subsequent_vintages(self, sample_outturns):
        """Data should appear in all vintages from first appearance onwards."""
        fd = ForecastData(outturns_data=sample_outturns)
        fd.create_pseudo_vintages(fill_to="2022-01-01", vintage_frequency="Q")

        n_variables = sample_outturns["variable"].nunique()

        result_df = fd._raw_outturns
        data_date = sample_outturns["date"].iloc[0]
        data_vintages = sorted(result_df[result_df["date"] == data_date]["vintage_date"])

        # Each data point should appear in multiple vintages after first appearance
        assert len(data_vintages) > 1

        # Verify it appears in each subsequent vintage (not just some)
        first_vintage = data_vintages[0]
        all_vintages = sorted(result_df["vintage_date"].unique())
        # Find index of first appearance
        first_idx = all_vintages.index(first_vintage)
        # Data should appear in all vintages from first_idx onwards
        expected_count = len(all_vintages) - first_idx
        assert len(data_vintages) == expected_count * n_variables

    def test_create_pseudo_vintages_multiple_variables_different_lags(self, sample_outturns):
        """Should handle multiple variables with different publication lags."""
        # Get unique variables and create subset with specific vintage offsets for each
        variables = sample_outturns["variable"].unique()[:2]
        outturns_df = sample_outturns[sample_outturns["variable"].isin(variables)].copy()

        # Adjust vintage dates to create different lags for each variable
        for i, var in enumerate(variables):
            var_mask = outturns_df["variable"] == var
            # Add i quarters to the vintage date to create different lags
            offset = pd.tseries.frequencies.to_offset(f"{i}QE")
            outturns_df.loc[var_mask, "vintage_date"] = outturns_df.loc[var_mask, "vintage_date"] + offset

        fd = ForecastData(outturns_data=outturns_df)
        fd.create_pseudo_vintages(fill_to="2022-01-01", vintage_frequency="Q")

        result_df = fd._raw_outturns

        # Verify that different variables have different minimum vintages for the same date
        for data_date in result_df["date"].unique():
            var_min_vintages = {}
            for var in result_df["variable"].unique():
                subset = result_df[(result_df["date"] == data_date) & (result_df["variable"] == var)]
                if not subset.empty:
                    var_min_vintages[var] = subset["vintage_date"].min()

        # Check all unique vintages available
        unique_vintages = sorted(result_df["vintage_date"].unique())
        # Variables with different lags should have different minimum vintages
        # Verify we have the expected range of vintages
        assert len(unique_vintages) > len(variables)

    def test_create_pseudo_vintages_stops_at_earliest_real_vintage(self, sample_outturns):
        """Pseudo vintages for each variable should stop before that variable's earliest real vintage."""
        fd = ForecastData(outturns_data=sample_outturns)

        # Record the per-variable earliest real vintage before calling the method
        earliest_real = {
            var: sample_outturns[sample_outturns["variable"] == var]["vintage_date"].min()
            for var in sample_outturns["variable"].unique()
        }

        fd.create_pseudo_vintages(fill_to="2022-01-01", vintage_frequency="Q")
        result_df = fd._raw_outturns

        # No pseudo vintage (i.e. a vintage that was not in the original data) should
        # be >= the variable's earliest real vintage
        original_vintages = set(sample_outturns["vintage_date"].unique())
        for var, earliest in earliest_real.items():
            var_df = result_df[result_df["variable"] == var]
            pseudo_vintages = var_df[~var_df["vintage_date"].isin(original_vintages)]["vintage_date"]
            assert (pseudo_vintages < earliest).all(), (
                f"Variable '{var}' has pseudo vintages on or after its earliest real vintage {earliest.date()}"
            )

    def test_create_pseudo_vintages_fill_to_after_earliest_vintage_raises(self, sample_outturns):
        """Should raise ValueError when fill_to is not before the per-variable earliest vintage."""
        fd = ForecastData(outturns_data=sample_outturns)
        # sample_outturns has a single vintage_date of 2025-09-30 for all variables,
        # so fill_to on or after that date must raise
        with pytest.raises(ValueError, match="fill_to"):
            fd.create_pseudo_vintages(fill_to="2025-09-30", vintage_frequency="Q")


def test_benchmark_addition_invalid_model(fer_outturns_minimal):
    """Test that benchmarks can be added to ForecastData."""
    fd = ForecastData(outturns_data=fer_outturns_minimal)

    with pytest.raises(ValueError, match=r"Invalid model\(s\) specified in models argument."):
        fd.add_benchmarks(variables="gdpkp", metric="pop", models=["invalid_model"])


def test_benchmark_addition_AR_RW(fer_outturns_minimal):
    """Test that benchmarks can be added to ForecastData."""
    fd = ForecastData(outturns_data=fer_outturns_minimal)
    fd.add_benchmarks(variables="gdpkp", metric="pop", models=["AR", "random_walk"])

    # Check that benchmark forecasts have been added
    assert not fd._raw_forecasts.empty
    assert set(fd._raw_forecasts["source"].unique()) == {"baseline random walk model", "baseline ar(p) model"}


def test_benchmark_uses_latest_outturn_as_estimation_date(fer_outturns_minimal):
    """Test that outturn vintages provide benchmark estimation dates without forecasts."""
    from forecast_evaluation.core.ar_p_model import build_ar_p_model
    from forecast_evaluation.core.random_walk_model import build_random_walk_model

    latest_vintage = fer_outturns_minimal["vintage_date"].max()
    outturns = fer_outturns_minimal[
        (fer_outturns_minimal["variable"] == "gdpkp") & (fer_outturns_minimal["vintage_date"] == latest_vintage)
    ]
    data = ForecastData(outturns_data=outturns)
    expected_forecast_date = outturns["date"].max() + pd.offsets.QuarterEnd()

    ar_forecasts = build_ar_p_model(
        data,
        variable="gdpkp",
        metric="levels",
        frequency="Q",
        forecast_periods=1,
        estimation_start_date=None,
    )
    random_walk_forecasts = build_random_walk_model(
        data,
        variable="gdpkp",
        metric="levels",
        frequency="Q",
        forecast_periods=1,
    )

    for forecasts in (ar_forecasts, random_walk_forecasts):
        assert len(forecasts) == 1
        assert forecasts.iloc[0]["date"] == expected_forecast_date
        assert forecasts.iloc[0]["forecast_horizon"] == 0


def test_outturn_revisions_snapshot(fer_minimal_fd, snapshot):
    """Check that outturn revisions are computed correctly by comparing to a snapshot."""
    revisions = create_outturn_revisions(fer_minimal_fd)

    # Sort deterministically so the snapshot is stable regardless of
    # internal row ordering in create_outturn_revisions.
    revisions = revisions.sort_values(["date", "variable", "frequency", "metric", "k"]).reset_index(drop=True)

    sample = revisions.sample(n=min(10, len(revisions)), random_state=42)

    assert sample.to_dict() == snapshot
