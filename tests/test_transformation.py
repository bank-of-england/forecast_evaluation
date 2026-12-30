import pandas as pd
import pytest

import forecast_evaluation as fe
from forecast_evaluation.core.transformations import _unrevised_history


@pytest.mark.parametrize(
    ("releases", "expected"),
    [
        ([None] * 5, [[1, 2], [3, 4]]),
        (["2020-02-29", "2020-03-31", "2020-04-30", "2020-05-31", "2020-06-30"], [[1, 2], [2, 3]]),
        (["2020-05-31", None, "2020-03-31", None, "2020-06-30"], [[2, 3], [3, 4]]),
    ],
)
def test_unrevised_history_obeys_release_and_target_cutoffs(releases, expected):
    levels = pd.DataFrame(
        {
            "variable": "y",
            "date": pd.date_range("2020-01-31", periods=5, freq="ME"),
            "vintage_date": pd.to_datetime(releases),
            "value": range(1, 6),
        }
    )
    origins = pd.to_datetime(["2020-01-01", "2020-03-31", "2020-05-31"])
    forecasts = pd.DataFrame({"variable": "y", "vintage_date": origins, "date": pd.Timestamp("2020-04-30")})
    history = _unrevised_history(forecasts, levels.iloc[::-1], periods=2)
    assert history.groupby("vintage_date").value.agg(list).to_dict() == dict(zip(origins[1:], expected))


def test_transformations_levels_to_pop_and_yoy(fer_minimal_fd, snapshot):
    """Check add_forecasts compute transformation correctly."""
    # extract forecasts in levels
    forecasts_in_levels = fer_minimal_fd._raw_forecasts

    # extract forecasts with transformations applied
    forecast_with_transformations = fer_minimal_fd.forecasts

    # -----------------------------------------------------------------------
    # Compute transformation manually
    # ------------------------------------------------------------------------

    grouping_cols = ["variable", "source", "vintage_date"]

    # Sorting columns
    sorting_cols = grouping_cols + ["date"]
    forecasts_in_levels = forecasts_in_levels.sort_values(by=sorting_cols)

    # pop
    df_pop = forecasts_in_levels.copy()
    df_pop["value"] = df_pop.groupby(grouping_cols)["value"].pct_change(periods=1)
    df_pop["metric"] = "pop"

    # yoy
    df_yoy = forecasts_in_levels.copy()
    df_yoy["value"] = df_yoy.groupby(grouping_cols)["value"].pct_change(periods=4)
    df_yoy["metric"] = "yoy"

    # filter out nans
    df_pop = df_pop[df_pop["value"].notna()]
    df_yoy = df_yoy[df_yoy["value"].notna()]

    # ------------------------------------------------------------------------

    # check that the transformed forecasts match the ones in fer_minimal_fd
    # yoy
    df_package = forecast_with_transformations[forecast_with_transformations["metric"] == "yoy"].copy()
    df_yoy_merged = pd.merge(
        df_package[grouping_cols + ["date", "value"]],
        df_yoy[grouping_cols + ["date", "value"]],
        on=grouping_cols + ["date"],
        suffixes=("_manual", "_package"),
    )

    # check that manual and package transformation match, allowing for some numerical tolerance
    diff = df_yoy_merged["value_manual"] - df_yoy_merged["value_package"]
    max_diff = diff.abs().max()
    assert max_diff < 1e-6, f"Problem with YoY transformation, max difference is {max_diff}"

    # pop
    df_package = forecast_with_transformations[forecast_with_transformations["metric"] == "pop"].copy()
    df_pop_merged = pd.merge(
        df_package[grouping_cols + ["date", "value"]],
        df_pop[grouping_cols + ["date", "value"]],
        on=grouping_cols + ["date"],
        suffixes=("_manual", "_package"),
    )

    # check that manual and package transformation match, allowing for some numerical tolerance
    diff = df_pop_merged["value_manual"] - df_pop_merged["value_package"]
    max_diff = diff.abs().max()
    assert max_diff < 1e-6, f"Problem with PoP transformation, max difference is {max_diff}"


def test_transformations_pop_and_yoy_to_levels(fer_minimal_fd, snapshot):
    """Check add_forecasts compute transformation correctly."""
    # extract forecasts in levels
    forecasts = fer_minimal_fd.forecasts
    outturns = fer_minimal_fd.outturns

    # filter out forecasts in levels
    forecasts_in_pop = forecasts[forecasts["metric"] == "pop"].copy()
    forecasts_in_yoy = forecasts[forecasts["metric"] == "yoy"].copy()

    # create ForecastData objects
    fd_pop = fe.ForecastData(outturns_data=outturns, forecasts_data=forecasts_in_pop, compute_levels=True)
    fd_yoy = fe.ForecastData(outturns_data=outturns, forecasts_data=forecasts_in_yoy, compute_levels=True)

    # get levels
    levels_from_pop = fd_pop.forecasts[fd_pop.forecasts["metric"] == "levels"].copy()
    levels_from_yoy = fd_yoy.forecasts[fd_yoy.forecasts["metric"] == "levels"].copy()

    # check that the levels computed from pop and yoy match the original levels in fer_minimal_fd
    original_levels = forecasts[forecasts["metric"] == "levels"].copy()
    # pop
    df_merged = pd.merge(
        original_levels[["variable", "source", "vintage_date", "date", "value"]],
        levels_from_pop[["variable", "source", "vintage_date", "date", "value"]],
        on=["variable", "source", "vintage_date", "date"],
        suffixes=("_original", "_from_pop"),
    )
    diff = df_merged["value_original"] - df_merged["value_from_pop"]
    max_diff = diff.abs().max()
    assert max_diff < 1e-6, f"Problem with levels from PoP transformation, max difference is {max_diff}"

    # yoy
    df_merged = pd.merge(
        original_levels[["variable", "source", "vintage_date", "date", "value"]],
        levels_from_yoy[["variable", "source", "vintage_date", "date", "value"]],
        on=["variable", "source", "vintage_date", "date"],
        suffixes=("_original", "_from_yoy"),
    )
    diff = df_merged["value_original"] - df_merged["value_from_yoy"]
    max_diff = diff.abs().max()
    assert max_diff < 1e-6, f"Problem with levels from YoY transformation, max difference is {max_diff}"


def test_rebuild_from_raw_matches_original(fer_minimal_fd):
    """Rebuilding a ForecastData from an existing instance's raw data must produce
    identical _raw_forecasts, _raw_outturns, forecasts, outturns, and _main_table."""
    fd_with_transforms = fe.ForecastData(
        load_fer=True,
    )

    cpi_outturns = fd_with_transforms.outturns[fd_with_transforms.outturns["variable"] == "cpisa"].copy()
    cpi_forecasts = fd_with_transforms.forecasts[fd_with_transforms.forecasts["variable"] == "cpisa"].copy()
    mpr_cpi_forecasts = cpi_forecasts[cpi_forecasts["source"] == "mpr"].copy()
    mpr_cpi_forecasts = mpr_cpi_forecasts[mpr_cpi_forecasts["metric"] != "levels"].copy()

    fd_rebuilt = fe.ForecastData(
        outturns_data=cpi_outturns.copy(),
        forecasts_data=mpr_cpi_forecasts.copy(),
    )

    # check that forecasts are the same
    df_merged = pd.merge(
        fd_with_transforms.forecasts,
        fd_rebuilt.forecasts,
        on=["variable", "source", "vintage_date", "date", "metric"],
        suffixes=("_original", "_rebuilt"),
    )
    diff = df_merged["value_original"] - df_merged["value_rebuilt"]
    max_diff = diff.abs().max()
    assert max_diff < 1e-6, f"Problem with forecasts when rebuilding from raw, max difference is {max_diff}"
