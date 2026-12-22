import warnings
from typing import Literal, Optional, Union

import pandas as pd
from statsmodels.regression.linear_model import OLS, RegressionResultsWrapper
from statsmodels.tools import add_constant

from forecast_evaluation._compat import accept_forecast_horizon_kwarg
from forecast_evaluation._diagnostics import display_diagnostic
from forecast_evaluation.core.revisions_table import create_revision_dataframe
from forecast_evaluation.data import ForecastData
from forecast_evaluation.data.SimulationData import reject_simulation_input
from forecast_evaluation.tests.results import TestResult
from forecast_evaluation.utils import ensure_consistent_date_range


@accept_forecast_horizon_kwarg
def revisions_errors_regression(
    df: pd.DataFrame,
    variable: str,
    source: str,
    metric: Literal["levels", "pop", "yoy"],
    horizon: int,
    frequency: Optional[Literal["Q", "M"]] = None,
) -> Optional[RegressionResultsWrapper]:
    """
    Perform a regression of forecast errors on forecast revisions and test for
    statistical significance of the coefficients.

    This function tests whether forecast errors and revisions are correlated,
    which would indicate inefficient information processing according to forecast
    evaluation literature (Nordhaus, 1987; Coibion & Gorodnichenko, 2012).

    The regression equation is:
    forecast_error_t = α + β * revision_t + ε_t

    If β is statistically significant, it suggests forecasters could have used
    information more efficiently.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing forecast revision data with columns:
        'variable', 'source', 'metric', 'horizon',
        'revision', 'forecast_error'
    variable : str
        Economic variable name (e.g., 'cpisa', 'gdpkp', 'unemp', 'aweagg')
    source : str
        Data source identifier (e.g., 'mpr', 'compass conditional')
    metric : Literal["levels", "pop", "yoy"]
        Metric type: 'levels' for raw values, 'pop' for period-on-period percentage change,
        'yoy' for year-on-year percentage change
    horizon : int
        Forecast horizon: target date minus forecast vintage (e.g., 1, 2, 3, 4)

    Returns
    -------
    Optional[RegressionResultsWrapper]
        OLS regression results with HAC standard errors containing:
        - params: regression coefficients [α, β]
        - pvalues: p-values for statistical significance tests
        - rsquared: coefficient of determination
        - nobs: number of observations
        Returns None if no data available for the specified parameters.

    Raises
    ------
    ValueError
        If the filtered DataFrame is empty (no data for specified parameters)

    Notes
    -----
    - Uses HAC (Heteroskedasticity and Autocorrelation Consistent) standard errors
      with Newey-West correction, truncated at the largest information horizon in the sample
    - Tests null hypothesis H0: β = 0 (no correlation between revisions and errors)
    - Rejecting H0 suggests forecast inefficiency
    """

    if frequency is not None:
        warnings.warn(
            "The 'frequency' argument is deprecated and will be removed in a future version.",
            DeprecationWarning,
            stacklevel=2,
        )

    subset = (
        df[
            (df["variable"] == variable)
            & (df["unique_id"] == source)
            & (df["metric"] == metric)
            & (df["horizon"] == horizon)
        ]
        .sort_values("date")
        .copy()
    )

    # Check if the DataFrame is empty
    if subset.empty:
        raise ValueError("Filtered DataFrame is empty. Check the input parameters.")

    # Add constant for regression
    X = add_constant(subset["revision"])
    y = subset["forecast_error"]

    # Regress forecast errors against constant and forecast errors
    try:
        model = OLS(y, X)
        # Fit with HAC standard errors (Newey-West), with the lag set by the longest
        # information horizon in this group rather than by the calendar horizon.
        maxlags = max(0, int(subset["forecast_horizon"].max()))
        results = model.fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    except Exception as e:
        raise ValueError(
            f"OLS regression failed for {variable} from source {source} "
            f"with metric {metric} at horizon {horizon}. Error: {str(e)}"
        )

    return results


def revisions_errors_correlation_analysis(
    data: ForecastData,
    source: Union[None, str, list[str]] = None,
    variable: Union[None, str, list[str]] = None,
    k: Optional[int] = None,
    same_date_range: bool = True,
) -> TestResult:
    """
    Run regressions of forecast revisions against forecast errors for all unique
    combinations of variable, source, metric, and horizon.

    This function systematically tests forecast efficiency across all available
    forecast series by running the revisions-errors regression for each unique
    combination of forecasting parameters.

    Parameters
    ----------
    data : ForecastData
        Class containing the main table.

    source : None, str, or list of str, default=None
        Filter for specific forecast source(s). If None, includes all sources.
        Can be a single source name or a list of source names.

    variable : None, str, or list of str, default=None
        Filter for specific variable(s). If None, includes all variables.
        Can be a single variable name or a list of variable names.

    k : int, optional, default=12
        Number of revisions used to define the outturns.

    same_date_range : bool, default=True
        If True, ensures consistent date ranges across sources when multiple sources are analysed.
        If False, uses all available data for each source independently.

    Returns
    -------
    TestResult
        TestResult object containing the summary DataFrame with test results and metadata.
        The underlying DataFrame contains:

        - source: str - forecast source identifier
        - variable: str - economic variable name
        - metric: str - measurement type
        - horizon: int - forecast horizon (target date minus forecast vintage)
        - const: float - intercept coefficient (α)
        - const_se: float - standard error of intercept
        - beta: float - slope coefficient (β)
        - beta_se: float - standard error of slope
        - const_pvalue: float - p-value for intercept test
        - beta_pvalue: float - p-value for slope test
        - correlated: bool - True if β is significant at 5% level
        - rsquared: float - coefficient of determination
        - n_observations: int - number of observations in regression
        - hac_maxlags: int - Newey-West truncation lag used (max information horizon in the group)
    """
    reject_simulation_input(data)
    data._require_point_forecasts()

    if k is None:
        k = data.default_k

    if data.uses_intra_period_vintages:
        raise ValueError("Revisions-errors correlation analysis is not supported for nowcasting data. ")

    if k is None:
        k = data.default_k

    if data.uses_intra_period_vintages:
        raise ValueError("Revisions-errors correlation analysis is not supported for nowcasting data. ")

    df = create_revision_dataframe(data._main_table, data._forecasts, k)
    df = df.assign(horizon=lambda d: d["target_minus_vintage"].astype(int))

    # Filter by source if specified
    if source is not None:
        if isinstance(source, str):
            df = df[df["unique_id"] == source]
        else:
            df = df[df["unique_id"].isin(source)]

    # Ensure consistent date range across all sources for each variable
    if same_date_range and (df["unique_id"].nunique() > 1):
        df = ensure_consistent_date_range(df)

    # Filter by variable if specified
    if variable is not None:
        if isinstance(variable, str):
            df = df[df["variable"] == variable]
        else:
            df = df[df["variable"].isin(variable)]

    # Get all unique combinations
    combinations = df[["variable", "unique_id", "metric", "frequency", "horizon"]].drop_duplicates()

    # Preallocate results list for better performance
    n_combinations = len(combinations)
    results_list = [None] * n_combinations

    # Run regression for each combination
    for i, (idx, row) in enumerate(combinations.iterrows()):
        variable = row["variable"]
        source = row["unique_id"]
        metric = row["metric"]
        frequency = row["frequency"]
        horizon = row["horizon"]

        try:
            results = revisions_errors_regression(df, variable, source, metric, horizon)
            results_list[i] = {
                "unique_id": source,
                "variable": variable,
                "metric": metric,
                "frequency": frequency,
                "horizon": horizon,
                "const": results.params.iloc[0],
                "const_se": results.bse.iloc[0],
                "beta": results.params.iloc[1],
                "beta_se": results.bse.iloc[1],
                "const_pvalue": results.pvalues.iloc[0],
                "beta_pvalue": results.pvalues.iloc[1],
                "correlated": results.pvalues.iloc[1] < 0.05,
                "rsquared": results.rsquared,
                "n_observations": results.nobs,
                "hac_maxlags": results.cov_kwds["maxlags"],
            }
        except Exception as e:
            print(
                display_diagnostic(
                    f"Failed regression for variable={variable}, source={source}, metric={metric}, h={horizon}: {e}"
                )
            )

    # Convert results list to DataFrame
    results_df = pd.DataFrame(results_list)

    # Create metadata
    metadata = {
        "test_name": "revisions_errors_correlation_analysis",
        "parameters": {
            "same_date_range": same_date_range,
        },
        "filters": {
            "unique_id": source,
            "variable": variable,
        },
    }

    return TestResult(results_df, data.id_columns, metadata)
