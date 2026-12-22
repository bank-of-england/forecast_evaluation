from typing import Callable, Optional, Union

import pandas as pd

from forecast_evaluation.utils import filter_sources


def filter_fer_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Filter the dataset to only include the variables from the FER (Forecast Evaluation Report).

    Filters for specific variable-metric combinations:
    - unemp (unemployment) in levels
    - cpisa (CPI inflation) in year-over-year terms
    - gdpkp (GDP) in year-over-year terms
    - aweagg (average weekly earnings) in year-over-year terms

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing forecast data with 'variable' and 'metric' columns

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame containing only FER variables
    """
    df = df[
        (
            ((df["variable"] == "unemp") & (df["metric"] == "levels"))
            | ((df["variable"] == "cpisa") & (df["metric"] == "yoy"))
            | ((df["variable"] == "gdpkp") & (df["metric"] == "yoy"))
            | ((df["variable"] == "aweagg") & (df["metric"] == "yoy"))
        )
    ].copy()

    return df


def filter_fer_models(df: pd.DataFrame) -> pd.DataFrame:
    """Filter the dataset to only include the forecast models from the FER (Forecast Evaluation Report).

    Includes the following models:
    - Baseline AR(p) model
    - Random walk model
    - MPR (Monetary Policy Report)
    - COMPASS conditional
    - COMPASS unconditional
    - BVAR conditional
    - BVAR unconditional

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing forecast data with 'source' column

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame containing only FER models
    """
    allowed_models = [
        "baseline ar(p) model",
        "random walk model",
        "mpr",
        "compass conditional",
        "compass unconditional",
        "bvar conditional",
        "bvar unconditional",
    ]
    df = df[df["unique_id"].str.lower().isin(allowed_models)].copy()

    return df


def filter_tables(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    start_vintage: Optional[str] = None,
    end_vintage: Optional[str] = None,
    variables: Optional[Union[str, list[str]]] = None,
    metrics: Optional[list[str]] = None,
    sources: Optional[Union[list[str], str]] = None,
    frequencies: Optional[Union[str, list[str]]] = None,
    custom_filter: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    skipped: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Filter the dataset based on date and vintage ranges.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing forecast data with 'date' and 'vintage_date' columns
    start_date : str, optional
        Start date to filter forecasts (inclusive). Format 'YYYY-MM-DD'.
        Default is None in which case the analysis starts with the initial date.
    end_date : str, optional
        End date to filter forecasts (inclusive). Format 'YYYY-MM-DD'. Default is None.
        Default is None in which case the analysis ends with the final date.
    start_vintage : str, optional
        Start vintage date to filter forecasts (inclusive). Format 'YYYY-MM-DD'.
        Default is None in which case the analysis starts with the initial vintage.
    end_vintage : str, optional
        End vintage date to filter forecasts (inclusive). Format 'YYYY-MM-DD'.
        Default is None in which case the analysis ends with the final vintage.
    variables: Optional[Union[list[str], str]] = None
        List of variable identifiers to filter. Default is None (no filtering).
    metrics: Optional[list[str]] = None
        List of metric identifiers to filter. Default is None (no filtering).
    sources: Optional[Union[list[str], str]] = None
        List of source identifiers to filter, or a single source string. Default is None (no filtering).
    frequencies: Optional[Union[str, list[str]]] = None
        List of frequency identifiers to filter, or a single frequency string. Default is None (no filtering).
    custom_filter : Callable[[pd.DataFrame], pd.DataFrame], optional
        A custom filtering function that takes a DataFrame as input and returns a filtered DataFrame.
        Default is None. It is skipped for a table that lacks a column it references.
    skipped : list of str, optional
        If given, the name of the missing column is appended when ``custom_filter`` is skipped.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame based on specified date and vintage ranges
    """

    # Validate and convert date strings to pandas datetime
    if start_date is not None:
        try:
            start_date = pd.to_datetime(start_date, format="%Y-%m-%d")
        except ValueError:
            raise ValueError(f"start_date must be in format 'YYYY-MM-DD', got: {start_date}")
        df = df[df["date"] >= start_date]

    if end_date is not None:
        try:
            end_date = pd.to_datetime(end_date, format="%Y-%m-%d")
        except ValueError:
            raise ValueError(f"end_date must be in format 'YYYY-MM-DD', got: {end_date}")
        df = df[df["date"] <= end_date]

    if start_vintage is not None:
        try:
            start_vintage = pd.to_datetime(start_vintage, format="%Y-%m-%d")
        except ValueError:
            raise ValueError(f"start_vintage must be in format 'YYYY-MM-DD', got: {start_vintage}")
        df = df[df["vintage_date_forecast"] >= start_vintage]

    if end_vintage is not None:
        try:
            end_vintage = pd.to_datetime(end_vintage, format="%Y-%m-%d")
        except ValueError:
            raise ValueError(f"end_vintage must be in format 'YYYY-MM-DD', got: {end_vintage}")
        df = df[df["vintage_date_forecast"] <= end_vintage]

    if variables is not None:
        if isinstance(variables, str):
            variables = [variables]
        df = df[df["variable"].isin(variables)]

    if metrics is not None:
        if isinstance(metrics, str):
            metrics = [metrics]
        df = df[df["metric"].isin(metrics)]

    if frequencies is not None:
        if isinstance(frequencies, str):
            frequencies = [frequencies]
        df = df[df["frequency"].isin(frequencies)]

    if sources is not None:
        if isinstance(sources, str):
            sources = [sources]

        df_source = []
        sources_without_plus = sources.copy()
        for source in sources:
            if "+" in source:
                # Sources contain '+', treat as concatenated unique_ids for exact match
                df_source.append(df[df["unique_id"] == source])
                sources_without_plus.remove(source)

        if len(sources_without_plus) > 0:
            # Sources using individual id matching
            df_filtered = filter_sources(df, sources_without_plus)
            df_source.append(df_filtered)

        df = pd.concat(df_source).drop_duplicates().reset_index(drop=True)

    if custom_filter is not None:
        try:
            df = custom_filter(df)
        except KeyError as error:
            missing_column = error.args[0] if error.args else None
            if isinstance(missing_column, str) and missing_column not in df.columns:
                if skipped is not None:
                    skipped.append(missing_column)
                return df
            raise

    return df


def construct_unique_id(df: pd.DataFrame, id_columns: list[str]) -> pd.Series:
    """
    Construct the 'unique_id' column by concatenating specified identifier columns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing individual identifier columns.
    id_columns : list of str
        List of column names to concatenate into 'unique_id'.

    Returns
    -------
    pd.Series
        Series containing the constructed 'unique_id' values.
    """

    cols = [df[c].fillna("").astype(str) for c in id_columns]
    unique_id = cols[0]
    for c in cols[1:]:
        unique_id = unique_id + " + " + c

    return unique_id


def compute_target_minus_vintage(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the period distance between each target date and vintage date.

    The distance is the integer number of periods (quarters or months) between
    the vintage date and the target date: 0 for a same-period forecast,
    1 for one period ahead, -1 for a vintage-relative backcast (the vintage
    is in the period after the target).

    For nowcasting data with weekly vintages, multiple vintages within the
    same period all map to the same calendar distance, giving many observations
    per (source, date, distance) group for robust accuracy statistics.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'date', 'vintage_date', and 'frequency' columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with a nullable ``target_minus_vintage`` column added or
        replaced.
    """
    df = df.copy()
    dates = pd.to_datetime(df["date"])
    vintages = pd.to_datetime(df["vintage_date"])
    result = pd.Series(pd.NA, index=df.index, dtype="Int64")
    valid_dates = dates.notna() & vintages.notna()

    for freq in df.loc[valid_dates, "frequency"].unique():
        mask = valid_dates & (df["frequency"] == freq)
        date_periods = dates[mask].dt.to_period(freq).astype("int64")
        vintage_periods = vintages[mask].dt.to_period(freq).astype("int64")
        result[mask] = date_periods - vintage_periods

    df["target_minus_vintage"] = result
    return df


def infer_last_observation_dates(
    forecasts: pd.DataFrame,
    variable: str,
    frequency: str,
    fallback_outturns: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """Infer each vintage's final observed target date.

    The earliest available forecast horizon across all forecast identities for
    each vintage determines the cutoff. A horizon of ``h`` means that the
    final observation used for estimation is ``h + 1`` periods before the
    forecast target. If forecasts are unavailable, the latest outturn date
    available in each vintage provides the cutoff instead.
    """
    if forecasts is not None and not forecasts.empty:
        relevant = forecasts[(forecasts["variable"] == variable) & (forecasts["frequency"] == frequency)].copy()
        if not relevant.empty:
            date_offset = pd.offsets.QuarterEnd() if frequency == "Q" else pd.offsets.MonthEnd()
            earliest_horizon = relevant.groupby("vintage_date")["forecast_horizon"].transform("min")
            earliest_horizon_rows = relevant[relevant["forecast_horizon"] == earliest_horizon].copy()
            earliest_horizon_rows["last_observation_date"] = [
                target_date - (int(horizon) + 1) * date_offset
                for target_date, horizon in zip(
                    earliest_horizon_rows["date"], earliest_horizon_rows["forecast_horizon"], strict=False
                )
            ]

            return earliest_horizon_rows.groupby("vintage_date")["last_observation_date"].min()

    if (forecasts is None or forecasts.empty) and fallback_outturns is not None and not fallback_outturns.empty:
        relevant = fallback_outturns[
            (fallback_outturns["variable"] == variable)
            & (fallback_outturns["frequency"] == frequency)
            & fallback_outturns["vintage_date"].notna()
        ]
        if not relevant.empty:
            return relevant.groupby("vintage_date")["date"].max()

    raise ValueError(
        "Cannot infer last observation dates without supplied forecasts for "
        f"variable '{variable}' and frequency '{frequency}'. Add forecasts with vintage dates first."
    )


def compute_days_in_period(vintage_dates: pd.Series, frequencies: pd.Series) -> pd.Series:
    """Compute the number of days from the start of the vintage date's own period.

    For quarterly frequency, the period is the calendar quarter.
    For monthly frequency, the period is the calendar month.

    Parameters
    ----------
    vintage_dates : pd.Series
        Series of vintage dates (datetime-like).
    frequencies : pd.Series
        Series of frequency strings ('Q' or 'M'), aligned with vintage_dates.

    Returns
    -------
    pd.Series
        Series with the number of days elapsed since the period start.

    Examples
    --------
    >>> import pandas as pd
    >>> dates = pd.Series([pd.Timestamp("2024-02-14"), pd.Timestamp("2024-05-10")])
    >>> freqs = pd.Series(["Q", "Q"])
    >>> compute_days_in_period(dates, freqs).tolist() == [44, 39]
    True
    """
    vintage_dates = pd.to_datetime(vintage_dates)
    result = pd.Series(index=vintage_dates.index, dtype=int)

    for freq in frequencies.unique():
        mask = frequencies == freq
        dates = vintage_dates[mask]

        if freq == "Q":
            period_starts = dates.dt.to_period("Q").dt.start_time
        elif freq == "M":
            period_starts = dates.dt.to_period("M").dt.start_time
        else:
            raise ValueError(f"Unsupported frequency: {freq}")

        result[mask] = (dates - period_starts).dt.days

    return result
