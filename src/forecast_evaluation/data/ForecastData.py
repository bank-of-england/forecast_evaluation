import copy
import re
import warnings
from collections.abc import Iterable
from contextlib import contextmanager
from typing import Callable, Literal, Optional, Union

import numpy as np
import pandas as pd
import pandera.pandas as pa

from forecast_evaluation.core.main_table import build_main_table
from forecast_evaluation.core.transformations import drop_superseded_outturns, prepare_forecasts, prepare_outturns
from forecast_evaluation.data._plotting_mixin import PlottingMixin
from forecast_evaluation.data.loader import load_fer_forecasts, load_fer_outturns
from forecast_evaluation.data.schema import FORECAST_REQUIRED_COLUMNS, OUTTURN_REQUIRED_COLUMNS, create_data_schema
from forecast_evaluation.data.utils import (
    compute_target_minus_vintage,
    construct_unique_id,
    filter_fer_models,
    filter_fer_variables,
    filter_tables,
)

BENCHMARK_MODELS = ["AR", "random_walk"]
_UNSET = object()

_TABLE_LABELS = {
    "_forecasts": "forecasts",
    "_outturns": "outturns",
    "_main_table": "main table",
    "_density_forecasts": "density forecasts",
}


def _add_compatibility_forecast_horizon(
    df: pd.DataFrame,
    first_forecast_horizon: Optional[Union[int, dict[str, int]]],
) -> pd.DataFrame:
    if "forecast_horizon" in df.columns:
        if first_forecast_horizon is not None:
            warnings.warn(
                "'first_forecast_horizon' is deprecated and ignored when 'forecast_horizon' is provided.",
                FutureWarning,
                stacklevel=3,
            )
        return df

    distance = compute_target_minus_vintage(df)["target_minus_vintage"]
    if first_forecast_horizon is None:
        warnings.warn(
            "Forecasts input has no 'forecast_horizon' column; deriving it from 'target_minus_vintage'. "
            "Supply 'forecast_horizon' explicitly because this compatibility behaviour is deprecated.",
            FutureWarning,
            stacklevel=3,
        )
        df["forecast_horizon"] = distance
    else:
        warnings.warn(
            "'first_forecast_horizon' is deprecated; supply 'forecast_horizon' explicitly instead.",
            FutureWarning,
            stacklevel=3,
        )
        if isinstance(first_forecast_horizon, dict):
            threshold = df["variable"].map(first_forecast_horizon).fillna(0)
        else:
            threshold = first_forecast_horizon
        df["forecast_horizon"] = distance - threshold

    return df


@contextmanager
def _atomic_state(obj: object, *attributes: str):
    """Restore the named attributes of ``obj`` if the block raises.

    Keeps a reference to each attribute rather than a copy, so code inside the
    block must rebind attributes rather than mutate them in place.
    """
    saved = [(name, getattr(obj, name)) for name in attributes]
    try:
        yield
    except Exception:
        for name, value in saved:
            setattr(obj, name, value)
        raise


class ForecastData(PlottingMixin):
    """Class for validation and extending forecast data.

    The main method is .add_forecasts() which validates the input data and compute relevant dataframes.
    underscore indicates that the object only meant to be used internally.

    Notes
    -----
    Each ForecastData instance should only contain forecasts of a single frequency (e.g., all quarterly
    or all monthly). To work with multiple frequencies, create separate ForecastData instances for each frequency.
    """

    default_k = 12

    # Forecast tables that carry the id columns; subclasses may store more.
    _forecast_tables = ("_raw_forecasts", "_forecasts")

    def __init__(
        self,
        outturns_data: Optional[pd.DataFrame] = None,
        forecasts_data: Optional[pd.DataFrame] = None,
        load_fer: Optional[bool] = False,
        *,
        extra_ids: Optional[list[str]] = None,
        metric: Literal["levels", "pop", "yoy"] = "levels",
        compute_levels: bool = True,
        data_check: bool = True,
        outturn_vintages: bool = True,
        default_k: Optional[int] = None,
        first_forecast_horizon: Optional[Union[int, dict[str, int]]] = None,
    ):
        """Initialise with user data, FER data or null.

        Parameters
        ----------
        outturns_data : pd.DataFrame, optional
            DataFrame containing outturn records to add on initialisation. Default is None.
            May already contain ``pop``/``yoy`` rows (for example another object's ``outturns``);
            see :meth:`add_outturns`.
        forecasts_data : pd.DataFrame, optional
            DataFrame containing forecast records to add on initialisation. Default is None.
        load_fer : bool, optional
            Whether to load FER outturns and forecast data on initialisation. Default is False.
        extra_ids: Optional[list[str]], optional
            List of extra label columns (in addition to 'source') present in the forecasts data. Default is None.
        metric : str, optional
            Metric to assign to the forecasts if 'metric' column is not present or contains null values.
            Default is 'levels'. Options: 'levels', 'pop', 'yoy'.
        compute_levels : bool, optional
            Whether to automatically transform non-levels forecasts to levels if outturns data is available.
            When True, forecasts in 'pop' and 'yoy' metrics will be converted to levels
            using the available outturns data.
            Useful if you add 'pop' and want to analyse 'yoy' forecasts and vice versa.
            If the transformation fails for specific groups (e.g., due to insufficient
            historical data), those groups will be skipped with a warning message.
            Default is True.
        data_check : bool, optional
            Whether to run data checks when adding forecasts. See :meth:`add_forecasts` for details.
            Default is True.
        outturn_vintages : bool, optional
            Whether the outturn data contains vintage information (multiple releases of the same data
            point over time). When False, the data is assumed to contain a single final outturn per
            date, and column ``vintage_date`` is not required in the outturn data.
            The ``k`` and ``latest_vintage`` columns in the main table will be set to
            sentinel values and ``filter_k`` will be a no-op. Features that depend on outturn
            revisions (e.g., ``plot_outturn_revisions``, ``create_outturn_revisions``) will raise
            an error. Default is True.
        default_k : int or None, optional
            Default outturn revision index used by evaluation functions when ``k`` is omitted.
            If None, uses the class default.
        first_forecast_horizon : int or dict[str, int], optional
            DEPRECATED legacy value used when the input does not provide
            ``forecast_horizon``. In that case, the missing horizon is derived from
            ``target_minus_vintage`` and a ``FutureWarning`` is emitted. If this argument is
            omitted too, the same deprecated fallback is used without a shift. Supply
            ``forecast_horizon`` explicitly instead.
        """
        self._raw_forecasts = pd.DataFrame()
        self._compute_levels = compute_levels
        self._convert_to_levels = pd.Series(dtype=bool)
        self._raw_outturns = pd.DataFrame()
        self._outturns = pd.DataFrame()
        self._forecasts = pd.DataFrame()
        self._main_table = pd.DataFrame()
        self._id_columns = None
        self.default_k = type(self).default_k if default_k is None else default_k
        self.first_forecast_horizon = copy.deepcopy(first_forecast_horizon)
        self._outturn_vintages = outturn_vintages
        self._outturns_by_vintage = outturn_vintages

        if load_fer:
            self.add_fer_data()

        if outturns_data is not None:
            self.add_outturns(outturns_data, metric=metric)

        if forecasts_data is not None:
            self.add_forecasts(
                forecasts_data,
                extra_ids=extra_ids,
                metric=metric,
                compute_levels=compute_levels,
                data_check=data_check,
                first_forecast_horizon=first_forecast_horizon,
            )

    def __repr__(self) -> str:
        """Return DataFrame representation when printing the class."""
        return self._raw_forecasts.__repr__()

    def _repr_html_(self) -> str | None:
        """Return HTML representation for Jupyter notebooks."""
        return self._raw_forecasts._repr_html_()

    def copy(self) -> "ForecastData":
        """Return a deep copy of the ForecastData object."""
        return copy.deepcopy(self)

    def add_outturns(self, df: pd.DataFrame, *, metric: Literal["levels", "pop", "yoy"] = "levels") -> None:
        """Validate new outturns and add them to the outturns dataset

        ``pop`` and ``yoy`` are derived from the ``levels`` rows. Supplied ``pop``/``yoy`` rows (for example
        ``other.outturns``) are kept instead of the derived rows with the same variable, frequency, date,
        vintage_date and metric, so nothing is duplicated; this also applies to derived rows already stored
        (supplied rows supersede them, and stored supplied rows supersede newly derived ones). If a supplied
        value differs from the derived value by more than a small tolerance, the supplied value is kept and
        one ``UserWarning`` reports how many rows differ and the largest absolute difference. Aligned nowcast
        snapshot rows (``_aligned``) are exempt from that warning.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing new outturn records to add.
        metric : str, optional
            Metric to assign to the outturns if 'metric' column is not present or contains null values.
            Default is 'levels'. Options: 'levels', 'pop', 'yoy'.
        """
        df = df.copy()

        # When outturn_vintages is False, auto-populate the missing vintage date.
        if not self._outturn_vintages:
            if "vintage_date" not in df.columns:
                df["vintage_date"] = pd.NaT

        # Handle metric column: use column values if present, otherwise use parameter
        if "metric" not in df.columns:
            warnings.warn(
                f"Outturns input has no 'metric' column; assigning metric='{metric}' to all rows.",
                stacklevel=2,
            )
            df["metric"] = metric
        else:
            # Fill any null values in metric column with the parameter value
            df["metric"] = df["metric"].fillna(metric)

        # Validate that all metrics are valid
        valid_metrics = ["levels", "pop", "yoy"]
        invalid_metrics = df[~df["metric"].isin(valid_metrics)]["metric"].unique()
        if len(invalid_metrics) > 0:
            raise ValueError(f"Invalid metric values found: {invalid_metrics}. Valid options: {valid_metrics}")

        # Validate records using the ForecastRecord model
        # Include 'metric' as an optional column in validation
        df_validated = _validate_records(df, optional_columns=["metric"], nullable_vintage=not self._outturn_vintages)
        df_validated = compute_target_minus_vintage(df_validated)

        # Check for duplicates if there are already some records stored
        if not self._raw_outturns.empty:
            df_validated_unique = _check_duplicates(df_validated, self._raw_outturns)
        else:
            df_validated_unique = df_validated

        # Transform outturns (prepare_outturns handles metric-specific logic)
        outturns = prepare_outturns(df_validated_unique, outturn_vintages=self._outturns_by_vintage)

        # Supplied pop/yoy rows win over derived rows already stored, and vice versa.
        existing_outturns = self._outturns
        if not self._raw_outturns.empty:
            stored_supplied = self._raw_outturns[self._raw_outturns["metric"] != "levels"]
            outturns = drop_superseded_outturns(outturns, stored_supplied)
            new_supplied = df_validated_unique[df_validated_unique["metric"] != "levels"]
            existing_outturns = drop_superseded_outturns(existing_outturns, new_supplied)

        self._outturns = pd.concat([existing_outturns, outturns], ignore_index=True)
        self._raw_outturns = pd.concat([self._raw_outturns, df_validated_unique], ignore_index=True)

    def add_forecasts(
        self,
        df: pd.DataFrame,
        *,
        extra_ids: Optional[list[str]] = None,
        metric: Literal["levels", "pop", "yoy"] = "levels",
        compute_levels: bool | None = None,
        data_check: bool = True,
        first_forecast_horizon: Optional[Union[int, dict[str, int]]] = _UNSET,
    ) -> None:
        """Validate new forecasts, transform forecasts and outturns and compute main table and revisions.

        If any validation or transformation step fails, the instance is left unchanged.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing new forecast records to add.
        extra_ids : list of str, optional
            List of extra label/identification columns (in addition to 'source') present in the forecasts data.
            Default is None.
        metric : str, optional
            Metric to assign to the forecasts if 'metric' column is not present or contains null values.
            Default is 'levels'. Options: 'levels', 'pop', 'yoy'.
        compute_levels : bool, optional
            Whether to automatically transform non-levels forecasts to levels if outturns data is available.
            When True, forecasts in 'pop' and 'yoy' metrics will be converted to levels
            using the available outturns data.
            Useful if you add 'pop' and want to analyse 'yoy' forecasts and vice versa.
            If the transformation fails for specific groups (e.g., due to insufficient
            historical data), those groups will be skipped with a warning message.
            Defaults to the constructor setting.
        data_check : bool, optional
            Whether to run data checks comparing forecast values to outturns
            per (source, variable, metric, frequency) group. When True:

            - **Horizon-zero published-target check**: if rows with
                ``forecast_horizon == 0`` match an outturn released on or before the forecast vintage
                at the target date, warns that the target was already published at the forecast
                vintage. A negative ``target_minus_vintage`` alone is not flagged because it can be
                a legitimate backcast caused by a publication lag. Explicitly negative forecast
                horizons are allowed and are not flagged by this check.
            - **Vintage-distance -1 check** (primary): if ``target_minus_vintage == -1`` rows exist,
              each is compared to the outturn **from the same vintage** at the same date.
              Warns if the mean absolute deviation exceeds 0.5 std of the outturn series.
            - **IQR ratio check** (fallback): over all (date, vintage_date) pairs that
              overlap, warns if the forecast IQR differs from the outturn IQR by >5x.

            Detects common user errors: wrong ``metric`` column, scaling mistakes
            (e.g. ``pct*100`` instead of ``pct``), or non-real-time vintages.

            Warnings only; never raises errors. Set to ``False`` to disable.
            Default is True.
        first_forecast_horizon : int or dict[str, int], optional
            DEPRECATED legacy value used only when ``forecast_horizon`` is absent. In that case,
            the missing horizon is derived from ``target_minus_vintage`` and a ``FutureWarning``
            is emitted. If this argument is omitted too, the same deprecated fallback is used
            without a shift. The argument is ignored when ``forecast_horizon`` is present.
            Supply ``forecast_horizon`` explicitly instead.
        Notes
        -----
        Outturns must be added before forecasts (call add_outturns first).
        All forecasts added to a ForecastData instance must have the same frequency. To work with forecasts of
        different frequencies, create separate ForecastData instances for each frequency.
        When compute_levels is True, sufficient historical outturn data is required for transformation,
        especially for 'yoy' metrics which need data from one year prior.
        """
        with _atomic_state(self, *self._forecast_state):
            self._add_forecasts(
                df,
                extra_ids=extra_ids,
                metric=metric,
                compute_levels=self._compute_levels if compute_levels is None else compute_levels,
                data_check=data_check,
                first_forecast_horizon=first_forecast_horizon,
            )

    def _add_forecasts(
        self,
        df: pd.DataFrame,
        *,
        extra_ids: Optional[list[str]] = None,
        metric: Literal["levels", "pop", "yoy"] = "levels",
        compute_levels: bool = True,
        data_check: bool = True,
        first_forecast_horizon: Optional[Union[int, dict[str, int]]] = _UNSET,
    ) -> None:
        """Add forecasts without rolling back on failure; see :meth:`add_forecasts`."""
        df = self._validate_new_forecasts(
            df,
            stored="_raw_forecasts",
            extra_ids=extra_ids,
            metric=metric,
            first_forecast_horizon=first_forecast_horizon,
        )

        # data-check forecast values against outturns
        if data_check:
            _check_forecast_data(df, self._outturns)

        df = df[df["forecast_horizon"] >= 0].copy()
        if df.empty:
            warnings.warn("No forecasts available after filtering/validation.", UserWarning, stacklevel=2)
            return

        # Transform forecasts (prepare_forecasts handles metric-specific logic and auto-transformation)
        forecasts = prepare_forecasts(
            df,
            self._raw_outturns,
            self._id_columns,
            compute_levels=compute_levels,
            outturn_vintages=self._outturns_by_vintage,
        )

        main_table = build_main_table(
            forecasts,
            self._outturns,
            self._id_columns,
            frequency=forecasts["frequency"].iloc[0] if not forecasts.empty else "Q",
            outturn_vintages=self._outturn_vintages,
        )

        # Filter out rows already present before appending (anti-join, O(n_new + n_existing)).
        # This is needed because derived/transformed rows (e.g. levels back-computed from
        # pop/yoy, or pop/yoy derived from levels) can slip through _check_duplicates when
        # add_forecasts is called repeatedly with already-transformed data.
        raw_id_cols = [c for c in df.columns if c != "value"]
        df = _exclude_existing_rows(df, self._raw_forecasts, raw_id_cols)
        self._raw_forecasts = pd.concat([self._raw_forecasts, df], ignore_index=True)
        self._convert_to_levels = pd.concat(
            [self._convert_to_levels, pd.Series(compute_levels, index=df.index, dtype=bool)], ignore_index=True
        )

        forecast_id_cols = [c for c in forecasts.columns if c != "value"]
        forecasts = _exclude_existing_rows(forecasts, self._forecasts, forecast_id_cols)
        self._forecasts = pd.concat([self._forecasts, forecasts], ignore_index=True)

        main_table_id_cols = [
            c for c in main_table.columns if c not in ("value_forecast", "value_outturn", "forecast_error")
        ]
        main_table = _exclude_existing_rows(main_table, self._main_table, main_table_id_cols)
        self._main_table = pd.concat([self._main_table, main_table], ignore_index=True)

    def _validate_new_forecasts(
        self,
        df: pd.DataFrame,
        *,
        stored: str,
        extra_ids: Optional[list[str]] = None,
        extra_columns: Optional[list[str]] = None,
        metric: Literal["levels", "pop", "yoy"] = "levels",
        first_forecast_horizon: Optional[Union[int, dict[str, int]]] = _UNSET,
        density_data: bool = False,
    ) -> pd.DataFrame:
        """Validate a batch of forecasts against the ``stored`` table and label it with a ``unique_id``.

        Aligns the id columns of the batch with those of the stored forecast tables.
        ``extra_columns`` are validated like ``extra_ids`` but do not identify a forecast.
        """
        if self._raw_outturns is None or self._raw_outturns.empty:
            raise ValueError(
                "Outturns must be added before forecasts. Call add_outturns(outturns_df) before add_forecasts(...)."
            )

        df = df.copy()

        if first_forecast_horizon is not _UNSET:
            if isinstance(self.first_forecast_horizon, dict) and isinstance(first_forecast_horizon, dict):
                self.first_forecast_horizon = {
                    **self.first_forecast_horizon,
                    **first_forecast_horizon,
                }
            else:
                self.first_forecast_horizon = copy.deepcopy(first_forecast_horizon)

        df = _add_compatibility_forecast_horizon(df, self.first_forecast_horizon)

        # Handle metric column: use column values if present, otherwise use parameter
        if "metric" not in df.columns:
            warnings.warn(
                f"Forecasts input has no 'metric' column; assigning metric='{metric}' to all rows.",
                stacklevel=2,
            )
            df["metric"] = metric
        else:
            # Fill any null values in metric column with the parameter value
            df["metric"] = df["metric"].fillna(metric)

        # Validate that all metrics are valid
        valid_metrics = ["levels", "pop", "yoy"]
        invalid_metrics = df[~df["metric"].isin(valid_metrics)]["metric"].unique()
        if len(invalid_metrics) > 0:
            raise ValueError(f"Invalid metric values found: {invalid_metrics}. Valid options: {valid_metrics}")

        # Convert extra col names to contain only letters, numbers, and underscores
        df, extra_ids = _fix_extra_columns(df, list(extra_ids or []))

        df = _validate_records(
            df,
            forecast=True,
            optional_columns=["metric", *extra_ids, *(extra_columns or [])],
            density_data=density_data,
        )
        df = compute_target_minus_vintage(df)

        # Check frequency uniqueness and consistency
        new_frequencies = df["frequency"].unique()
        if len(new_frequencies) > 1:
            raise ValueError(
                f"Forecasts being added contain multiple frequencies: {new_frequencies.tolist()}. "
                f"Each ForecastData instance should only contain forecasts of a single frequency. "
                f"Please add forecasts with different frequencies separately using different ForecastData instances."
            )

        if len(new_frequencies):
            new_freq = new_frequencies[0]
            for table in self._forecast_tables:
                existing_forecasts = getattr(self, table)
                if not existing_forecasts.empty:
                    existing_freq = existing_forecasts["frequency"].iloc[0]
                    if new_freq == existing_freq:
                        continue
                    raise ValueError(
                        f"New forecasts have frequency '{new_freq}' but existing data has frequency '{existing_freq}'. "
                        f"Each ForecastData instance should only contain forecasts of a single frequency. "
                        f"Please create a new ForecastData instance for forecasts with different frequencies."
                    )

        # ID columns
        id_cols = ["source", *extra_ids]
        if self._id_columns is None:
            self._id_columns = id_cols
        else:
            # check that the id columns of the new forecasts match the existing ones
            # and if not adjust the datasets
            if set(self._id_columns) != set(id_cols):
                all_id_cols = self._id_columns + [col for col in id_cols if col not in self._id_columns]
                for col in all_id_cols:
                    if col not in self._id_columns:
                        # add missing columns to existing data
                        for table in self._forecast_tables:
                            setattr(self, table, getattr(self, table).assign(**{col: pd.NA}))
                        self._id_columns = self._id_columns + [col]
                    if col not in id_cols:
                        # add missing columns to new data
                        df[col] = pd.NA

                for table_name in (*self._forecast_tables, "_main_table"):
                    table = getattr(self, table_name)
                    if table.empty:
                        continue
                    missing_id_cols = {col: pd.NA for col in self._id_columns if col not in table.columns}
                    if missing_id_cols:
                        table = table.assign(**missing_id_cols)
                    setattr(
                        self,
                        table_name,
                        table.assign(unique_id=construct_unique_id(table, self._id_columns)),
                    )

        # Compare against the raw input records, not derived ones such as levels computed
        # from pop/yoy, which would raise false positives.
        if not getattr(self, stored).empty:
            df = _check_duplicates(df, getattr(self, stored))

        _check_missing_outturns(df, self._raw_outturns)

        df["unique_id"] = construct_unique_id(df, self._id_columns)
        return df

    def create_pseudo_vintages(
        self,
        fill_to: str,
        vintage_frequency: Literal["M", "Q"] = "Q",
        publication_lags: dict[str, int] | None = None,
    ) -> None:
        """Create pseudo vintages for outturns.

        Starts from the earliest available vintage in the data and fills backward to ``fill_to``.

        This method computes the publication lag from existing data and creates a full vintage
        structure where each vintage contains all data available at that point in time.
        A vintage at date X contains all data up to (X - publication_lag).

        Parameters
        ----------
        fill_to : str
            The earliest vintage date to create (i.e. how far back to fill). Format 'YYYY-MM-DD'.
            Vintages are generated from this date up to the earliest existing vintage in the data.
        vintage_frequency : str, optional
            Frequency at which to create vintages. Default is 'Q' (quarterly).
            Options: 'M' (monthly), 'Q' (quarterly).
        publication_lags : dict[str, int] or None, optional
            A dictionary mapping variable names to their publication lag (in units of
            ``vintage_frequency``). If None (default), the lag is computed from existing data.

        Notes
        -----
        - Computes publication lag per variable from existing data (max_vintage - max_date)
        - Expands the dataset by creating multiple vintage records for each data point
        - Each vintage V includes all data points D where (D + lag) <= V
        - Requires outturns to already have vintage_date values to compute the lag
        """
        if self._raw_outturns.empty:
            raise ValueError("No outturns data available. Add outturns before creating pseudo vintages.")

        # check that vintage_frequency is valid
        if vintage_frequency not in ["M", "Q"]:
            raise ValueError(
                f"Invalid vintage_frequency: {vintage_frequency}."
                f"Valid options are 'M' for monthly and 'Q' for quarterly."
            )

        df = self._raw_outturns.copy()

        # if vintage_date is NaT (when outturn_vintages=False),
        # set vintage to latest date in the data
        if df["vintage_date"].isna().all():
            latest_date = df["date"].max()
            df["vintage_date"] = latest_date
            df = compute_target_minus_vintage(df)

        # Create the dataframe that will be propagated to the new vintages
        # For each variable, select only the rows from the earliest available vintage
        df_propagate = df[df["vintage_date"] == df.groupby("variable")["vintage_date"].transform("min")]
        # Compute publication lag per variable in units of vintage_frequency
        lag_diff = (
            df_propagate["vintage_date"].dt.to_period(vintage_frequency)
            - df_propagate["date"].dt.to_period(vintage_frequency)
        ).apply(lambda x: x.n)
        df_propagate["publication_lag"] = lag_diff.groupby(df_propagate["variable"]).transform("min")

        # Override with user-provided lags where available
        if publication_lags is not None:
            provided = df_propagate["variable"].map(publication_lags)
            mask = provided.notna()
            df_propagate.loc[mask, "publication_lag"] = provided[mask].astype(int)

        # Precompute publication_date: earliest vintage at which each data point becomes available
        offset = pd.tseries.frequencies.to_offset(f"{vintage_frequency}E")
        df_propagate["publication_date"] = df_propagate.apply(
            lambda row: row["date"] + row["publication_lag"] * offset, axis=1
        )

        # Generate vintage dates from fill_to up to the earliest real vintage in the data.
        # The per-variable mask (vintage < earliest_vintage) handles each variable's own cutoff.
        start_vintage = pd.to_datetime(fill_to).normalize()
        end_vintage = df_propagate["vintage_date"].max()

        # Check the start_vintage is before the end_vintage
        if start_vintage >= end_vintage:
            raise ValueError(
                f"fill_to ({fill_to}) must be earlier than the latest per-variable earliest vintage "
                f"({end_vintage.date()})."
            )

        # Create range of vintage dates
        # replace with period end
        offset_freq = f"{vintage_frequency}E"
        vintage_dates = pd.date_range(
            start=start_vintage, end=end_vintage, freq=pd.tseries.frequencies.to_offset(offset_freq)
        )

        # Convert to match df["vintage_date"] type (datetime64[ns] without frequency)
        vintage_dates = pd.DatetimeIndex(vintage_dates)

        # Loop through vintages and filter data vectorized for each vintage
        expanded_rows = []
        for vintage in vintage_dates:
            # Keep rows where data was available at this vintage (publication_date <= vintage)
            mask = df_propagate["publication_date"] <= vintage
            mask = mask & (vintage < df_propagate["vintage_date"])  # only propagate to earlier vintages
            filtered_rows = df_propagate[mask].copy()
            filtered_rows["vintage_date"] = vintage
            expanded_rows.append(filtered_rows)

        # Create expanded dataframe
        expanded_df = pd.concat(expanded_rows, ignore_index=True).drop(columns=["publication_lag", "publication_date"])

        # Recompute vintage distance using each row's actual frequency.
        expanded_df = compute_target_minus_vintage(expanded_df)

        # Update raw outturns
        self._raw_outturns = pd.concat([expanded_df, self._raw_outturns], ignore_index=True)

        # Synthetic releases are separate snapshots, even when the real observations have no revisions.
        self._outturns_by_vintage = True
        outturns = prepare_outturns(self._raw_outturns, outturn_vintages=self._outturns_by_vintage)
        self._outturns = outturns

        # Recompute main table if forecasts exist
        if not self._forecasts.empty:
            main_table = build_main_table(
                self._forecasts,
                self._outturns,
                self._id_columns,
                frequency=self._forecasts["frequency"].iloc[0],
                outturn_vintages=self._outturn_vintages,
            )
            self._main_table = main_table

    def add_fer_outturns(self) -> None:
        """Load and add FER outturn data to existing records."""
        fer_outturns = load_fer_outturns()
        self.add_outturns(fer_outturns, metric="levels")

    def add_fer_forecasts(self) -> None:
        """Load and add FER forecast data to existing records."""
        fer_forecasts = load_fer_forecasts()
        self.add_forecasts(fer_forecasts)

    def add_fer_data(self) -> None:
        """Load and add FER outturns and forecast data to existing records."""
        self.add_fer_outturns()
        self.add_fer_forecasts()

    def filter_fer(self) -> None:
        """Filter the main dataset to only include specific variable-metric and model combinations.

        Does nothing when the main table is empty (for example a density-only object). Density
        tables are not filtered: the FER model list does not contain density sources.
        """
        if self._main_table.empty:
            return
        self._main_table = filter_fer_variables(self._main_table)
        self._main_table = filter_fer_models(self._main_table)

    def _require_point_forecasts(self) -> None:
        """Raise a ValueError if no point forecasts have been loaded (filters are not considered)."""
        if self._raw_forecasts.empty:
            raise ValueError(self._no_point_forecasts_message())

    def _no_point_forecasts_message(self) -> str:
        return "No point forecasts loaded. Add them with add_forecasts() before running point-forecast analyses."

    def _apply_filter_with_standardized_columns(
        self,
        df: pd.DataFrame,
        rename_cols: bool,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        start_vintage: Optional[str] = None,
        end_vintage: Optional[str] = None,
        variables: Optional[Union[str, list[str]]] = None,
        metrics: Optional[list[str]] = None,
        sources: Optional[Union[str, list[str]]] = None,
        frequencies: Optional[Union[str, list[str]]] = None,
        custom_filter: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
        table: Optional[str] = None,
        skipped: Optional[dict[str, str]] = None,
    ) -> pd.DataFrame:
        """Apply filter_tables with standardized column names.

        If ``skipped`` is given, ``skipped[table]`` records the column that made ``custom_filter`` skip this table.
        """
        # Temporarily rename if needed
        if rename_cols:
            df = df.rename(columns={"vintage_date": "vintage_date_forecast"})

        # Apply filter
        missing = []
        df = filter_tables(
            df,
            start_date,
            end_date,
            start_vintage,
            end_vintage,
            variables,
            metrics,
            sources,
            frequencies,
            custom_filter,
            skipped=missing,
        )
        if missing and skipped is not None:
            skipped[table] = missing[0]

        # Rename back if needed
        if rename_cols:
            df = df.rename(columns={"vintage_date_forecast": "vintage_date"})

        return df

    def filter(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        start_vintage: Optional[str] = None,
        end_vintage: Optional[str] = None,
        variables: Optional[Union[str, list[str]]] = None,
        metrics: Optional[list[str]] = None,
        sources: Optional[Union[str, list[str]]] = None,
        frequencies: Optional[Union[str, list[str]]] = None,
        custom_filter: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    ) -> None:
        """Filter the forecasts, outturns and main tables to only include data within specified
        date and vintage ranges, and optionally by variables, metrics, sources, or a custom filter.

        Parameters
        ----------
        start_date : str, optional
            Start date to filter forecasts (inclusive). Format 'YYYY-MM-DD'.
            Default is None in which case the analysis starts with the earliest date.
        end_date : str, optional
            End date to filter forecasts (inclusive). Format 'YYYY-MM-DD'.
            Default is None in which case the analysis ends with the latest date.
        start_vintage : str, optional
            Start vintage date to filter forecasts (inclusive). Format 'YYYY-MM-DD'.
            Default is None in which case the analysis starts with the earliest vintage.
        end_vintage : str, optional
            End vintage date to filter forecasts (inclusive). Format 'YYYY-MM-DD'.
            Default is None in which case the analysis ends with the latest vintage.
        variables : str or list of str, optional
            List of variable identifiers to filter. Default is None (no filtering).
        metrics : list of str, optional
            List of metric identifiers to filter. Default is None (no filtering).
        sources : str or list of str, optional
            List of source identifiers to filter. Default is None (no filtering).
        frequencies : str or list of str, optional
            List of frequency identifiers to filter. Default is None (no filtering).
        custom_filter : Callable[[pd.DataFrame], pd.DataFrame], optional
            A custom filtering function that takes a DataFrame as input and returns a filtered DataFrame.
            Default is None. Custom filters should use 'vintage_date_forecast' as the column name.
        """
        updates, skipped = self._filtered_tables(
            start_date=start_date,
            end_date=end_date,
            start_vintage=start_vintage,
            end_vintage=end_vintage,
            variables=variables,
            metrics=metrics,
            sources=sources,
            frequencies=frequencies,
            custom_filter=custom_filter,
        )
        self._commit_filter(updates, skipped)

    def _filtered_tables(
        self, skipped: Optional[dict[str, str]] = None, **criteria
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        """Return the filtered forecasts, outturns and main tables without assigning them.

        Also returns the tables (and missing column) for which ``custom_filter`` was skipped.
        """
        skipped = {} if skipped is None else skipped
        updates = {}
        if not self._forecasts.empty:
            updates["_forecasts"] = self._apply_filter_with_standardized_columns(
                self._forecasts, rename_cols=True, table="_forecasts", skipped=skipped, **criteria
            )

        # Outturns have no source dimension.
        updates["_outturns"] = self._apply_filter_with_standardized_columns(
            self._outturns, rename_cols=True, table="_outturns", skipped=skipped, **{**criteria, "sources": None}
        )

        if not self._main_table.empty:
            updates["_main_table"] = self._apply_filter_with_standardized_columns(
                self._main_table, rename_cols=False, table="_main_table", skipped=skipped, **criteria
            )
        return updates, skipped

    def _commit_filter(self, updates: dict[str, pd.DataFrame], skipped: dict[str, str]) -> None:
        """Assign the filtered tables, warning if ``custom_filter`` was skipped on every one."""
        for name, table in updates.items():
            setattr(self, name, table)

        # A column present in only some tables is a table-specific filter, not a typo.
        if skipped and len(skipped) == len(updates):
            for name, column in skipped.items():
                warnings.warn(
                    f"custom_filter was not applied to the '{_TABLE_LABELS[name]}' table: column '{column}' not found.",
                    UserWarning,
                    stacklevel=3,
                )

    def clear_filter(self) -> None:
        """Reset the forecasts, outturns and main tables to include all original data."""
        # Density-only instances have no point forecasts for build_main_table to join.
        if self._raw_forecasts.empty:
            self._forecasts = self._raw_forecasts.copy()
            self._outturns = prepare_outturns(self._raw_outturns, outturn_vintages=self._outturns_by_vintage)
            self._main_table = pd.DataFrame()
            return

        # Separate forecasts and outturns
        forecasts = prepare_forecasts(
            self._raw_forecasts,
            self._raw_outturns,
            self._id_columns,
            compute_levels=self._convert_to_levels,
            outturn_vintages=self._outturns_by_vintage,
        )
        outturns = prepare_outturns(self._raw_outturns, outturn_vintages=self._outturns_by_vintage)

        # Rebuilding mixed batches can produce the same columns in a different order.
        original_columns = self._forecasts.columns.intersection(forecasts.columns, sort=False)
        self._forecasts = forecasts.reindex(columns=original_columns.union(forecasts.columns, sort=False))
        self._outturns = outturns
        self._main_table = build_main_table(
            forecasts,
            outturns,
            self._id_columns,
            frequency=forecasts["frequency"].iloc[0] if not forecasts.empty else "Q",
            outturn_vintages=self._outturn_vintages,
        )

    @property
    def df(self) -> pd.DataFrame:
        """Get the main DataFrame.

        Alongside the forecaster-supplied ``forecast_horizon``, includes
        ``target_minus_vintage``: the forecast target's period distance from its
        vintage (``date`` minus ``vintage_date``, in periods at the row's frequency).
        It is derived, not supplied, and is used internally for calendar/vintage
        geometry rather than information content.
        """
        return self._main_table

    @property
    def forecasts(self) -> pd.DataFrame:
        """Get forecasts."""
        return self._forecasts

    @property
    def outturns(self) -> pd.DataFrame:
        """Get outturns."""
        return self._outturns

    @property
    def forecast_required_columns(self) -> list[str]:
        """Get the required columns list to help the user."""
        return FORECAST_REQUIRED_COLUMNS

    @property
    def outturn_required_columns(self) -> list[str]:
        """Get the required columns list to help the user."""
        return OUTTURN_REQUIRED_COLUMNS

    @property
    def id_columns(self) -> Optional[list[str]]:
        """Get identification / labelling columns."""
        return self._id_columns

    @property
    def _forecast_state(self) -> tuple[str, ...]:
        """Attributes mutated while adding forecasts, restored on failure."""
        return ("first_forecast_horizon", "_id_columns", "_main_table", "_convert_to_levels", *self._forecast_tables)

    @property
    def _extra_ids(self) -> list[str]:
        """Id columns other than 'source'."""
        return [col for col in self._id_columns or [] if col != "source"]

    @property
    def outturn_vintages(self) -> bool:
        """Whether the outturn data contains vintage information."""
        return self._outturn_vintages

    @property
    def uses_intra_period_vintages(self) -> bool:
        """Whether forecast vintages are intra-period releases for the same target period.

        When True, a target period has many forecast vintages and outturn releases within
        it, so analyses that assume one forecast per (source, horizon, period) - efficiency,
        forecast revision, correlation and radar analyses - do not apply, while intra-period
        analyses do.
        """
        return False

    @property
    def supports_outturn_revision_analysis(self) -> bool:
        """Whether analyses and plots requiring outturn revisions are supported."""
        return self.outturn_vintages

    def run_dashboard(self, from_jupyter: bool = False, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Run the Shiny dashboard with the current data.

        Parameters
        ----------
        from_jupyter : bool, optional
            Whether to run the dashboard within a Jupyter notebook. Default is False.
        host : str, optional
            Host address for the dashboard server. Default is "127.0.0.1".
        port : int, optional
            Port number for the dashboard server. Default is 8000.
        """
        from forecast_evaluation.dashboard.create_app import dashboard_app

        app = dashboard_app(self)

        if from_jupyter:
            import threading

            import uvicorn
            from IPython.display import IFrame, display

            # Run server in a background thread
            def run_server():
                uvicorn.run(app, host=host, port=port, log_level="error")

            thread = threading.Thread(target=run_server, daemon=True)
            thread.start()

            # Display in iframe
            print(f"Dashboard running at http://{host}:{port}")
            display(IFrame(src=f"http://{host}:{port}", width=1000, height=600))

        else:
            app.run(host=host, port=port)

    def merge(self, other: "ForecastData", compute_levels: bool = True) -> None:
        """Merge another ForecastData instance into this one.

        Parameters
        ----------
        other : ForecastData
            Another ForecastData instance to merge with this one.
        compute_levels : bool, optional
            Whether to automatically transform non-levels forecasts from `other`
            to levels if outturns data is available.
            When True, forecasts in 'pop' and 'yoy' metrics will be converted to levels
            using the available outturns data.
            Useful if you add 'pop' and want to analyse 'yoy' forecasts and vice versa.
            If the transformation fails for specific groups (e.g., due to insufficient
            historical data), those groups will be skipped with a warning message.
            Default is True.

        Returns
        -------
        None
           The method modifies this instance in place.
        """

        if self._outturn_vintages != other._outturn_vintages:
            raise ValueError("Cannot merge ForecastData instances with different outturn_vintages settings.")

        density_forecasts = getattr(other, "_density_df", None)
        if density_forecasts is not None and not density_forecasts.empty and not hasattr(self, "_density_df"):
            warnings.warn(
                "Density forecasts in `other` cannot be stored by this ForecastData instance and were not merged. "
                "Merge into a DensityForecastData instance to retain them.",
                UserWarning,
                stacklevel=2,
            )

        if not other._raw_outturns.empty:
            if not self._raw_outturns.empty and self._outturns_by_vintage != other._outturns_by_vintage:
                raise ValueError(
                    "Cannot merge synthetic vintage snapshots with an unrevised series. Keep the layouts separate."
                )
            self._outturns_by_vintage = other._outturns_by_vintage
            self.add_outturns(other._raw_outturns)

        if not other._raw_forecasts.empty:
            self.add_forecasts(
                other._raw_forecasts, extra_ids=other._extra_ids, compute_levels=compute_levels, data_check=False
            )

    def add_benchmarks(
        self,
        models: list[str] | str = BENCHMARK_MODELS,
        variables: str | Iterable[str] | None = None,
        metric: Literal["levels", "diff", "pop", "yoy"] = "levels",
        frequency: Literal["Q", "M"] | Iterable[Literal["Q", "M"]] | None = None,
        forecast_periods: int = 13,
        *,
        max_lag: Literal[1, 2] = 2,
        estimation_start_date: Optional[pd.Timestamp] = None,
        show_progress: bool = False,
    ) -> None:
        """Add benchmark model forecasts to the ForecastData instance.

        Builds the requested benchmark models from the available outturn data and appends
        their forecasts to the instance via :meth:`add_forecasts`. The instance is modified
        in place.

        Parameters
        ----------
        models : list of str or str, optional
            Benchmark model(s) to add. Valid options are ``"AR"`` (autoregressive AR(p) model)
            and ``"random_walk"``. Default is both (``["AR", "random_walk"]``).
        variables : str, iterable of str, or None, optional
            Variable(s) to build benchmarks for. If None (default), benchmarks are built for
            all variables present in the outturns.
        metric : str, optional
            Metric to build the benchmarks for. Options: ``"levels"``, ``"diff"``, ``"pop"``,
            ``"yoy"``. Default is ``"levels"``.
        frequency : str, iterable of str, or None, optional
            Frequency (or frequencies) to build benchmarks for (``"Q"`` for quarterly, ``"M"``
            for monthly). If None (default), frequencies are inferred from the outturns.
        forecast_periods : int, optional
            Number of periods to forecast ahead. Default is 13.
        max_lag : int, optional
            Maximum number of lags (AR order) to consider when selecting the AR(p) model via
            BIC. Must be 1 or 2. Only applies to the ``"AR"`` model. Default is 2.
        estimation_start_date : pd.Timestamp, optional
            The date from which to start including data for AR(p) model estimation. If None
            (default), all available data is used. Only applies to the ``"AR"`` model.
        show_progress : bool, optional
            Whether to show progress bars while building the benchmarks. Default is False.

        Returns
        -------
        None
            The method modifies the ForecastData instance in place.

        Raises
        ------
        ValueError
            If any model in ``models`` is not a recognised benchmark model.
        """

        # validate models arg
        if isinstance(models, str):
            models = [models]

        if not all(model in BENCHMARK_MODELS for model in models):
            # which model is invalid
            invalid_models = [model for model in models if model not in BENCHMARK_MODELS]
            raise ValueError(
                f"Invalid model(s) specified in models argument."
                f"Valid options are {BENCHMARK_MODELS}. Got: {invalid_models}"
            )

        if "AR" in models:
            from forecast_evaluation.core.ar_p_model import add_ar_p_forecasts

            add_ar_p_forecasts(
                self,
                variable=variables,
                metric=metric,
                frequency=frequency,
                forecast_periods=forecast_periods,
                max_lag=max_lag,
                estimation_start_date=estimation_start_date,
                show_progress=show_progress,
            )

        if "random_walk" in models:
            from forecast_evaluation.core.random_walk_model import add_random_walk_forecasts

            add_random_walk_forecasts(
                self,
                variable=variables,
                metric=metric,
                frequency=frequency,
                forecast_periods=forecast_periods,
                show_progress=show_progress,
            )

    def summary(self) -> None:
        """Print a summary of the forecast and outturns datasets.

        For each dataset, displays:
        - Number of variables
        - List of variables with their properties
        - For each variable: frequency, date range, and first vintage date
        """
        print("\n" + "=" * 80)
        print("DATA SUMMARY")
        print("=" * 80)

        if not self._outturns.empty:
            self._print_outturn_summary()
        else:
            print("\n[OUTTURNS] No data loaded")

        self._print_forecast_sections()

        print("=" * 80 + "\n")

    def _print_forecast_sections(self):
        """Print the forecast part of the summary."""
        if not self._forecasts.empty:
            self._print_forecast_summary()
        else:
            print("\n[FORECASTS] No data loaded")

    def _print_variable_table(self, df, show_horizon=False, group_label=None, show_metric=False):
        """Print a table of variables with date/vintage/horizon info.

        With ``show_metric`` there is one row per (variable, metric) and a Metric column.
        """
        if group_label:
            print(f"\n  {group_label}")

        variables = sorted(df["variable"].unique())
        max_var_len = max(len(var) for var in variables) if variables else 0
        var_col_width = max(max_var_len, 8)

        if show_metric:
            pairs = sorted(df[["variable", "metric"]].drop_duplicates().itertuples(index=False, name=None))
            entries = [(var, metric, df[(df["variable"] == var) & (df["metric"] == metric)]) for var, metric in pairs]
            metric_col_width = max([len("Metric"), *(len(str(metric)) for _, metric, _ in entries)])
        else:
            entries = [(var, None, df[df["variable"] == var]) for var in variables]

        # Build header
        header_parts = [f"  {'Variable':<{var_col_width}}"]
        if show_metric:
            header_parts.append(f"{'Metric':<{metric_col_width}}")
        header_parts += ["Freq", f"{'Date':<24}", f"{'Vintage':<24}"]
        if show_horizon:
            header_parts.append(f"{'Horizon':<8}")

        header = " | ".join(header_parts)
        separator = "  " + "-" * (len(header) - 2)

        print(header)
        print(separator)

        # Print rows for each variable
        for var, metric, var_data in entries:
            frequency = var_data["frequency"].iloc[0]
            date_range = (
                f"{var_data['date'].min().strftime('%Y-%m-%d')} to {var_data['date'].max().strftime('%Y-%m-%d')}"
            )
            vintage_range = f"{var_data['vintage_date'].min().strftime('%Y-%m-%d')} "
            vintage_range += f"to {var_data['vintage_date'].max().strftime('%Y-%m-%d')}"

            row_parts = [f"  {var:<{var_col_width}}"]
            if show_metric:
                row_parts.append(f"{metric!s:<{metric_col_width}}")
            row_parts += [f"{frequency:4}", f"{date_range:<24}", f"{vintage_range:<24}"]
            if show_horizon:
                horizon_range = f"{var_data['forecast_horizon'].min()} to {var_data['forecast_horizon'].max()}"
                row_parts.append(f"{horizon_range:<8}")

            print(" | ".join(row_parts))

        print(separator)

    def _print_outturn_summary(self):
        """Print summary statistics for outturns data."""
        print("\n[OUTTURNS]")
        df = self._outturns

        variables = sorted(df["variable"].unique())
        print(f"  Number of variables: {len(variables)}")
        print(f"  Variables: {', '.join(variables)}\n")

        self._print_variable_table(df)

    def _print_forecast_summary(
        self, df=None, title="FORECASTS", *, show_metric=False, dropna=True, group_footer: Optional[Callable] = None
    ):
        """Print summary statistics for forecasts data (``df`` defaults to the filtered point forecasts).

        ``group_footer`` is called with each group's rows after its table is printed.
        """
        print(f"\n[{title}]")
        df = self._forecasts if df is None else df

        variables = sorted(df["variable"].unique())
        print(f"  Number of variables: {len(variables)}")
        print(f"  Variables: {', '.join(variables)}\n")

        sources = sorted(df["source"].unique())
        print(f"  Number of sources: {len(sources)}")
        print(f"  Sources: {', '.join(sources)}")

        # Identify extra ID columns
        extra_id_cols = []
        if self._id_columns:
            extra_id_cols = [
                col
                for col in self._id_columns
                if col not in ["date", "vintage_date", "variable", "frequency", "forecast_horizon", "value", "source"]
            ]

        if extra_id_cols:
            for col in extra_id_cols:
                vals = sorted(df[col].astype(object).map(str).unique())
                print(f"  {col}: {', '.join(vals)}")

        # One table per unique (source, extra_id_cols) combination
        group_cols = ["source"] + extra_id_cols
        for group_key, group_data in df.groupby(group_cols, observed=True, dropna=dropna):
            keys = (group_key,) if not isinstance(group_key, tuple) else group_key
            source = keys[0]
            id_values = keys[1:]

            # Print group header
            group_label = source
            if extra_id_cols:
                id_label = "  ".join(f"{col}: {val}" for col, val in zip(extra_id_cols, id_values))
                group_label = f"{source}  [{id_label}]"

            self._print_variable_table(group_data, show_horizon=True, group_label=group_label, show_metric=show_metric)
            if group_footer is not None:
                group_footer(group_data)


def _format_schema_errors(exc: "pa.errors.SchemaErrors", max_examples: int = 5) -> str:
    """Render a pandera SchemaErrors as a short, user-readable message.

    Groups failures by (column, check) so the user sees one bullet per problem
    rather than the raw pandera dump.
    """
    lines = ["Validation failed for the input data:"]

    # Collect (column, check) failures from each underlying SchemaError so we can
    # render a custom message per reason_code. The top-level exc.failure_cases
    # frame loses the reason_code distinction we need here.
    rendered_columns: set[tuple[str, str]] = set()
    coercion_failures: set[str] = set()

    for err in exc.schema_errors:
        reason = getattr(err.reason_code, "name", str(err.reason_code))
        column = err.column_name or getattr(err.schema, "name", None) or "?"
        check_name = str(err.check) if err.check is not None else ""
        key = (column, f"{reason}:{check_name}")
        if key in rendered_columns:
            continue
        rendered_columns.add(key)

        failure_cases = err.failure_cases
        n_failures = len(failure_cases)

        if reason == "DATATYPE_COERCION":
            coercion_failures.add(column)
            dtype = check_name.replace("coerce_dtype(", "").rstrip(")").strip("'")
            examples = _format_examples(failure_cases, max_examples)
            lines.append(f"  - column '{column}': {n_failures} value(s) could not be converted to {dtype}")
            if examples:
                lines.append(f"      examples: {examples}")

        elif reason == "WRONG_DATATYPE":
            # If we already reported a coercion failure for this column, the dtype
            # mismatch is just a consequence — skip it to keep the message short.
            if column in coercion_failures:
                continue
            lines.append(f"  - column '{column}': has wrong dtype ({check_name})")

        elif reason == "SERIES_CONTAINS_NULLS":
            lines.append(f"  - column '{column}': {n_failures} row(s) are null but the column is required")
            example_rows = _format_row_indices(failure_cases, max_examples)
            if example_rows:
                lines.append(f"      example row(s): {example_rows}")

        elif reason == "DATAFRAME_CHECK":
            label = check_name.replace("<Check ", "").rstrip(">")
            examples = _format_examples(failure_cases, max_examples)
            lines.append(f"  - column '{column}': {n_failures} row(s) failed check \"{label}\"")
            if examples:
                lines.append(f"      examples: {examples}")

        else:
            # Unknown reason code — fall back to a compact one-liner.
            lines.append(f"  - column '{column}': {reason} ({check_name})")

    lines.append("")
    lines.append("Please fix the rows above and try again.")
    return "\n".join(lines)


def _format_examples(failure_cases: pd.DataFrame, max_examples: int) -> str:
    """Format up to max_examples failing values with their row indices."""
    if "failure_case" not in failure_cases.columns:
        return ""
    head = failure_cases.head(max_examples)
    parts = []
    for _, row in head.iterrows():
        value = row["failure_case"]
        idx = row.get("index") if "index" in head.columns else None
        value_repr = repr(value) if isinstance(value, str) else str(value)
        if idx is not None and pd.notna(idx):
            parts.append(f"{value_repr} (row {idx})")
        else:
            parts.append(value_repr)
    suffix = f", ... and {len(failure_cases) - max_examples} more" if len(failure_cases) > max_examples else ""
    return ", ".join(parts) + suffix


def _format_row_indices(failure_cases: pd.DataFrame, max_examples: int) -> str:
    """Format up to max_examples failing row indices."""
    if "index" not in failure_cases.columns:
        return ""
    indices = failure_cases["index"].dropna().head(max_examples).tolist()
    if not indices:
        return ""
    suffix = f", ... and {len(failure_cases) - max_examples} more" if len(failure_cases) > max_examples else ""
    return ", ".join(str(int(i)) for i in indices) + suffix


def _validate_records(
    df: pd.DataFrame,
    forecast=False,
    optional_columns: Optional[list[str]] = None,
    nullable_vintage: bool = False,
    density_data: bool = False,
) -> pd.DataFrame:
    """Validate a DataFrame of forecast records using the Pandera ForecastSchema.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing forecast records to validate.
    forecast : bool, optional
        Whether the data is forecast data (True) or outturn data (False). Default is False.
    optional_columns : list of str, optional
        List of optional labelling columns to include in the schema validation. Default is None.
    nullable_vintage : bool, optional
        Whether to allow nullable vintage_date values. Default is False.
    density_data : bool, optional
        Whether the records are density forecasts and require finite values. Default is False.

    Returns
    -------
    pd.DataFrame
        DataFrame with validated and coerced records.
    """

    # Check for missing columns
    required_columns = FORECAST_REQUIRED_COLUMNS if forecast else OUTTURN_REQUIRED_COLUMNS
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        error_col = f"Attempting to add data but the following columns are missing: {sorted(missing_columns)}"

        if forecast and "forecast_horizon" in missing_columns:
            error_col += (
                " The 'forecast_horizon' column represents forecast_target_date - last_target_used_for_estimation - 1."
            )
        raise ValueError(error_col)

    schema = create_data_schema(
        forecast,
        optional_columns,
        nullable_vintage=nullable_vintage,
        density_data=density_data,
    )
    try:
        validated_df = schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        raise ValueError(_format_schema_errors(exc)) from None

    # make sure that the dates are end-of-period dates according to frequency
    if not validated_df.empty:
        dates = validated_df["date"]
        for freq in validated_df["frequency"].unique():
            mask = validated_df["frequency"] == freq
            validated_df.loc[mask, "date"] = dates[mask].dt.to_period(freq).dt.end_time.dt.normalize()

    # make sure not to have hours attached to dates and consistent datetime64[ns] dtype
    validated_df["date"] = pd.to_datetime(validated_df["date"]).dt.normalize()
    validated_df["vintage_date"] = validated_df["vintage_date"].dt.normalize()

    # remove fully duplicated rows (same values and metadata)
    validated_df = validated_df.drop_duplicates().reset_index(drop=True)

    # check that there is only one record per unique combination of metadata
    metadata_cols = [col for col in validated_df.columns if col != "value"]

    if validated_df.duplicated(subset=metadata_cols).any():
        duplicate_rows = validated_df[validated_df.duplicated(subset=metadata_cols, keep=False)]
        raise ValueError(f"Duplicate records found with different values. Here are the duplicates:\n{duplicate_rows}")

    return validated_df


def _exclude_existing_rows(new_df: pd.DataFrame, existing_df: pd.DataFrame, id_cols: list[str]) -> pd.DataFrame:
    """Return only rows from new_df whose id_cols key is not already present in existing_df.

    Uses a left-anti merge (hash join), O(n_new + n_existing), so the cost scales with
    the size of the batch being added rather than the full accumulated DataFrame.

    Parameters
    ----------
    new_df : pd.DataFrame
        Candidate rows to add.
    existing_df : pd.DataFrame
        Already-stored rows to check against.
    id_cols : list of str
        Columns that together form the unique key (all columns except value columns).

    Returns
    -------
    pd.DataFrame
        Subset of new_df containing only rows not already in existing_df.
    """
    if existing_df.empty or new_df.empty:
        return new_df
    # Only match on columns present in both DataFrames.
    # If new_df has extra id columns that existing_df doesn't have yet (e.g. a
    # newly introduced label column), no existing row could match on that key,
    # so those rows are definitively new. Using the intersection is safe because
    # unique_id (always present in both) already encodes all label columns.
    common_cols = [c for c in id_cols if c in existing_df.columns]
    if not common_cols:
        return new_df
    existing_keys = existing_df[common_cols].drop_duplicates()
    merged = new_df[common_cols].merge(existing_keys, on=common_cols, how="left", indicator=True)
    mask = (merged["_merge"] == "left_only").to_numpy()
    return new_df.loc[mask].reset_index(drop=True)


def _check_duplicates(new_df: pd.DataFrame, old_df: pd.DataFrame) -> pd.DataFrame:
    """Check for duplicate records and return de-duplicated new data.

    Parameters
    ----------
    new_df : pd.DataFrame
        New forecast data to check for duplicates.
    old_df : pd.DataFrame
        Existing forecast data to compare against.

    Returns
    -------
    pd.DataFrame
        Subset of ``new_df`` with duplicates (rows already present in ``old_df``) removed.

    Raises
    ------
    ValueError
        If duplicate records are found with different values.
    """

    # Define metadata columns (all except value)
    metadata_cols = [col for col in new_df.columns if col != "value"]

    # check for duplicates
    filtered_old_df = old_df[
        old_df[metadata_cols].apply(tuple, axis=1).isin(new_df[metadata_cols].apply(tuple, axis=1))
    ].copy()
    filtered_new_df = new_df[
        new_df[metadata_cols].apply(tuple, axis=1).isin(old_df[metadata_cols].apply(tuple, axis=1))
    ].copy()

    # order them both
    filtered_old_df = filtered_old_df.sort_values(by=metadata_cols)
    filtered_new_df = filtered_new_df.sort_values(by=metadata_cols)

    if not filtered_new_df.empty:
        diff = filtered_old_df["value"].values - filtered_new_df["value"].values

        if np.mean(np.abs(diff / np.std(filtered_old_df["value"].values))) > 1e-3:
            raise ValueError(
                f"Duplicate records found with different values. "
                f"Here are the duplicates from the existing data:\n{filtered_old_df}\n"
                f"And here are the corresponding records from the new data:\n{filtered_new_df}"
            )

        warnings.warn(
            f"Removed {len(filtered_old_df)} duplicate records with identical values.",
            UserWarning,
            stacklevel=3,
        )
        filtered_new_df_unique = new_df[~new_df.index.isin(filtered_new_df.index)]
    else:
        filtered_new_df_unique = new_df

    return filtered_new_df_unique


def _fix_extra_columns(df: pd.DataFrame, optional_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    # Shiny requires id columns to have only letters, numbers, and underscores
    # we construct the id using the column names so we need to sanitise them here

    sanitized_optional_columns = []
    rename_dict = {}
    for col in optional_columns:
        sanitized = re.sub(r"[^a-zA-Z0-9_]", "_", col)
        sanitized_optional_columns.append(sanitized)
        if sanitized != col:
            rename_dict[col] = sanitized
    if rename_dict:
        df = df.rename(columns=rename_dict)
    optional_columns = sanitized_optional_columns

    return df, optional_columns


def _check_forecast_data(forecasts_df: pd.DataFrame, outturns_df: pd.DataFrame) -> None:
    """Sanity-check forecasts against outturns. Warns on likely scale/metric errors.

    For each (source, variable, metric, frequency) group:

        - **Horizon-zero published-target check**: if ``forecast_horizon == 0`` rows match an outturn
            released on or before the forecast vintage at the target date, warns that the target was already
            published at the forecast vintage. A negative ``target_minus_vintage`` alone is not flagged
            because it can be a legitimate backcast caused by a publication lag.
        - **Vintage-distance -1 check** (primary): if ``target_minus_vintage == -1`` rows exist,
      compares each forecast value to the outturn **from the same vintage** at the
      same date. Warns if the mean absolute deviation exceeds 0.5 standard deviations
      of the outturn series.
    - **IQR ratio check** (fallback): over all (date, vintage_date) pairs that overlap
      between forecasts and outturns, warns if the forecast IQR differs from the
      outturn IQR by more than 5x in either direction.

    Publication checks use outturn releases available on or before each forecast vintage;
    deviation and IQR checks use exact same-vintage pairs so data revisions do not cause
    false positives.
    Issues are reported as UserWarnings, never errors.
    """
    _Y, _R = "\033[93m", "\033[0m"
    _TIP = (
        " Possible causes: wrong 'metric' column, incorrect scaling "
        "(e.g. pct*100 instead of pct), or non-real-time vintages."
    )

    if forecasts_df.empty or outturns_df.empty:
        return

    # Pair every forecast row with the outturn from the same vintage, variable,
    # metric, frequency and date.  This is the real-time outturn the forecaster
    # would have seen.
    join_keys = ["variable", "metric", "frequency", "date", "vintage_date"]
    outturns_keyed = outturns_df[join_keys + ["value"]].rename(columns={"value": "outturn_value"})
    paired_all = forecasts_df.merge(outturns_keyed, on=join_keys, how="inner")

    # Pre-compute per-(variable,metric,frequency) outturn std from all available
    # outturn data (used to normalise the vintage-distance -1 deviation).
    outturn_std_map = outturns_df.groupby(["variable", "metric", "frequency"])["value"].std().rename("outturn_std")

    # Identify horizon-zero forecasts whose targets had been released by the
    # forecast vintage. The release need not happen on the forecast date.
    horizon_zero_forecasts = forecasts_df[forecasts_df["forecast_horizon"] == 0]
    published_horizon_zero = horizon_zero_forecasts.merge(
        outturns_df[["variable", "metric", "frequency", "date", "vintage_date"]].drop_duplicates(),
        on=["variable", "metric", "frequency", "date"],
        how="inner",
        suffixes=("_forecast", "_outturn"),
    )
    published_horizon_zero = published_horizon_zero[
        published_horizon_zero["vintage_date_outturn"] <= published_horizon_zero["vintage_date_forecast"]
    ]

    group_keys = ["source", "variable", "metric", "frequency"]

    for keys, _group in forecasts_df.groupby(group_keys, sort=False):
        source, variable, metric, frequency = keys
        label = f"source='{source}', variable='{variable}', metric='{metric}', frequency='{frequency}'"

        paired = paired_all[
            (paired_all["source"] == source)
            & (paired_all["variable"] == variable)
            & (paired_all["metric"] == metric)
            & (paired_all["frequency"] == frequency)
        ]

        # Check 1: a horizon-zero target already published by the forecast vintage
        # can indicate a mistaken information horizon. A negative
        # target_minus_vintage alone can be a legitimate publication lag.
        horizon_zero_published = published_horizon_zero[
            (published_horizon_zero["source"] == source)
            & (published_horizon_zero["variable"] == variable)
            & (published_horizon_zero["metric"] == metric)
            & (published_horizon_zero["frequency"] == frequency)
        ]
        if not horizon_zero_published.empty:
            warnings.warn(
                f"{_Y}[Data check] {label}: Some of these forecasts cover values already published "
                "at the time of the forecast; if backcasting is intentional, ignore this warning; "
                f"otherwise double-check your forecast_horizon column.{_R}",
                UserWarning,
                stacklevel=2,
            )

        if paired.empty:
            continue

        vintage_distance_minus1 = paired[paired["target_minus_vintage"] == -1]
        if not vintage_distance_minus1.empty:
            if len(vintage_distance_minus1) >= 2:
                outturn_std = outturn_std_map.get((variable, metric, frequency), 0)
                if outturn_std > 0:
                    mean_abs_dev = (
                        (vintage_distance_minus1["value"] - vintage_distance_minus1["outturn_value"]).abs().mean()
                    )
                    if mean_abs_dev > 0.5 * outturn_std:
                        warnings.warn(
                            f"{_Y}[Data check] {label}: target_minus_vintage=-1 forecasts deviate from "
                            f"same-vintage outturns by {mean_abs_dev / outturn_std:.2f} std "
                            f"deviations.{_TIP}{_R}",
                            UserWarning,
                        )
            continue

        # Check 2 (fallback): IQR ratio — same-vintage paired values
        if len(paired) < 3:
            continue

        outturn_iqr = paired["outturn_value"].quantile(0.75) - paired["outturn_value"].quantile(0.25)
        forecast_iqr = paired["value"].quantile(0.75) - paired["value"].quantile(0.25)
        if outturn_iqr > 0 and forecast_iqr > 0:
            spread_ratio = max(forecast_iqr / outturn_iqr, outturn_iqr / forecast_iqr)
            if spread_ratio > 5:
                warnings.warn(
                    f"{_Y}[Data check] {label}: forecast/outturn IQR ratio is {spread_ratio:.1f}x.{_TIP}{_R}",
                    UserWarning,
                )


def _check_missing_outturns(forecasts_df: pd.DataFrame, outturns_df: pd.DataFrame) -> None:
    """Check if all unique combinations of variable and frequency from forecasts
    have corresponding outturns.

    Parameters
    ----------
    forecasts_df : pd.DataFrame
        Forecast data to check.
    outturns_df : pd.DataFrame
        Outturn data to compare against.

    Raises
    ------
    ValueError
        If no outturns data is available at all.

    Warnings
    --------
    UserWarning
        If forecast combinations are found that have no corresponding outturns.
    """
    # Return early if outturns dataframe is empty
    if outturns_df.empty:
        raise ValueError(
            "No outturns data available. All forecasts will have no corresponding outturns.", UserWarning, stacklevel=3
        )

    # Get unique combinations from forecasts
    forecast_combinations = forecasts_df[["variable", "frequency"]].drop_duplicates()

    # Get unique combinations from outturns
    outturn_combinations = outturns_df[["variable", "frequency"]].drop_duplicates()

    # Find forecasts without matching outturns using merge with indicator
    merged = forecast_combinations.merge(outturn_combinations, on=["variable", "frequency"], how="left", indicator=True)

    # Filter for combinations that only exist in forecasts (no outturns)
    missing_outturns = merged[merged["_merge"] == "left_only"][["variable", "frequency"]]

    if not missing_outturns.empty:
        warning_message = (
            f"Warning: {len(missing_outturns)} forecast combination(s) have no corresponding outturns:\n"
            f"{missing_outturns.to_string(index=False)}"
        )
        warnings.warn(warning_message, UserWarning, stacklevel=3)


# Example usage:
if __name__ == "__main__":
    import forecast_evaluation as fe

    # launch dashboard
    forecast_data = fe.ForecastData(load_fer=True)
    forecast_data.summary()

    forecast_data.run_dashboard()
