import copy
import re
import warnings
from collections import defaultdict
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from typing import Any, Callable, Literal, Optional, Union

import numpy as np
import pandas as pd

from forecast_evaluation._diagnostics import diagnostic_formatter
from forecast_evaluation.data.ForecastData import BENCHMARK_MODELS, ForecastData, _fix_extra_columns, _validate_records
from forecast_evaluation.data.schema import FORECAST_REQUIRED_COLUMNS, OUTTURN_REQUIRED_COLUMNS
from forecast_evaluation.utils import ensure_consistent_date_range, filter_k

_RESERVED_SIMULATION_IDS = {
    "date",
    "vintage_date",
    "variable",
    "frequency",
    "value",
    "source",
    "horizon",
    "forecast_horizon",
    "metric",
    "unique_id",
    "target_minus_vintage",
    "vintage_date_forecast",
    "vintage_date_outturn",
    "value_forecast",
    "value_outturn",
    "k",
    "latest_vintage",
    "forecast_error",
}
_RESULT_DIMENSIONS = ["unique_id", "variable", "metric", "frequency", "horizon"]
_RESULT_CONTRACTS = {
    "compute_accuracy_statistics": {
        "statistics": ["mse", "mean_abs_error", "rmedse"],
        "metadata": {
            "rmse": "float64",
            "n_observations": "int64",
            "start_date": "datetime64[ns]",
            "end_date": "datetime64[ns]",
        },
    },
    "simulation_bias": {"statistics": ["bias_estimate"], "metadata": {"n_observations": "int64"}},
    "bias_analysis": {
        "statistics": ["bias_estimate"],
        "metadata": {
            "std_error": "float64",
            "t_statistic": "float64",
            "p_value": "float64",
            "bias_conclusion": "object",
            "n_observations": "float64",
            "hac_maxlags": "int64",
            "ci_lower": "float64",
            "ci_upper": "float64",
        },
    },
}
_UNSET = object()


@dataclass(frozen=True)
class SimulationResult:
    """A Monte Carlo summary and the individual draw estimates used to calculate it."""

    summary: pd.DataFrame
    by_draw: pd.DataFrame


@dataclass(frozen=True)
class _AggregationContract:
    name: str
    dimensions: list[str]
    statistics: list[str]
    metadata: list[str]

    @property
    def dates(self) -> list[str]:
        return [col for col in ("start_date", "end_date") if col in self.metadata]

    def summary_schema(self, frame: pd.DataFrame, group_columns: list[str]) -> dict:
        schema = dict.fromkeys(("n_paths", "n_draws", "n_paths_expected", "n_draws_expected"), "int64")
        if self.name == "compute_accuracy_statistics":
            schema["rmse"] = "float64"
        for statistic in self.statistics:
            for suffix in ("mean", "se", "sd", "p05", "median", "p95"):
                schema[f"{statistic}_{suffix}"] = "float64"
            for suffix in ("n", "n_missing"):
                schema[f"{statistic}_{suffix}"] = "int64"
        if "n_observations" in self.metadata:
            schema.update({f"n_observations_{suffix}": "float64" for suffix in ("total", "min", "max")})
        schema.update(dict.fromkeys(self.dates, "datetime64[ns]"))
        collisions = sorted(set(group_columns) & schema.keys())
        if collisions:
            raise ValueError(f"Grouping columns conflict with generated summary columns: {collisions}.")
        group_schema = {column: frame[column].dtype for column in group_columns}
        if self.name != "explicit":
            group_schema.update({column: "int64" if column == "horizon" else "object" for column in self.dimensions})
        return {**group_schema, **schema}


def _summarise_estimate(series: pd.Series, expected: int, independent_draws: bool) -> dict:
    values = series.dropna().to_numpy(dtype=float)
    count = len(values)
    deviation = np.std(values, ddof=1) if count > 1 else np.nan
    p05, median, p95 = np.percentile(values, [5, 50, 95]) if count else (np.nan, np.nan, np.nan)
    return {
        f"{series.name}_mean": np.mean(values) if count else np.nan,
        f"{series.name}_se": deviation / np.sqrt(count) if independent_draws and count > 1 else np.nan,
        f"{series.name}_sd": deviation,
        f"{series.name}_p05": p05,
        f"{series.name}_median": median,
        f"{series.name}_p95": p95,
        f"{series.name}_n": count,
        f"{series.name}_n_missing": expected - count,
    }


def reject_simulation_input(
    data: object, guidance: str = "Use sim.evaluate(...) for supported per-path statistics."
) -> None:
    """Keep single-series functions from treating simulation paths as observations."""
    if isinstance(data, pd.DataFrame):
        ids = data.attrs.get("simulation_ids")
        if ids is None:
            if "draw" not in data:
                return
            # On an untagged table, a draw may instead be part of an ordinary model ID.
            ids = [col for col in ("draw", "scenario") if col in data]
            model = "unique_id" if "unique_id" in data else "source"
            if model in data and not data[[model, *ids]].drop_duplicates().duplicated(model).any():
                return
        elif "evaluation" not in data.attrs and "across" not in data.attrs:
            raise ValueError(f"This function does not accept a combined SimulationData table. {guidance}")
        # A result selected for one path (or one summarised scenario) is not pooled.
        if all(col in data and data[col].nunique(dropna=False) <= 1 for col in ids):
            return
    elif not isinstance(data, (SimulationData, SimulationResult)):
        return
    raise ValueError(f"This function does not accept combined simulation data (SimulationData). {guidance}")


def _draw_bias(panel: ForecastData, *, source, variable, k: int, same_date_range: bool) -> pd.DataFrame:
    sample = filter_k(panel.df.assign(horizon=panel.df["target_minus_vintage"].astype(int)), k)
    if source is not None:
        sample = sample[sample["unique_id"].isin([source] if isinstance(source, str) else source)]
    if same_date_range and sample["unique_id"].nunique() > 1:
        sample = ensure_consistent_date_range(sample)
    if variable is not None:
        sample = sample[sample["variable"].isin([variable] if isinstance(variable, str) else variable)]
    dimensions = _RESULT_DIMENSIONS + (panel.id_columns or ["source"])
    return (
        sample.groupby(dimensions, sort=False, dropna=False)["forecast_error"]
        .agg(bias_estimate="mean", n_observations="count")
        .reset_index()
    )


def _observation_columns(data: ForecastData, kind: str) -> list[str]:
    columns = ["variable", "frequency", "metric", "date"]
    if kind == "evaluation":
        columns.extend(["vintage_date_forecast", "vintage_date_outturn"])
    else:
        columns.append("vintage_date")
    if kind != "outturn":
        columns.extend(["forecast_horizon", *(data.id_columns or ["source"])])
    return columns


def _split_variables(variables: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Split each distinct internal variable once, not once per observation."""
    names = pd.Series(variables.unique(), dtype=str)
    parts = names.str.rsplit("@", n=1)
    return variables.map(dict(zip(names, parts.str[0]))), variables.map(dict(zip(names, parts.str[1].astype(int))))


class _StackedForecastData(ForecastData):
    """Keep source matching and custom callbacks path-local, including filters invoked by analyses."""

    def _new_forecast_rows(self, records: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
        keys = records.columns.drop("value").tolist()
        matched = records.merge(stored[[*keys, "value"]], on=keys, how="left", suffixes=("", "_stored"), indicator=True)
        existing = matched["_merge"].eq("both")
        conflicts = matched.loc[existing & matched["value"].ne(matched["value_stored"])]
        if not conflicts.empty:
            raise ValueError(f"Duplicate forecast records with different values:\n{conflicts}")
        return matched.loc[~existing, records.columns].reset_index(drop=True)

    def _add_validated_forecasts(self, df: pd.DataFrame, *, compute_levels: bool, data_check: bool) -> None:
        if not df.empty:
            super()._add_validated_forecasts(df, compute_levels=compute_levels, data_check=data_check)

    def _store_forecasts(self, df: pd.DataFrame, *, compute_levels: bool) -> None:
        origins = ["variable", "frequency", "unique_id", "vintage_date"]
        stored = self._raw_forecasts
        if (
            stored.empty
            or not pd.MultiIndex.from_frame(df[origins]).isin(pd.MultiIndex.from_frame(stored[origins])).any()
        ):
            super()._store_forecasts(df, compute_levels=compute_levels)
            return

        # A new target can change growth rates for targets already stored at the same origin.
        self._append_raw_forecasts(df, compute_levels)
        self.clear_filter()

    def _apply_filter_with_standardized_columns(self, df, rename_cols, *, skipped=None, **criteria):
        apply_filter = super()._apply_filter_with_standardized_columns
        if df.empty or (criteria.get("sources") is None and criteria.get("custom_filter") is None):
            return apply_filter(df, rename_cols, skipped=skipped, **criteria)

        _, codes = _split_variables(df["variable"])
        selected, skipped_by_path = [], []
        for _, path in df.groupby(codes, sort=False):
            missing = {}
            selected.append(apply_filter(path, rename_cols, skipped=missing, **criteria))
            skipped_by_path.append(missing)
        if skipped is not None and all(skipped_by_path):
            skipped.update(skipped_by_path[0])
        return pd.concat(selected, ignore_index=True)


@contextmanager
def _path_diagnostics(paths: pd.MultiIndex, *tables: pd.DataFrame):
    """Show the user's path identifiers rather than internal codes in core diagnostics."""

    @lru_cache(maxsize=1)
    def label_pattern():
        names = {name.rsplit("@", 1)[0] for frame in tables if not frame.empty for name in frame["variable"].unique()}
        return re.compile(
            r"(?<!\w)(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")@(\d+)\b"
        )

    def translate(message: str) -> str:
        if "@" not in message:
            return message

        def path_label(match):
            code = int(match[2])
            if code >= len(paths):
                return match[0]
            path = dict(zip(paths.names, paths[code]))
            path["draw"] = int(path["draw"])
            return f"{match[1]} {path}"

        return label_pattern().sub(path_label, message)

    messages = []
    token = diagnostic_formatter.set(translate)
    try:
        with warnings.catch_warnings(record=True) as messages:
            yield
    except (ValueError, RuntimeError, Warning) as error:
        message = translate(str(error))
        if message == str(error):
            raise
        raise type(error)(message) from None
    finally:
        diagnostic_formatter.reset(token)
        for warning in messages:
            warnings.warn(translate(str(warning.message)), warning.category, stacklevel=3)


class SimulationData:
    """Load realised paths once and append simulated forecasts in batches of any size."""

    def __init__(
        self,
        outturns_data: Optional[pd.DataFrame] = None,
        forecasts_data: Optional[pd.DataFrame] = None,
        *,
        simulation_ids: Sequence[str] = ("draw", "scenario"),
        extra_ids: Optional[list[str]] = None,
        metric: Literal["levels", "pop", "yoy"] = "levels",
        compute_levels: bool = True,
        data_check: bool = True,
        outturn_vintages: bool = False,
        default_k: Optional[int] = None,
        first_forecast_horizon: Optional[Union[int, dict[str, int]]] = None,
    ):
        self._simulation_ids = self._validate_simulation_ids(simulation_ids)
        self._paths = pd.MultiIndex.from_arrays(
            [pd.Series(dtype="int64" if col == "draw" else "object") for col in self._simulation_ids],
            names=self._simulation_ids,
        )
        self._outturns_loaded = False
        self._filters: list[dict] = []
        if outturn_vintages:
            raise ValueError("Simulation outturns have one value per date; use ForecastData for revised outturns.")
        self._data = _StackedForecastData(
            outturn_vintages=False, default_k=default_k, first_forecast_horizon=first_forecast_horizon
        )
        self._unfiltered = self._data
        self._compute_levels = compute_levels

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

    @staticmethod
    def _validate_simulation_ids(simulation_ids: Sequence[str]) -> list[str]:
        if isinstance(simulation_ids, str) or not isinstance(simulation_ids, Sequence):
            raise ValueError("simulation_ids must be a non-empty sequence of unique strings.")
        ids = list(simulation_ids)
        if not ids:
            raise ValueError("simulation_ids must be a non-empty sequence of unique strings.")
        if any(not isinstance(identifier, str) or not identifier for identifier in ids):
            raise ValueError("simulation_ids must contain only non-empty strings.")
        if len(ids) != len(set(ids)):
            raise ValueError("simulation_ids must contain unique names.")
        if "draw" not in ids:
            raise ValueError("simulation_ids must include 'draw'.")
        reserved = sorted(set(ids) & _RESERVED_SIMULATION_IDS)
        if reserved:
            raise ValueError(f"Simulation identifiers cannot use reserved column names: {reserved}.")
        return ids

    @property
    def default_k(self) -> int:
        """Outturn revision used by all paths unless an analysis supplies its own ``k``."""
        return self._data.default_k

    @default_k.setter
    def default_k(self, value: int) -> None:
        self._data.default_k = value
        self._unfiltered.default_k = value

    @property
    def simulation_ids(self) -> list[str]:
        """Return the configured simulation identifiers."""
        return self._simulation_ids.copy()

    @property
    def id_columns(self) -> Optional[list[str]]:
        """Return the forecast identity columns shared by all paths."""
        return None if self._data.id_columns is None else self._data.id_columns.copy()

    @property
    def outturn_vintages(self) -> bool:
        """Simulated outturns have no revisions."""
        return False

    @property
    def outturn_required_columns(self) -> list[str]:
        """Return the columns required on each simulated outturn."""
        columns = [c for c in OUTTURN_REQUIRED_COLUMNS if c != "vintage_date"]
        return self.simulation_ids + columns

    @property
    def forecast_required_columns(self) -> list[str]:
        """Return the columns required on each simulated forecast."""
        columns = [c for c in FORECAST_REQUIRED_COLUMNS if c != "vintage_date"]
        return self.simulation_ids + columns + self._data._extra_ids

    def _normalise_frame(self, df: pd.DataFrame, *, forecast: bool) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Simulation data must be supplied as a pandas DataFrame.")
        if not forecast and "vintage_date" in df:
            raise ValueError("Do not supply vintage_date for simulation outturns; it is set to the observation date.")
        missing = [identifier for identifier in self._simulation_ids if identifier not in df.columns]
        if missing:
            raise ValueError(f"Simulation data is missing required identifier columns: {missing}.")
        if forecast and "forecast_horizon" not in df:
            raise ValueError("Simulation forecasts require 'forecast_horizon'.")

        result = df.copy()
        result["draw"] = self._normalise_draws(result["draw"])
        for identifier in self._simulation_ids:
            if identifier == "draw":
                continue
            values = result[identifier]
            if values.isna().any():
                raise ValueError(f"Simulation identifier '{identifier}' cannot contain null values.")
            values = values.astype(str)
            if values.str.strip().eq("").any():
                raise ValueError(f"Simulation identifier '{identifier}' cannot contain empty values.")
            result[identifier] = values

        return result

    @staticmethod
    def _validate_batch(frame, *, forecast, metric="levels", extra_ids=()) -> pd.DataFrame:
        """Validate encoded records so the forecast schema never coerces path identifiers."""
        frame = frame.copy()
        frame["metric"] = frame["metric"].fillna(metric) if "metric" in frame else metric
        if "vintage_date" not in frame:
            frame["vintage_date"] = pd.NaT
        validated = _validate_records(
            frame,
            forecast=forecast,
            optional_columns=["metric", *extra_ids],
            nullable_vintage=True,
        )
        if not forecast:
            validated["vintage_date"] = validated["date"]
        return validated

    @staticmethod
    def _fill_forecast_vintages(forecasts: pd.DataFrame, panel: ForecastData, extra_ids: list[str]) -> None:
        missing = forecasts["vintage_date"].isna()
        identity = ["variable", "frequency", "source", *extra_ids, "metric", "date"]
        targets = forecasts.loc[missing, identity]
        if (forecasts.duplicated(identity, keep=False) & missing).any():
            raise ValueError("Supply vintage_date when the same model has multiple forecasts for a target date.")

        series = ["variable", "frequency"]
        last_dates = panel._raw_outturns.groupby(series)["date"].max().rename("last_outturn")
        dated = targets.join(last_dates, on=series)
        if dated["last_outturn"].isna().any():
            raise ValueError("Cannot infer vintage_date without an outturn for the forecast variable and frequency.")
        if (dated["date"] <= dated["last_outturn"]).any():
            raise ValueError("Supply vintage_date for historical forecasts: the target must follow the last outturn.")
        forecasts.loc[missing, "vintage_date"] = dated["last_outturn"]

    @staticmethod
    def _normalise_draws(values: pd.Series) -> pd.Series:
        message = "Simulation identifier 'draw' must contain non-negative integers that fit in int64."
        dtype = getattr(values.dtype, "numpy_dtype", values.dtype) if pd.api.types.is_float_dtype(values) else None

        def exact_integer(value) -> int:
            if isinstance(value, str):
                try:
                    value = Decimal(value)
                except InvalidOperation:
                    raise ValueError(message) from None
            if isinstance(value, Decimal):
                if not value.is_finite() or not 0 <= value < 2**63 or value != value.to_integral_value():
                    raise ValueError(message)
            elif isinstance(value, (float, np.floating)):
                if not value.is_integer():
                    raise ValueError(message)
                if value >= 2 ** (np.finfo(dtype or type(value)).nmant + 1):
                    raise ValueError(
                        "Floating-point draw identifiers may be rounded at this size. Use integers or strings."
                    )
            elif isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(message)
            integer = int(value)
            if not 0 <= integer < 2**63:
                raise ValueError(message)
            return integer

        return values.map(exact_integer).astype("int64")

    def _encode(self, frame: pd.DataFrame, paths: pd.MultiIndex) -> pd.DataFrame:
        if "variable" not in frame:
            raise ValueError("Simulation data is missing required column 'variable'.")
        variables = frame["variable"].astype("string")
        if variables.isna().any() or variables.eq("").any():
            raise ValueError("Simulation variable names must not be null or empty.")
        if variables.str.contains("@", regex=False).any():
            raise ValueError("Simulation variable names must not contain the reserved separator '@'.")
        identifiers = pd.MultiIndex.from_frame(frame[self._simulation_ids])
        codes = paths.get_indexer(identifiers)
        if (codes < 0).any():
            unknown = identifiers[codes < 0].unique().to_frame(index=False).to_dict("records")
            raise ValueError(f"Simulation path has no outturns: {unknown}.")
        encoded = frame.drop(columns=self._simulation_ids)
        encoded["variable"] = variables + "@" + pd.Series(codes, index=frame.index).astype(str)
        return encoded

    def _decode(self, frame: pd.DataFrame, paths: pd.MultiIndex) -> pd.DataFrame:
        if frame.empty:
            ids = paths[:0].to_frame(index=False)
            return pd.concat([ids, frame.reset_index(drop=True)], axis=1)
        names, codes = _split_variables(frame["variable"])
        ids = paths.take(codes).to_frame(index=False)
        return pd.concat([ids, frame.assign(variable=names).reset_index(drop=True)], axis=1)

    def _expand_variables(self, variables: str | Iterable[str] | None, paths: pd.MultiIndex) -> list[str] | None:
        if variables is None:
            return None
        names = [variables] if isinstance(variables, str) else list(variables)
        if any("@" in name for name in names):
            raise ValueError("Simulation variable names must not contain the reserved separator '@'.")
        return [f"{name}@{code}" for name in names for code in range(len(paths))]

    def _active_paths(self, data: ForecastData, paths: pd.MultiIndex) -> pd.MultiIndex:
        codes = {
            int(name.rsplit("@", 1)[1])
            for frame in (data.outturns, data.forecasts, data.df)
            if not frame.empty
            for name in frame["variable"].unique()
        }
        return paths.take(sorted(codes))

    def _check_draw_schedules(
        self, frame: pd.DataFrame, kind: str, paths: pd.MultiIndex, active: pd.MultiIndex
    ) -> None:
        """Compare supplied observation keys, independent of values, derived growth and row order."""
        if frame.empty or len(active) < 2:
            return
        draw_index = self._simulation_ids.index("draw")
        columns = _observation_columns(self._unfiltered, kind)
        names, codes = _split_variables(frame["variable"])
        keys = frame[columns].assign(variable=names)
        key_codes = keys.groupby(columns, sort=False, dropna=False).ngroup()
        schedules = key_codes.groupby(codes, sort=False).agg(frozenset)
        references = {}
        for code, path in zip(paths.get_indexer(active), active):
            group = path[:draw_index] + path[draw_index + 1 :]
            schedule = schedules.get(code, frozenset())
            reference_draw, expected = references.setdefault(group, (path[draw_index], schedule))
            if schedule != expected:
                message = (
                    f"Mismatched {kind} schedule for {dict(zip(self._simulation_ids, path))}: "
                    f"found {len(schedule)}, expected {len(expected)} as in draw {reference_draw}."
                )
                missing = expected - schedule
                if missing:
                    message += f" Missing key: {keys.loc[key_codes.eq(min(missing))].iloc[0].to_dict()}."
                raise ValueError(message)

    def _check_filtered_schedules(
        self,
        data: ForecastData,
        original: ForecastData,
        paths: pd.MultiIndex,
        *,
        check_balance: bool = True,
        options=None,
        match_components=False,
    ) -> None:
        """Compare selections among active draws only where both had the observation before filtering."""
        active = self._active_paths(data, paths)
        for table, kind in (("outturns", "outturn"), ("forecasts", "forecast"), ("df", "evaluation")):
            before, after = getattr(original, table), getattr(data, table)
            if options:
                before = self._selected_rows(before, options, match_components)
                after = self._selected_rows(after, options, match_components)
            if before.empty and after.empty:
                continue
            columns = _observation_columns(data, kind)
            available = self._decode(before[columns], paths)
            available = available.loc[pd.MultiIndex.from_frame(available[self._simulation_ids]).isin(active)]
            available = available.value_counts(sort=False, dropna=False)
            retained = self._decode(after[columns], paths).value_counts(sort=False, dropna=False)
            counts = retained.reindex(available.index, fill_value=0)
            if counts.sum() != len(after) or (counts > available).any():
                raise ValueError(f"A filter can only select existing observations from the {kind} schedule.")
            if not check_balance:
                continue
            shared = [col for col in counts.index.names if col != "draw"]
            differs = counts != counts.groupby(level=shared, sort=False, dropna=False).transform("first")
            if differs.any():
                path = dict(zip(self._simulation_ids, counts.index[differs][0]))
                raise ValueError(f"Mismatched {kind} schedule for {path}: the filter selects different observations.")

    def _publish(self, data: _StackedForecastData, paths: pd.MultiIndex) -> None:
        view = data
        for criteria in self._filters:
            view = self._filtered_view(view, paths, check_balance=False, **criteria)
        self._unfiltered, self._data, self._paths = data, view, paths

    def add_outturns(self, df: pd.DataFrame, *, metric: Literal["levels", "pop", "yoy"] = "levels") -> None:
        """Load all unrevised outturns in one batch, setting each vintage to its observation date."""
        if self._outturns_loaded:
            raise ValueError("Simulation outturns can only be loaded once. Supply all draws and dates in one batch.")
        normalised = self._normalise_frame(df, forecast=False)
        paths = pd.MultiIndex.from_frame(normalised[self._simulation_ids]).unique()
        encoded = self._encode(normalised, paths)
        data = copy.copy(self._unfiltered)
        with _path_diagnostics(paths, encoded):
            encoded = self._validate_batch(encoded, forecast=False, metric=metric)
            if not encoded.empty:
                data.add_outturns(encoded, metric=metric)
        self._check_draw_schedules(data._raw_outturns, "outturn", paths, paths)
        self._publish(data, paths)
        self._outturns_loaded = True

    def add_forecasts(
        self,
        df: pd.DataFrame,
        *,
        extra_ids: Optional[list[str]] = None,
        metric: Literal["levels", "pop", "yoy"] = "levels",
        compute_levels: Optional[bool] = None,
        data_check: bool = True,
        first_forecast_horizon: Union[Optional[int], dict[str, int], object] = _UNSET,
    ) -> None:
        """Append new forecasts. Identical records are ignored; conflicting values reject the whole batch.

        Omitted ``compute_levels`` inherits the constructor setting; explicit values
        must match it. ``extra_ids`` identify model variants within the batch.
        For a unique future target, an omitted vintage defaults to the last stored
        outturn date for that draw, scenario, variable and frequency.
        """
        if not self._outturns_loaded:
            raise ValueError("Load simulation outturns before forecasts.")
        if compute_levels is None:
            compute_levels = self._compute_levels
        elif compute_levels != self._compute_levels:
            raise ValueError("compute_levels must match the SimulationData constructor setting.")
        normalised = self._normalise_frame(df, forecast=True)
        if extra_ids is not None:
            if set(extra_ids) & set(self._simulation_ids):
                raise ValueError("Forecast extra_ids cannot contain simulation identifiers.")
            normalised, extra_ids = _fix_extra_columns(normalised, extra_ids)
        else:
            extra_ids = [column for column in self._unfiltered._extra_ids if column in normalised]
        if len(extra_ids) != len(set(extra_ids)) or set(extra_ids) & (
            _RESERVED_SIMULATION_IDS | set(self._simulation_ids)
        ):
            raise ValueError(
                "Forecast extra_ids must be distinct from core and simulation columns after normalisation."
            )

        encoded = self._encode(normalised, self._paths)
        forecast_options = {
            "extra_ids": extra_ids,
            "metric": metric,
            "compute_levels": compute_levels,
            "data_check": data_check,
        }
        if first_forecast_horizon is not _UNSET:
            forecast_options["first_forecast_horizon"] = first_forecast_horizon
        data = copy.copy(self._unfiltered)
        with _path_diagnostics(self._paths, data._raw_outturns, encoded):
            encoded = self._validate_batch(encoded, forecast=True, metric=metric, extra_ids=extra_ids)
            if encoded.empty:
                return
            if encoded["vintage_date"].isna().any():
                self._fill_forecast_vintages(encoded, data, extra_ids)
            data.add_forecasts(encoded, **forecast_options)
        if data._raw_forecasts is self._unfiltered._raw_forecasts:
            return
        self._publish(data, self._paths)

    def _combined(self, attribute: str) -> pd.DataFrame:
        combined = self._decode(getattr(self._data, attribute), self._paths)
        combined.attrs["simulation_ids"] = self.simulation_ids
        return combined

    @property
    def outturns(self) -> pd.DataFrame:
        """Return transformed outturns with simulation identifiers attached."""
        return self._combined("outturns")

    @property
    def forecasts(self) -> pd.DataFrame:
        """Return transformed forecasts with simulation identifiers attached."""
        return self._combined("forecasts")

    @property
    def df(self) -> pd.DataFrame:
        """Return the combined main table with simulation identifiers attached."""
        return self._combined("df")

    def evaluate(self, analysis: Callable[..., Any], **kwargs: Any) -> pd.DataFrame:
        """Run a supported variable-by-variable analysis once, returning estimates with their path IDs."""
        from forecast_evaluation.tests import (
            bias_analysis,
            compute_accuracy_statistics,
            diebold_mariano_table,
            forecast_errors_correlation_analysis,
            revision_predictability_analysis,
            revisions_errors_correlation_analysis,
            weak_efficiency_analysis,
        )
        from forecast_evaluation.tests.results import TestResult

        supported = (
            _draw_bias,
            compute_accuracy_statistics,
            bias_analysis,
            weak_efficiency_analysis,
            diebold_mariano_table,
            forecast_errors_correlation_analysis,
            revision_predictability_analysis,
            revisions_errors_correlation_analysis,
        )
        if not any(analysis is function for function in supported):
            name = getattr(analysis, "__name__", type(analysis).__name__)
            raise ValueError(
                f"SimulationData.evaluate does not support {name}. Only known analyses that work variable by "
                "variable can run on stacked paths. For other analyses, build a ForecastData for one path."
            )
        options = kwargs.copy()
        if "variable" in options:
            options["variable"] = self._expand_variables(options["variable"], self._paths)
        path_metadata = []
        active = self._active_paths(self._data, self._paths)
        self._check_forecast_schedules(active, options, match_components=analysis is bias_analysis)
        if self._filters:
            self._check_filtered_schedules(
                self._data, self._unfiltered, self._paths, options=options, match_components=analysis is bias_analysis
            )
        expected_paths = active.tolist()
        contract = None
        if analysis is _draw_bias:
            contract = "simulation_bias"
        elif analysis in (compute_accuracy_statistics, bias_analysis):
            contract = analysis.__name__

        combined = self._empty_evaluation(contract)
        sample = self._data.forecasts if analysis is revision_predictability_analysis else self._data.df
        if not sample.empty:
            with _path_diagnostics(self._paths, sample):
                result = analysis(self._data, **options)
            frame = result.to_df() if isinstance(result, TestResult) else result
            if not frame.empty or contract is None:
                combined = self._decode(frame, self._paths)
            if isinstance(result, TestResult):
                # Whole-table filters and date ranges are not path metadata.
                shared = {k: v for k, v in result._metadata.items() if k not in ("filters", "date_range")}
                path_metadata = [{"path": dict(zip(self._simulation_ids, path)), **shared} for path in expected_paths]
        combined.attrs = {
            "test_name": contract,
            "parameters": kwargs,
            "id_columns": self.id_columns,
            "simulation_ids": self.simulation_ids,
            "expected_paths": expected_paths,
            "path_metadata": path_metadata,
            "evaluation": "independent paths",
        }
        return combined

    def _empty_evaluation(self, contract_name: str | None) -> pd.DataFrame:
        schema = {identifier: "int64" if identifier == "draw" else "object" for identifier in self._simulation_ids}
        if contract_name is not None:
            contract = _RESULT_CONTRACTS[contract_name]
            schema.update({column: "int64" if column == "horizon" else "object" for column in _RESULT_DIMENSIONS})
            schema.update({column: "object" for column in self.id_columns or ["source"]})
            schema.update({column: "float64" for column in contract["statistics"]})
            schema.update(contract["metadata"])
        return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in schema.items()})

    def evaluate_accuracy(self, **kwargs: Any) -> pd.DataFrame:
        """Run ``compute_accuracy_statistics`` independently for every path."""
        from forecast_evaluation.tests import compute_accuracy_statistics

        return self.evaluate(compute_accuracy_statistics, **kwargs)

    def _pair_benchmark(self, draws: pd.DataFrame, benchmark_model: str) -> pd.DataFrame:
        if "draw" not in draws or draws.attrs.get("across"):
            raise ValueError("Pair benchmarks before aggregating draws.")
        keys = [*self._simulation_ids, "variable", "metric", "frequency", "horizon"]
        benchmark = draws.loc[draws["unique_id"].eq(benchmark_model)].set_index(keys)["rmse"]
        if benchmark.empty and not draws.empty:
            raise ValueError(f"Benchmark model '{benchmark_model}' not found in the accuracy DataFrame sources.")
        paired = draws.join(benchmark.rename("rmse_benchmark"), on=keys, validate="many_to_one")
        paired["rmse_to_benchmark"] = paired["rmse"] / paired["rmse_benchmark"].replace(0, np.nan)
        paired.attrs = draws.attrs.copy()
        return paired

    def accuracy(
        self,
        *,
        source: str | list[str] | None = None,
        variable: str | list[str] | None = None,
        k: int | None = None,
        same_date_range: bool = True,
        benchmark_model: str | None = None,
    ) -> SimulationResult:
        """Compute Monte Carlo RMSE as the square root of the equally weighted mean of draw MSEs.

        A benchmark comparison pairs RMSEs within each draw before summarising their ratios.
        A zero benchmark RMSE gives an undefined ratio. A missing forecast in one draw is a schedule error.
        """
        sources = [source] if isinstance(source, str) else source
        selected = sources
        if benchmark_model is not None and sources is not None:
            selected = list(dict.fromkeys([*sources, benchmark_model]))
        draws = self.evaluate_accuracy(
            source=selected, variable=variable, k=self.default_k if k is None else k, same_date_range=same_date_range
        )
        if benchmark_model is not None:
            draws = self._pair_benchmark(draws, benchmark_model)
            if sources is not None:
                draws = draws.loc[draws["unique_id"].isin(sources)].reset_index(drop=True)
            draws.attrs["benchmark_model"] = benchmark_model
        return SimulationResult(summary=self.aggregate_accuracy(draws), by_draw=draws)

    def bias(
        self,
        *,
        source: str | list[str] | None = None,
        variable: str | list[str] | None = None,
        k: int | None = None,
        same_date_range: bool = True,
    ) -> SimulationResult:
        """Average the within-draw mean signed errors (outturn minus forecast), weighting draws equally."""
        draws = self.evaluate(
            _draw_bias,
            source=source,
            variable=variable,
            k=self.default_k if k is None else k,
            same_date_range=same_date_range,
        )
        return SimulationResult(summary=self.aggregate_results(draws), by_draw=draws)

    def aggregate_accuracy(self, result: Any, *, across: Iterable[str] = ("draw",)) -> pd.DataFrame:
        """Summarise draw-level accuracy; ``rmse`` is the square root of the mean MSE."""
        return self._aggregate(result, across=across, contract_name="compute_accuracy_statistics")

    def aggregate_results(
        self,
        result: Any,
        *,
        across: Iterable[str] = ("draw",),
        statistics: Optional[Sequence[str]] = None,
        group_by: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Summarise supported estimates or an explicit estimate/dimension contract.

        Paths receive equal weight. Monte Carlo standard errors assume independent
        draws and are available only when removing ``draw`` alone. Explicit frames
        must contain only simulation IDs, declared dimensions and estimates.
        """
        from forecast_evaluation.tests.results import TestResult

        if isinstance(result, TestResult):
            contract_name = result._metadata.get("test_name")
        elif isinstance(result, pd.DataFrame):
            contract_name = result.attrs.get("test_name")
        else:
            raise TypeError("Results must be a TestResult or DataFrame.")
        return self._aggregate(
            result, across=across, contract_name=contract_name, statistics=statistics, group_by=group_by
        )

    def _aggregation_axes(self, across: Iterable[str]) -> list[str]:
        if isinstance(across, str):
            raise ValueError("across must be a sequence of simulation identifiers, not a string.")
        across_ids = list(across)
        unknown = [identifier for identifier in across_ids if identifier not in self._simulation_ids]
        if unknown:
            raise ValueError(f"Cannot aggregate across unknown simulation identifiers: {unknown}.")
        if not across_ids:
            raise ValueError("across must contain at least one simulation identifier.")
        if len(across_ids) != len(set(across_ids)):
            raise ValueError("across must contain unique simulation identifiers.")
        return across_ids

    def _aggregation_contract(self, frame, name, identity_columns, statistics, group_by) -> _AggregationContract:
        if statistics is not None or group_by is not None:
            if statistics is None or group_by is None:
                raise ValueError("Explicit contracts require both statistics and group_by.")
            statistics = self._column_names(statistics, "statistics", allow_empty=False)
            dimensions = self._column_names(group_by, "group_by", allow_empty=True)
            return _AggregationContract("explicit", dimensions, statistics, [])
        if name not in _RESULT_CONTRACTS:
            raise ValueError("Unknown automatic result contract; supply statistics and group_by.")
        dimensions = list(dict.fromkeys(_RESULT_DIMENSIONS + (identity_columns or ["source"])))
        statistics = _RESULT_CONTRACTS[name]["statistics"]
        metadata = list(_RESULT_CONTRACTS[name]["metadata"])
        if name == "compute_accuracy_statistics" and "rmse_to_benchmark" in frame:
            statistics = [*statistics, "rmse_to_benchmark"]
            metadata.append("rmse_benchmark")
        return _AggregationContract(name, dimensions, statistics, metadata)

    def _validate_estimates(self, frame: pd.DataFrame, contract: _AggregationContract) -> None:
        missing = [identifier for identifier in self._simulation_ids if identifier not in frame]
        if missing:
            raise ValueError(f"Result is missing simulation identifier columns: {missing}.")
        if not frame.columns.is_unique:
            raise ValueError("Result column names must be unique.")
        declared = self._simulation_ids + contract.dimensions + contract.statistics + contract.metadata
        if len(declared) != len(set(declared)):
            raise ValueError("Simulation IDs, dimensions, estimates and metadata must not overlap.")
        missing = [column for column in declared if column not in frame]
        if missing:
            raise ValueError(f"Result is missing required columns: {missing}.")
        undeclared = [column for column in frame if column not in declared]
        if undeclared:
            raise ValueError(f"Result contains undeclared columns: {undeclared}.")
        frame["draw"] = self._normalise_draws(frame["draw"])
        for identifier in self._simulation_ids:
            if identifier != "draw":
                if frame[identifier].isna().any() or frame[identifier].astype(str).str.strip().eq("").any():
                    raise ValueError(f"Invalid simulation identifier '{identifier}'.")
                frame[identifier] = frame[identifier].astype(str)
        if frame.duplicated(self._simulation_ids + contract.dimensions).any():
            raise ValueError("Duplicate result rows for a simulation path and analysis combination.")
        for statistic in contract.statistics:
            frame[statistic] = pd.to_numeric(frame[statistic], errors="raise").astype("float64")
            if np.isinf(frame[statistic]).any():
                raise ValueError(f"Statistic '{statistic}' contains infinite values.")

        if contract.name == "compute_accuracy_statistics" and frame["mse"].lt(0).any():
            raise ValueError("MSE cannot be negative.")

    def _check_result_coverage(self, frame: pd.DataFrame, contract: _AggregationContract) -> None:
        if "n_observations" not in contract.metadata:
            return
        frame["n_observations"] = pd.to_numeric(frame["n_observations"], errors="raise")
        for column in contract.dates:
            frame[column] = pd.to_datetime(frame[column])
        comparison = [identifier for identifier in self._simulation_ids if identifier != "draw"] + contract.dimensions
        sample_columns = ["n_observations", *contract.dates]
        samples = frame.drop_duplicates([*comparison, *sample_columns])
        mismatched = samples.loc[samples.duplicated(comparison)]
        if not mismatched.empty:
            details = mismatched.iloc[0][[*self._simulation_ids, *contract.dimensions, *sample_columns]].to_dict()
            raise ValueError(f"Draws must report matching observation counts and dates for each group: {details}.")

    def _aggregate(self, result, *, across, contract_name, statistics=None, group_by=None):
        from forecast_evaluation.tests.results import TestResult

        if isinstance(result, TestResult):
            frame = result.to_df()
            identity_columns = result._id_columns
        elif isinstance(result, pd.DataFrame):
            frame = result.copy()
            identity_columns = frame.attrs.get("id_columns", self.id_columns)
        else:
            raise TypeError("Results must be a TestResult or DataFrame.")
        across_ids = self._aggregation_axes(across)
        contract = self._aggregation_contract(frame, contract_name, identity_columns, statistics, group_by)
        self._validate_estimates(frame, contract)
        self._check_result_coverage(frame, contract)

        retained_ids = [identifier for identifier in self._simulation_ids if identifier not in across_ids]
        independent_draws = across_ids == ["draw"]
        expected = self._expected_coverage(frame, retained_ids)
        group_columns = retained_ids + contract.dimensions
        schema = contract.summary_schema(frame, group_columns)
        grouped = frame.groupby(group_columns, dropna=False, sort=False) if group_columns else [((), frame)]
        rows = []
        for group_key, group in grouped:
            if group.empty:
                continue
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            row = dict(zip(group_columns, group_key))
            row["n_paths"] = group[self._simulation_ids].drop_duplicates().shape[0]
            row["n_draws"] = group["draw"].nunique()
            row["n_paths_expected"], row["n_draws_expected"] = expected[group_key[: len(retained_ids)]]
            for column in contract.statistics:
                row.update(_summarise_estimate(group[column], row["n_paths_expected"], independent_draws))
            if contract.name == "compute_accuracy_statistics":
                row["rmse"] = np.sqrt(row["mse_mean"])
            if "n_observations" in contract.metadata:
                counts = group["n_observations"]
                row["n_observations_total"] = counts.sum(min_count=1)
                row["n_observations_min"] = counts.min()
                row["n_observations_max"] = counts.max()
            for column in contract.dates:
                values = group[column]
                row[column] = values.min() if column == "start_date" else values.max()
            rows.append(row)

        aggregated = pd.DataFrame(rows, columns=list(schema)).astype(schema)
        aggregated.attrs = {
            "contract": contract.name,
            "across": across_ids,
            "statistics": list(contract.statistics),
            "group_by": group_columns,
            "weighting": "equal paths",
            "se_assumption": "independent draws"
            if independent_draws
            else "descriptive only; independence not established",
            "coverage": "missing counts include absent paths; dates describe a coverage envelope",
            "simulation_ids": retained_ids,
        }
        if "benchmark_model" in frame.attrs:
            aggregated.attrs["benchmark_model"] = frame.attrs["benchmark_model"]
        return aggregated

    def _expected_coverage(self, frame: pd.DataFrame, retained_ids: list[str]) -> dict[tuple, tuple[int, int]]:
        """Count distinct paths and draws in each retained simulation group before splitting by model."""
        paths = set(frame[self._simulation_ids].itertuples(index=False, name=None))
        if "expected_paths" in frame.attrs:
            paths.update(frame.attrs["expected_paths"])
        else:
            paths.update(self._active_paths(self._data, self._paths))
        indices = [self._simulation_ids.index(identifier) for identifier in retained_ids]
        draw_index = self._simulation_ids.index("draw")
        draws = defaultdict(list)
        for path in paths:
            draws[tuple(path[index] for index in indices)].append(path[draw_index])
        return {key: (len(values), len(set(values))) for key, values in draws.items()}

    @staticmethod
    def _column_names(columns, argument, *, allow_empty):
        if isinstance(columns, str) or not isinstance(columns, Sequence):
            raise ValueError(f"{argument} must be a sequence of column names.")
        names = list(columns)
        if (not names and not allow_empty) or any(not isinstance(name, str) or not name for name in names):
            raise ValueError(f"{argument} must contain column names.")
        if len(names) != len(set(names)):
            raise ValueError(f"{argument} must contain unique column names.")
        return names

    def _selected_rows(self, visible: pd.DataFrame, options: dict, match_components: bool) -> pd.DataFrame:
        if visible.empty:
            return visible
        if options.get("variable") is not None:
            visible = visible.loc[visible["variable"].isin(options["variable"])]
        source = options.get("source")
        if source is not None and "unique_id" in visible:
            if match_components:
                visible = self._data._apply_filter_with_standardized_columns(visible, rename_cols=False, sources=source)
            else:
                visible = visible.loc[visible["unique_id"].isin([source] if isinstance(source, str) else source)]
        if options.get("horizons") is not None and "forecast_horizon" in visible:
            visible = visible.loc[visible["target_minus_vintage"].isin(options["horizons"])]
        return visible

    def _check_forecast_schedules(self, active: pd.MultiIndex, options: dict, *, match_components: bool) -> None:
        raw = self._unfiltered._raw_forecasts
        if raw.empty or len(active) < 2:
            return
        visible = self._selected_rows(self._data.forecasts, options, match_components)
        if visible.empty:
            return

        # A derived growth rate can be undefined in a single draw. Compare supplied keys
        # for the observations visible in *any* retained draw, not the derived rows.
        columns = ["variable", "unique_id", "frequency", "vintage_date", "date", "forecast_horizon"]

        def scope(frame):
            decoded = self._decode(frame[columns], self._paths)
            return pd.MultiIndex.from_frame(decoded.drop(columns="draw"))

        if self._filters or any(options.get(key) is not None for key in ("variable", "source", "horizons")):
            raw = raw.loc[scope(raw).isin(scope(visible).unique())]
        self._check_draw_schedules(raw, "forecast", self._paths, active)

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
        """Filter each path independently. The same filters apply to subsequent forecast appends."""
        criteria = dict(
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
        criteria = {key: value.copy() if isinstance(value, list) else value for key, value in criteria.items()}
        self._data = self._filtered_view(self._data, self._paths, **criteria)
        self._filters.append(criteria)

    def _filtered_view(self, original, paths, *, variables=None, custom_filter=None, check_balance=True, **criteria):
        if paths.empty:
            return original

        def filter_decoded(frame):
            if frame.empty:
                return frame
            decoded = self._decode(frame, paths)
            path = decoded[self._simulation_ids].iloc[0].copy()
            filtered = custom_filter(decoded)
            if not isinstance(filtered, pd.DataFrame) or not set(self._simulation_ids + ["variable"]) <= set(filtered):
                raise ValueError("A custom filter must return a DataFrame retaining variable and the simulation IDs.")
            if not filtered[self._simulation_ids].eq(path).all(axis=None):
                raise ValueError("A custom filter can only select existing observations from its own path.")
            return self._encode(filtered, paths)

        data = copy.copy(original)
        with _path_diagnostics(paths, data.outturns, data.forecasts):
            data.filter(
                variables=self._expand_variables(variables, paths),
                custom_filter=filter_decoded if custom_filter is not None else None,
                **criteria,
            )
        self._check_filtered_schedules(data, original, paths, check_balance=check_balance)
        return data

    def clear_filter(self) -> None:
        """Restore all rows, including forecasts supplied while filters were active."""
        self._data = self._unfiltered
        self._filters.clear()

    def add_benchmarks(
        self,
        models: str | list[str] = BENCHMARK_MODELS,
        variables: str | Iterable[str] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Generate benchmarks from each path's unfiltered history and retain the current view."""
        if self._paths.empty:
            raise ValueError("Load simulation outturns before generating benchmarks.")
        data = copy.copy(self._unfiltered)
        with _path_diagnostics(self._paths, data._raw_outturns):
            data.add_benchmarks(models, self._expand_variables(variables, self._paths), *args, **kwargs)
        self._publish(data, self._paths)

    def create_pseudo_vintages(self, *args: Any, **kwargs: Any) -> None:
        """Simulated observations have one release and cannot be expanded into revisions."""
        raise ValueError("Cannot create pseudo-vintages for simulation outturns; each date has one realised value.")

    def merge(self, other: "SimulationData") -> None:
        """Simulations cannot be merged; combine the raw input tables before loading."""
        raise ValueError("Cannot merge simulations. Combine the raw outturns and forecasts separately before loading.")

    def copy(self) -> "SimulationData":
        """Return an independent deep copy."""
        return copy.deepcopy(self)

    def __repr__(self) -> str:
        return self.df.__repr__()
