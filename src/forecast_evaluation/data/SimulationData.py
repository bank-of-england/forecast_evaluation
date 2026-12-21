import copy
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Union

import numpy as np
import pandas as pd

from forecast_evaluation.core.main_table import build_main_table
from forecast_evaluation.core.transformations import prepare_forecasts, prepare_outturns
from forecast_evaluation.data.ForecastData import ForecastData, _fix_extra_columns, _validate_records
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


class _SimulationPanel(ForecastData):
    def __init__(self, *, compute_levels: bool, **kwargs):
        super().__init__(compute_levels=compute_levels, **kwargs)
        self._compute_levels = compute_levels

    def clear_filter(self) -> None:
        self._forecasts = prepare_forecasts(
            self._raw_forecasts, self._raw_outturns, self._id_columns, compute_levels=self._compute_levels
        )
        self._outturns = prepare_outturns(self._raw_outturns)
        if self._forecasts.empty:
            self._main_table = pd.DataFrame()
            return
        self._main_table = build_main_table(
            self._forecasts,
            self._outturns,
            self._id_columns,
            frequency=self._forecasts["frequency"].iloc[0],
            outturn_vintages=self.outturn_vintages,
        )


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


def _observation_schedule(panel: ForecastData, table: str, kind: str) -> pd.Index:
    frame = getattr(panel, table)
    if frame.empty:
        return pd.Index([])
    columns = ["variable", "frequency", "metric", "date"]
    if kind == "evaluation":
        columns.extend(["vintage_date_forecast", "vintage_date_outturn"])
    else:
        columns.append("vintage_date")
    if kind != "outturn":
        columns.extend(["forecast_horizon", *(panel.id_columns or ["source"])])
    # Keep repeated keys, but ignore values and input row order.
    return pd.MultiIndex.from_frame(frame[columns].sort_values(columns))


class SimulationData:
    """Simulated forecasts and outturns with matching observation schedules across draws in each scenario."""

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
        outturn_vintages: bool = True,
        default_k: Optional[int] = None,
        first_forecast_horizon: Optional[Union[int, dict[str, int]]] = None,
    ):
        self._simulation_ids = self._validate_simulation_ids(simulation_ids)
        self._panels: dict[tuple[Any, ...], ForecastData] = {}
        self._outturn_vintages = outturn_vintages
        self.default_k = ForecastData.default_k if default_k is None else default_k
        self._first_forecast_horizon = first_forecast_horizon
        self._compute_levels = compute_levels
        self._extra_ids: Optional[list[str]] = None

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
        return self._default_k

    @default_k.setter
    def default_k(self, value: int) -> None:
        self._default_k = value
        for panel in self._panels.values():
            panel.default_k = value

    @property
    def simulation_ids(self) -> list[str]:
        """Return the configured simulation identifiers."""
        return self._simulation_ids.copy()

    @property
    def panels(self) -> dict[tuple[Any, ...], ForecastData]:
        """Return independent panel copies. Use the collection's methods to update a simulation."""
        return {key: panel.copy() for key, panel in self._panels.items()}

    @property
    def id_columns(self) -> Optional[list[str]]:
        """Return the forecast identity columns shared by the panels."""
        for panel in self._panels.values():
            if panel.id_columns is not None:
                return panel.id_columns.copy()
        return None

    @property
    def outturn_vintages(self) -> bool:
        """Whether outturn vintage information is available."""
        return self._outturn_vintages

    @property
    def outturn_required_columns(self) -> list[str]:
        """Return the columns required on each simulated outturn."""
        columns = [c for c in OUTTURN_REQUIRED_COLUMNS if self._outturn_vintages or c != "vintage_date"]
        return self.simulation_ids + columns

    @property
    def forecast_required_columns(self) -> list[str]:
        """Return the columns required on each simulated forecast."""
        return self.simulation_ids + FORECAST_REQUIRED_COLUMNS + (self._extra_ids or [])

    def _normalise_frame(self, df: pd.DataFrame, *, forecast: bool) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Simulation data must be supplied as a pandas DataFrame.")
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

    def _validate_panel_records(self, frame, panel, *, forecast, metric="levels", extra_ids=None):
        frame = frame.copy()
        frame["metric"] = frame["metric"].fillna(metric) if "metric" in frame else metric
        if not forecast and not self._outturn_vintages and "vintage_date" not in frame:
            frame["vintage_date"] = pd.NaT
        optional = ["metric"]
        if forecast and extra_ids:
            frame, extra_ids = _fix_extra_columns(frame, extra_ids)
            if len(extra_ids) != len(set(extra_ids)) or set(extra_ids) & (
                _RESERVED_SIMULATION_IDS | set(self._simulation_ids)
            ):
                raise ValueError(
                    "Forecast extra_ids must be distinct from core and simulation columns after normalisation."
                )
            optional += extra_ids
        validated = _validate_records(
            frame,
            forecast=forecast,
            optional_columns=optional,
            nullable_vintage=not forecast and not self._outturn_vintages,
        )
        stored = panel._raw_forecasts if forecast else panel._raw_outturns
        if not stored.empty:
            _validate_records(
                pd.concat([stored.reindex(columns=validated.columns), validated], ignore_index=True),
                forecast=forecast,
                optional_columns=optional,
                nullable_vintage=not forecast and not self._outturn_vintages,
            )
        return validated

    @staticmethod
    def _normalise_draws(values: pd.Series) -> pd.Series:
        if values.isna().any() or values.map(lambda value: isinstance(value, bool)).any():
            raise ValueError("Simulation identifier 'draw' must contain non-negative integers.")
        numeric = pd.to_numeric(values, errors="coerce")
        valid = numeric.notna() & np.isfinite(numeric) & (numeric >= 0) & (numeric < 2**63) & (numeric % 1 == 0)
        if not valid.all():
            raise ValueError("Simulation identifier 'draw' must contain non-negative integers.")
        return numeric.astype("int64")

    def _partition(self, df: pd.DataFrame) -> Iterable[tuple[tuple[Any, ...], pd.DataFrame]]:
        grouped = df.groupby(self._simulation_ids, sort=False, dropna=False)
        for key, group in grouped:
            if not isinstance(key, tuple):
                key = (key,)
            yield tuple(key), group.drop(columns=self._simulation_ids).reset_index(drop=True)

    def _new_panel(self) -> ForecastData:
        return _SimulationPanel(
            compute_levels=self._compute_levels,
            outturn_vintages=self._outturn_vintages,
            default_k=self.default_k,
            first_forecast_horizon=self._first_forecast_horizon,
        )

    @staticmethod
    def _active_panels(panels: dict[tuple, ForecastData]) -> Iterable[tuple[tuple, ForecastData]]:
        return (
            (key, panel)
            for key, panel in panels.items()
            if not (panel.outturns.empty and panel.forecasts.empty and panel.df.empty)
        )

    def _check_draw_schedules(self, panels: Iterable[tuple[tuple, ForecastData]], *, raw: bool) -> None:
        tables = (
            (("_raw_outturns", "outturn"), ("_raw_forecasts", "forecast"))
            if raw
            else (("outturns", "outturn"), ("forecasts", "forecast"), ("df", "evaluation"))
        )
        draw_index = self._simulation_ids.index("draw")
        references = {}
        for key, panel in panels:
            group = key[:draw_index] + key[draw_index + 1 :]
            draw = key[draw_index]
            for table, kind in tables:
                schedule = _observation_schedule(panel, table, kind)
                reference_draw, expected = references.setdefault((group, kind), (draw, schedule))
                if schedule.equals(expected):
                    continue
                path = dict(zip(self._simulation_ids, key))
                message = (
                    f"Mismatched {kind} schedule for {path}: found {len(schedule)}, expected {len(expected)} "
                    f"as in draw {reference_draw}. Draws must have the same number of observations and matching keys."
                )
                if len(schedule) == len(expected):
                    missing = expected.difference(schedule, sort=False)
                    if len(missing):
                        message += f" Missing key: {dict(zip(expected.names, missing[0]))}."
                raise ValueError(message)

    def _replace_panels(self, panels: dict[tuple, ForecastData], *, raw_changed: bool = True) -> None:
        if len(panels) > 1:
            if raw_changed:
                self._check_draw_schedules(panels.items(), raw=True)
            self._check_draw_schedules(self._active_panels(panels), raw=False)
        self._panels = panels

    def add_outturns(self, df: pd.DataFrame, *, metric: Literal["levels", "pop", "yoy"] = "levels") -> None:
        """Validate, partition, and add simulation outturns."""
        normalised = self._normalise_frame(df, forecast=False)
        panels = self.panels
        for key, panel_df in self._partition(normalised):
            panel = panels.setdefault(key, self._new_panel())
            panel_df = self._validate_panel_records(panel_df, panel, forecast=False, metric=metric)
            panel.add_outturns(panel_df, metric=metric)
            panel.clear_filter()
        self._replace_panels(panels)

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
        """Add forecasts using the collection's transformation policy and identity schema.

        Omitted ``compute_levels`` inherits the constructor setting; explicit values
        must match it. The first non-empty addition establishes the ordered,
        normalised ``extra_ids``. Later additions inherit these IDs when omitted.
        """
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
            extra_ids = list(self._extra_ids or [])
        if self._extra_ids is not None and extra_ids != self._extra_ids:
            raise ValueError("Forecast extra_ids must match the existing simulation forecast identity columns.")

        keys = list(self._partition(normalised))
        unknown = [key for key, _ in keys if key not in self._panels]
        if unknown:
            details = [dict(zip(self._simulation_ids, key)) for key in unknown]
            raise ValueError(f"Forecast path has no outturns: {details}.")

        panels = self.panels
        for key, panel_df in keys:
            panel_df = self._validate_panel_records(
                panel_df,
                panels[key],
                forecast=True,
                metric=metric,
                extra_ids=extra_ids,
            )
            forecast_options = {
                "extra_ids": extra_ids,
                "metric": metric,
                "compute_levels": compute_levels,
                "data_check": data_check,
            }
            if first_forecast_horizon is not _UNSET:
                forecast_options["first_forecast_horizon"] = first_forecast_horizon
            panels[key].add_forecasts(panel_df, **forecast_options)
        self._replace_panels(panels)
        if keys:
            self._extra_ids = extra_ids.copy()

    def iter_panels(self):
        """Yield active path keys and independent panel copies in insertion order."""
        for key, panel in self._active_panels(self._panels):
            yield key, panel.copy()

    def _tag(self, frame: pd.DataFrame, key: tuple[Any, ...]) -> pd.DataFrame:
        tagged = frame.copy()
        for identifier, value in reversed(list(zip(self._simulation_ids, key))):
            tagged.insert(0, identifier, value)
        return tagged

    def _combined(self, attribute: str) -> pd.DataFrame:
        frames = [self._tag(getattr(panel, attribute), key) for key, panel in self._panels.items()]
        if not frames:
            return pd.DataFrame(columns=self._simulation_ids)
        return pd.concat(frames, ignore_index=True)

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
        """Return a tagged table of estimates, running the analysis independently on each active path."""
        from forecast_evaluation.tests.accuracy import compute_accuracy_statistics
        from forecast_evaluation.tests.bias import bias_analysis
        from forecast_evaluation.tests.results import TestResult

        results = []
        path_metadata = []
        expected_paths = []
        contract = None
        if analysis is _draw_bias:
            contract = "simulation_bias"
        elif analysis in (compute_accuracy_statistics, bias_analysis):
            contract = analysis.__name__
        returns_test_result = None
        for key, panel in self.iter_panels():
            expected_paths.append(key)
            if contract and panel.df.empty:
                continue
            try:
                result = analysis(panel, **kwargs)
            except Exception as error:
                path = dict(zip(self._simulation_ids, key))
                raise RuntimeError(f"Analysis failed for simulation path {path}: {error}") from error
            if not isinstance(result, (TestResult, pd.DataFrame)):
                raise TypeError(f"Analysis must return a TestResult or DataFrame; path: {key}.")
            wrapped = isinstance(result, TestResult)
            if returns_test_result is not None and returns_test_result != wrapped:
                raise TypeError(f"Analysis must return the same result type on every path; path: {key}.")
            returns_test_result = wrapped
            if wrapped:
                path_metadata.append({"path": dict(zip(self._simulation_ids, key)), **copy.deepcopy(result._metadata)})
            frame = result.to_df() if wrapped else result
            if not frame.empty or contract is None:
                results.append(self._tag(frame, key))

        combined = pd.concat(results, ignore_index=True) if results else self._empty_evaluation(contract)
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
        from forecast_evaluation.tests.accuracy import compute_accuracy_statistics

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

    def _aggregate(self, result, *, across, contract_name, statistics=None, group_by=None):
        from forecast_evaluation.tests.results import TestResult

        if not isinstance(result, (TestResult, pd.DataFrame)):
            raise TypeError("Results must be a TestResult or DataFrame.")
        frame = result.to_df() if isinstance(result, TestResult) else result.copy()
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
        missing = [identifier for identifier in self._simulation_ids if identifier not in frame.columns]
        if missing:
            raise ValueError(f"Result is missing simulation identifier columns: {missing}.")
        if not frame.columns.is_unique:
            raise ValueError("Result column names must be unique.")
        if statistics is not None or group_by is not None:
            if statistics is None or group_by is None:
                raise ValueError("Explicit contracts require both statistics and group_by.")
            statistics = self._column_names(statistics, "statistics", allow_empty=False)
            dimensions = self._column_names(group_by, "group_by", allow_empty=True)
            contract_name = "explicit"
            metadata_columns = []
        else:
            if contract_name not in _RESULT_CONTRACTS:
                raise ValueError("Unknown automatic result contract; supply statistics and group_by.")
            contract = _RESULT_CONTRACTS[contract_name]
            statistics = contract["statistics"]
            identity_columns = (
                result._id_columns if isinstance(result, TestResult) else frame.attrs.get("id_columns", self.id_columns)
            )
            dimensions = list(dict.fromkeys(_RESULT_DIMENSIONS + (identity_columns or ["source"])))
            metadata_columns = list(contract["metadata"])
            if contract_name == "compute_accuracy_statistics" and "rmse_to_benchmark" in frame:
                statistics = [*statistics, "rmse_to_benchmark"]
                metadata_columns.append("rmse_benchmark")
        declared = self._simulation_ids + dimensions + statistics + metadata_columns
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
        if frame.duplicated(self._simulation_ids + dimensions).any():
            raise ValueError("Duplicate result rows for a simulation path and analysis combination.")
        for statistic in statistics:
            frame[statistic] = pd.to_numeric(frame[statistic], errors="raise").astype("float64")
            if np.isinf(frame[statistic]).any():
                raise ValueError(f"Statistic '{statistic}' contains infinite values.")

        retained_ids = [identifier for identifier in self._simulation_ids if identifier not in across_ids]
        group_columns = retained_ids + dimensions
        independent_draws = across_ids == ["draw"]
        expected = self._expected_coverage(frame, retained_ids)
        schema = dict.fromkeys(("n_paths", "n_draws", "n_paths_expected", "n_draws_expected"), "int64")
        accuracy = contract_name == "compute_accuracy_statistics"
        if accuracy:
            if frame["mse"].lt(0).any():
                raise ValueError("MSE cannot be negative.")
            schema["rmse"] = "float64"
        for statistic in statistics:
            schema.update(
                {f"{statistic}_{suffix}": "float64" for suffix in ["mean", "se", "sd", "p05", "median", "p95"]}
            )
            schema.update({f"{statistic}_n": "int64", f"{statistic}_n_missing": "int64"})
        coverage = "n_observations" in metadata_columns
        dates = [column for column in ("start_date", "end_date") if column in metadata_columns]
        if coverage:
            frame["n_observations"] = pd.to_numeric(frame["n_observations"], errors="raise")
            for column in dates:
                frame[column] = pd.to_datetime(frame[column])
            comparison = [identifier for identifier in self._simulation_ids if identifier != "draw"] + dimensions
            samples = frame.drop_duplicates([*comparison, "n_observations", *dates])
            mismatched = samples.loc[samples.duplicated(comparison)]
            if not mismatched.empty:
                row = mismatched.iloc[0]
                details = row[[*self._simulation_ids, *dimensions, "n_observations", *dates]].to_dict()
                raise ValueError(f"Draws must report matching observation counts and dates for each group: {details}.")
            schema.update({f"n_observations_{suffix}": "float64" for suffix in ("total", "min", "max")})
        schema.update({column: "datetime64[ns]" for column in dates})
        collisions = sorted(set(group_columns) & schema.keys())
        if collisions:
            raise ValueError(f"Grouping columns conflict with generated summary columns: {collisions}.")
        group_schema = {column: frame[column].dtype for column in group_columns}
        if contract_name != "explicit":
            group_schema.update({column: "int64" if column == "horizon" else "object" for column in dimensions})
        schema = {**group_schema, **schema}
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
            for column in statistics:
                values = group[column].dropna().to_numpy(dtype=float)
                count = len(values)
                deviation = np.std(values, ddof=1) if count > 1 else np.nan
                row[f"{column}_mean"] = np.mean(values) if count else np.nan
                row[f"{column}_se"] = deviation / np.sqrt(count) if independent_draws and count > 1 else np.nan
                row[f"{column}_sd"] = deviation
                for suffix, percentile in [("p05", 5), ("median", 50), ("p95", 95)]:
                    row[f"{column}_{suffix}"] = np.percentile(values, percentile) if count else np.nan
                row[f"{column}_n"] = count
                row[f"{column}_n_missing"] = row["n_paths_expected"] - count
            if accuracy:
                row["rmse"] = np.sqrt(row["mse_mean"])
            if coverage:
                counts = group["n_observations"]
                row["n_observations_total"] = counts.sum(min_count=1)
                row["n_observations_min"] = counts.min()
                row["n_observations_max"] = counts.max()
            for column in dates:
                values = group[column]
                row[column] = values.min() if column == "start_date" else values.max()
            rows.append(row)

        aggregated = pd.DataFrame(rows, columns=list(schema)).astype(schema)
        aggregated.attrs = {
            "contract": contract_name,
            "across": across_ids,
            "statistics": list(statistics),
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
            paths.update(key for key, _ in self._active_panels(self._panels))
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
        """Apply ordinary filters to every panel, including tagged custom filters."""
        panels = self.panels
        for key, panel in panels.items():
            panel_filter = None
            if custom_filter is not None:

                def panel_filter(frame, key=key, custom_filter=custom_filter):
                    tagged = self._tag(frame, key)
                    filtered = custom_filter(tagged)
                    return filtered.drop(columns=self._simulation_ids, errors="ignore")

            panel.filter(
                start_date=start_date,
                end_date=end_date,
                start_vintage=start_vintage,
                end_vintage=end_vintage,
                variables=variables,
                metrics=metrics,
                sources=sources,
                frequencies=frequencies,
                custom_filter=panel_filter,
            )
        self._replace_panels(panels, raw_changed=False)

    def clear_filter(self) -> None:
        """Restore every panel to its raw, unfiltered data."""
        panels = self.panels
        for panel in panels.values():
            panel.clear_filter()
        self._replace_panels(panels, raw_changed=False)

    def add_benchmarks(self, *args: Any, **kwargs: Any) -> None:
        """Add benchmark forecasts independently to every path."""
        panels = self.panels
        for panel in panels.values():
            panel.add_benchmarks(*args, **kwargs)
        self._replace_panels(panels)

    def create_pseudo_vintages(self, *args: Any, **kwargs: Any) -> None:
        """Create pseudo outturn vintages independently for every path."""
        panels = self.panels
        for panel in panels.values():
            panel.create_pseudo_vintages(*args, **kwargs)
        self._replace_panels(panels)

    def merge(self, other: "SimulationData") -> None:
        """Merge a collection with matching simulation IDs, settings and forecast identity columns."""
        if not isinstance(other, SimulationData):
            raise TypeError("Can only merge another SimulationData instance.")
        if self._simulation_ids != other._simulation_ids:
            raise ValueError("Cannot merge SimulationData instances with different simulation IDs.")
        if self._outturn_vintages != other._outturn_vintages:
            raise ValueError("Cannot merge SimulationData instances with different outturn_vintages settings.")
        if self._compute_levels != other._compute_levels:
            raise ValueError("Cannot merge SimulationData instances with different compute_levels settings.")
        if self.default_k != other.default_k:
            raise ValueError("Cannot merge SimulationData instances with different default_k settings.")
        if self._extra_ids is not None and other._extra_ids is not None and self._extra_ids != other._extra_ids:
            raise ValueError("Cannot merge SimulationData instances with different forecast extra_ids.")
        next_extra_ids = self._extra_ids
        if next_extra_ids is None and other._extra_ids is not None:
            next_extra_ids = other._extra_ids.copy()
        panels = self.panels
        for key, panel in other._panels.items():
            if key not in panels:
                panels[key] = panel.copy()
            else:
                self._validate_panel_records(panel._raw_outturns, panels[key], forecast=False)
                if not panel._raw_forecasts.empty:
                    self._validate_panel_records(
                        panel._raw_forecasts,
                        panels[key],
                        forecast=True,
                        extra_ids=other._extra_ids,
                    )
                panels[key].merge(panel, compute_levels=self._compute_levels)
                panels[key].clear_filter()
        self._replace_panels(panels)
        self._extra_ids = next_extra_ids

    def copy(self) -> "SimulationData":
        """Return an independent deep copy."""
        return copy.deepcopy(self)

    def __repr__(self) -> str:
        return self.df.__repr__()
