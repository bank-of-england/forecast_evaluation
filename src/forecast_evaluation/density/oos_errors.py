"""Real-time densities from out-of-sample point forecast errors.

At each vintage V only errors observable at V are used: forecasts made before V whose outturns were
published by V. Its selected maturity follows the point-evaluation fallback rule. Within that
maturity only the latest observable release supplies the error for each forecast.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from forecast_evaluation.density.fitting import ForecastDistributions

_SERIES_KEYS = ["source", "unique_id", "variable", "metric", "frequency"]


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _resolve_k(k: int | None, data: Any) -> int:
    """Resolve ``k`` as point evaluation does: ``None`` falls back to ``data.default_k``."""
    if k is None:
        return int(data.default_k)
    if not _is_int(k):
        raise ValueError(f"k must be an integer or None, got {k!r}.")
    return int(k)


def _forecast_error_keys(df: pd.DataFrame) -> list[str]:
    return ["vintage_date_forecast", "date", *[c for c in _SERIES_KEYS if c in df.columns]]


def _select_one_release_per_forecast(errors: pd.DataFrame) -> pd.DataFrame:
    """Keep the latest eligible outturn release for each issued forecast."""
    keys = _forecast_error_keys(errors)
    if not errors.duplicated(keys).any():
        return errors

    release = errors["vintage_date_outturn"]
    latest = errors.groupby(keys, sort=False, dropna=False)["vintage_date_outturn"].transform("max")
    # When the data have no real-time vintages, the same identity still counts
    # once. Do not silently choose between conflicting records at one timestamp.
    errors = errors.loc[release.eq(latest) | (release.isna() & latest.isna())].drop_duplicates()
    if errors.duplicated(keys).any():
        raise ValueError("Conflicting matched rows for the same forecast and outturn release.")
    return errors


def _observable_release_rows(
    df: pd.DataFrame,
    vintage: pd.Timestamp | str,
    *,
    k: int,
    window: int | None = None,
    exclude: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    forecast_rounds: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Matched releases observable at V in each historical forecast's selected maturity.

    The optional sorted forecast calendar represents one series. The rolling
    boundary must not depend on whether a target eventually has an outturn.
    """
    if window is not None and (not _is_int(window) or window <= 0):
        raise ValueError(f"window must be a positive integer or None, got {window!r}.")
    vintage = pd.Timestamp(vintage)

    out = df[df["vintage_date_forecast"] < vintage]
    no_vintages = "latest_vintage" in out.columns and not out.empty and out["latest_vintage"].isna().all()

    if exclude is not None and not no_vintages and not out.empty and "latest_vintage" in out.columns:
        # Do not give the callback the all-time latest release, or redefine
        # it as the latest associated with a forecast surviving the window.
        # Compute target-level availability before filtering the training rows.
        by_target = ["date", *[c for c in _SERIES_KEYS if c in out.columns]]
        visible = out["vintage_date_outturn"].where(out["vintage_date_outturn"] <= vintage)
        latest = out.assign(_visible_release=visible).groupby(by_target, sort=False, dropna=False)
        out = out.assign(latest_vintage=latest["_visible_release"].transform("max"))

    if window is not None and not out.empty:
        if forecast_rounds is None:
            series = [c for c in _SERIES_KEYS if c in out.columns]
            recency = out.groupby(series, dropna=False)["vintage_date_forecast"].rank(method="dense", ascending=False)
            out = out[recency <= window]
        else:
            prior = forecast_rounds[forecast_rounds < vintage]
            out = out[out["vintage_date_forecast"].isin(prior[-window:])]

    if no_vintages and not out.empty:
        warnings.warn(
            "No outturn vintages available, so the real-time cut is approximate: it keeps targets with a "
            "target date before the vintage (the latest outturn may not have been published by then), and "
            "outturns are not real-time vintages.",
            UserWarning,
            stacklevel=2,
        )
        out = out[out["date"] < vintage]
    else:
        out = out[out["vintage_date_outturn"] <= vintage]

    if exclude is not None:
        out = exclude(out)

    if no_vintages or out.empty:
        return out

    # Match filter_k's fallback rule independently for each forecast, even when
    # the caller's exclusion removed different releases for different origins.
    keys = _forecast_error_keys(out)
    m = out["k"]
    grouped = out.assign(_lower_maturity=m.where(m <= k), _upper_maturity=m.where(m > k)).groupby(
        keys, sort=False, dropna=False
    )
    selected = grouped["_lower_maturity"].transform("max").fillna(grouped["_upper_maturity"].transform("min"))
    return out.loc[m.eq(selected)]


def _observable_errors(
    df: pd.DataFrame,
    vintage: pd.Timestamp | str,
    *,
    k: int,
    window: int | None = None,
    exclude: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Return a single selected outturn release for each observable error."""
    rows = _observable_release_rows(df, vintage, k=k, window=window, exclude=exclude)
    return _select_one_release_per_forecast(rows).reset_index(drop=True)


_SPREAD_COLUMNS = ["horizon", "n_errors", "bias", "sigma", "sigma_centred"]
_OFFSET_COLUMNS = ["horizon", "quantile", "offset", "n_errors"]


def _with_horizon(errors: pd.DataFrame) -> pd.DataFrame:
    """Keep finite errors and add the integer horizon used in point evaluation."""
    errors = errors.loc[np.isfinite(errors["forecast_error"].to_numpy(dtype=float, na_value=np.nan))]
    return errors.assign(horizon=errors["target_minus_vintage"].astype(int))


def _ols_spread(errors: pd.DataFrame, *, scale: str) -> pd.DataFrame:
    """Per-horizon sigma-equivalent spread with equal weights on each error.

    Parameters
    ----------
    errors : pd.DataFrame
        Errors for one series, with ``target_minus_vintage`` and ``forecast_error`` (outturn - forecast).
        Rows with non-finite errors are dropped.
    scale : {"rmse", "mae"}
        ``"rmse"``: sigma = sqrt(mean e^2). ``"mae"``: sigma = mean|e| * sqrt(pi/2), the normal
        sigma implied by the mean absolute error. ``sigma_centred`` applies the same rule around the bias.

    Returns
    -------
    pd.DataFrame
        One row per horizon (``target_minus_vintage``): horizon, n_errors, bias, sigma, sigma_centred.
    """
    if scale not in ("rmse", "mae"):
        raise ValueError(f"scale must be 'rmse' or 'mae', got {scale!r}.")
    rows = []
    for horizon, e in _with_horizon(errors).groupby("horizon")["forecast_error"]:
        e = e.to_numpy(dtype=float)
        bias = e.mean()
        if scale == "rmse":
            mse = np.mean(e**2)
            sigma, centred = np.sqrt(mse), np.sqrt(max(mse - bias**2, 0.0))
        else:
            sigma = np.mean(np.abs(e)) * np.sqrt(np.pi / 2)
            centred = np.mean(np.abs(e - bias)) * np.sqrt(np.pi / 2)
        rows.append((horizon, len(e), bias, sigma, centred))
    return pd.DataFrame(rows, columns=_SPREAD_COLUMNS)


def _sur_weights(horizons: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Knuppel (2014) SUR weights W = (X' Omega^-1 X)^-1 X' Omega^-1 on squared errors.

    X holds horizon dummies (columns in sorted horizon order). Omega is the SUR covariance of squared
    errors under unit shock loadings: counting horizons from the shortest one present (base), an h-step
    error sums h - base + 1 unit shocks, errors for the same target share min(h_i, h_j) - base + 1 of
    them, and Cov(e_i^2, e_j^2) = 2 Cov(e_i, e_j)^2 under normality. Errors for different targets get
    zero covariance.

    Parameters
    ----------
    horizons : np.ndarray
        Horizon (``target_minus_vintage``) of each error; may be negative for backcasts.
    targets : np.ndarray
        Target date of each error.

    Returns
    -------
    np.ndarray
        Array of shape (n_horizons, n_errors); row j gives the variance estimate for the j-th horizon.
    """
    horizons, targets = np.asarray(horizons), np.asarray(targets)
    X = (horizons[:, None] == np.unique(horizons)[None, :]).astype(float)
    shared = np.minimum(horizons[:, None], horizons[None, :]) - horizons.min() + 1.0
    omega = np.where(targets[:, None] == targets[None, :], 2.0 * shared**2, 0.0)
    omega_inv_x = cho_solve(cho_factor(omega), X)
    return np.linalg.solve(X.T @ omega_inv_x, omega_inv_x.T)


def _staircase_cells(errors: pd.DataFrame, rounds: np.ndarray) -> pd.DataFrame | None:
    """Errors forming the complete staircase over ``rounds``, or ``None`` if it is incomplete.

    ``errors`` carries ``horizon``. Horizons must be contiguous from the shortest present, base, to H with
    H - base < R. Round r's base-horizon error targets T_r, which must increase strictly; its h-step error
    must target T_{r+h-base} for every r + h - base < R. Cells targeting beyond T_{R-1} are ignored.
    """
    n_rounds = len(rounds)
    horizons = np.sort(errors["horizon"].unique())
    if len(horizons) == 0 or len(horizons) > n_rounds:
        return None
    base = horizons[0]
    if not np.array_equal(horizons, base + np.arange(len(horizons))):
        return None
    by_cell = errors.set_index(["vintage_date_forecast", "horizon"])
    if by_cell.index.has_duplicates:
        return None
    base_targets = by_cell["date"].reindex(pd.MultiIndex.from_arrays([rounds, np.full(n_rounds, base)]))
    targets = base_targets.to_numpy()
    if base_targets.isna().any() or not (np.diff(targets) > np.timedelta64(0, "ns")).all():
        return None
    steps = horizons - base
    round_idx = np.concatenate([np.arange(n_rounds - j) for j in steps])
    step_idx = np.concatenate([np.full(n_rounds - j, j) for j in steps])
    cells = pd.MultiIndex.from_arrays([rounds[round_idx], base + step_idx])
    if not (by_cell["date"].reindex(cells).to_numpy() == targets[round_idx + step_idx]).all():
        return None
    return by_cell.loc[cells].reset_index()


def _sur_spread(errors: pd.DataFrame, *, n_rounds: int) -> pd.DataFrame:
    """Per-horizon RMSE-type spread from Knuppel's (2014) SUR estimator on the recent-error staircase.

    Uses the most recent ``n_rounds`` forecast rounds. Falls back to OLS RMSE for every horizon if the
    staircase is incomplete, and for single horizons whose SUR variance is not positive.

    Parameters
    ----------
    errors : pd.DataFrame
        Errors for one series, with ``vintage_date_forecast``, ``date``, ``target_minus_vintage`` and
        ``forecast_error``. Rows with non-finite errors are dropped.
    n_rounds : int
        Number of recent forecast rounds R.

    Returns
    -------
    pd.DataFrame
        The ``_ols_spread`` columns plus ``status``: ``"ok"``, ``"sur_negative_fallback_ols"`` or
        ``"sur_incomplete_fallback_ols"``.
    """
    if not _is_int(n_rounds) or n_rounds <= 0:
        raise ValueError(f"n_rounds must be a positive integer, got {n_rounds!r}.")
    errors = _with_horizon(errors)
    rounds = np.sort(errors["vintage_date_forecast"].unique())[-n_rounds:]
    recent = errors[errors["vintage_date_forecast"].isin(rounds)]
    cells = _staircase_cells(recent, rounds) if len(rounds) == n_rounds else None
    if cells is None:
        return _ols_spread(recent, scale="rmse").assign(status="sur_incomplete_fallback_ols")

    out = _ols_spread(cells, scale="rmse")
    weights = _sur_weights(cells["horizon"].to_numpy(), cells["date"].to_numpy())
    sigma2 = weights @ cells["forecast_error"].to_numpy(dtype=float) ** 2
    ok = sigma2 > 0
    out["status"] = np.where(ok, "ok", "sur_negative_fallback_ols")
    out.loc[ok, "sigma"] = np.sqrt(sigma2[ok])
    out.loc[ok, "sigma_centred"] = np.sqrt(np.maximum(sigma2[ok] - out.loc[ok, "bias"] ** 2, 0.0))
    return out


def _abs_quantile_offsets(errors: pd.DataFrame, quantiles: Any) -> pd.DataFrame:
    """Symmetric quantile offsets from percentiles of absolute errors (RBA style).

    offset(q) = sign(q - 0.5) * quantile(|e|, |2q - 1|), so the bands are centred on the point forecast.

    Parameters
    ----------
    errors : pd.DataFrame
        Errors for one series, with ``target_minus_vintage`` and ``forecast_error``. Rows with non-finite
        errors are dropped.
    quantiles : array-like
        Quantile levels in (0, 1).

    Returns
    -------
    pd.DataFrame
        Long format: horizon, quantile, offset, n_errors. Empty (with these columns) if there are no errors.
    """
    q = np.asarray(quantiles, dtype=float)
    pieces = []
    for horizon, e in _with_horizon(errors).groupby("horizon")["forecast_error"]:
        abs_e = np.abs(e.to_numpy(dtype=float))
        offset = np.sign(q - 0.5) * np.quantile(abs_e, np.abs(2 * q - 1))
        pieces.append(pd.DataFrame({"horizon": horizon, "quantile": q, "offset": offset, "n_errors": len(e)}))
    if not pieces:
        return pd.DataFrame(columns=_OFFSET_COLUMNS)
    return pd.concat(pieces, ignore_index=True)


_FORECAST_KEYS = ["unique_id", "variable", "metric", "frequency"]
_ESTIMATE_KEYS = [*_FORECAST_KEYS, "vintage_date", "horizon"]
_ESTIMATE_COLUMNS = ["n_errors", "bias", "sigma", "sigma_centred", "status", "window_start", "window_end"]
_SUPPORT_COLUMNS = ["n_release_rows", "n_repeated_release_rows", "n_nonfinite_errors"]
_DIAGNOSTIC_COLUMNS = [*_ESTIMATE_KEYS, "n_errors", "bias", "sigma", "window_start", "window_end", "status"]


def _normal_quantiles(rows: pd.DataFrame, keys: list[str], levels: np.ndarray, offsets: pd.DataFrame | None):
    """Normal quantiles with loc = ``rows.loc`` and scale = ``rows.sigma``."""
    params = rows[keys].assign(loc=rows["loc"].to_numpy(), scale=rows["sigma"].to_numpy())
    return ForecastDistributions.from_params(params, "normal").to_quantile_grid(levels)


def _empirical_quantiles(rows: pd.DataFrame, keys: list[str], levels: np.ndarray, offsets: pd.DataFrame | None):
    """Point forecast plus the absolute-error quantile offsets of its horizon."""
    grid = rows.merge(offsets, on=_ESTIMATE_KEYS)
    return grid.assign(value=grid["value"] + grid["offset"])[[*keys, "quantile", "value"]]


# Maps the spread to quantile values: (rows, keys, levels, offsets) -> long table of keys, quantile, value.
_DISTRIBUTIONS = {"normal": _normal_quantiles, "empirical": _empirical_quantiles}


def _default_levels() -> np.ndarray:
    unit = ForecastDistributions.from_params(pd.DataFrame({"loc": [0.0], "scale": [1.0]}), "normal")
    return unit.to_quantile_grid()["quantile"].to_numpy()


def _resolve_levels(quantiles: Any) -> np.ndarray:
    if quantiles is None:
        return _default_levels()
    levels = np.asarray(quantiles, dtype=float).ravel()
    if levels.size == 0 or not np.all(np.isfinite(levels) & (levels > 0) & (levels < 1)):
        raise ValueError(f"quantiles must be a non-empty sequence of levels inside (0, 1), got {quantiles!r}.")
    return np.unique(np.round(np.append(levels, 0.5), 10))


def _check_options(
    *,
    window: Any,
    min_observations: Any,
    scale: str,
    estimator: str,
    distribution: str,
    centre: str,
    exclude: Any,
    source_suffix: Any,
) -> None:
    choices = {
        "scale": (scale, ("rmse", "mae")),
        "estimator": (estimator, ("ols", "sur")),
        "distribution": (distribution, tuple(_DISTRIBUTIONS)),
        "centre": (centre, ("point", "bias_corrected")),
    }
    for name, (value, allowed) in choices.items():
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {value!r}.")
    if not _is_int(min_observations) or min_observations <= 0:
        raise ValueError(f"min_observations must be a positive integer, got {min_observations!r}.")
    if window is not None and (not _is_int(window) or window <= 0):
        raise ValueError(f"window must be a positive integer or None, got {window!r}.")
    if exclude is not None and not callable(exclude):
        raise TypeError(f"exclude must be a callable DataFrame filter or None, got {exclude!r}.")
    if not isinstance(source_suffix, str) or not source_suffix.strip():
        raise ValueError(f"source_suffix must be a non-empty string, got {source_suffix!r}.")
    if estimator == "sur" and (scale != "rmse" or distribution != "normal" or window is None):
        raise ValueError(
            "estimator='sur' requires scale='rmse', distribution='normal' and an integer window "
            "(the number of recent forecast rounds)."
        )
    if distribution == "empirical" and (estimator != "ols" or centre != "point"):
        raise ValueError("distribution='empirical' requires estimator='ols' and centre='point'.")


def _release_support(candidates: pd.DataFrame, selected: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """Account for every selected-maturity release, independent of any estimator trimming."""

    def count(frame: pd.DataFrame) -> pd.Series:
        return frame.groupby(frame["target_minus_vintage"].astype(int)).size().rename_axis("horizon")

    n_rows = count(candidates)
    n_selected = count(selected).reindex(n_rows.index, fill_value=0)
    n_valid = count(valid).reindex(n_rows.index, fill_value=0)
    return pd.DataFrame(
        {
            "n_release_rows": n_rows,
            "n_repeated_release_rows": n_rows - n_selected,
            "n_nonfinite_errors": n_selected - n_valid,
        }
    ).reset_index()


def _estimates_at_vintage(
    series_errors: pd.DataFrame,
    vintage: pd.Timestamp,
    *,
    k: int,
    window: int | None,
    exclude: Callable[[pd.DataFrame], pd.DataFrame] | None,
    scale: str,
    estimator: str,
    distribution: str,
    levels: np.ndarray,
    forecast_rounds: pd.DatetimeIndex | None,
    include_support: bool,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Per-horizon spread (and, for ``"empirical"``, quantile offsets) from the errors observable at ``vintage``."""
    # SUR picks its own most recent ``window`` rounds among those with observable errors.
    candidates = _observable_release_rows(
        series_errors,
        vintage,
        k=k,
        window=None if estimator == "sur" else window,
        exclude=exclude,
        forecast_rounds=forecast_rounds,
    )
    selected = _select_one_release_per_forecast(candidates)
    errors = _with_horizon(selected)
    support = _release_support(candidates, selected, errors) if include_support else None
    if errors.empty:
        empty = pd.DataFrame(columns=["horizon", *_ESTIMATE_COLUMNS])
        return (empty if support is None else empty.merge(support, on="horizon", how="outer")), None

    if estimator == "sur":
        rounds = np.sort(errors["vintage_date_forecast"].unique())[-window:]
        errors = errors[errors["vintage_date_forecast"].isin(rounds)]
        spread = _sur_spread(errors, n_rounds=window)
    else:
        spread = _ols_spread(errors, scale=scale).assign(status="ok")

    bounds = errors.groupby("horizon")["vintage_date_forecast"].agg(window_start="min", window_end="max")
    spread = spread.merge(bounds.reset_index(), on="horizon", how="left")
    offsets = None
    if distribution == "empirical":
        offsets = _abs_quantile_offsets(errors, levels)[["horizon", "quantile", "offset"]]
    if support is not None:
        spread = spread.merge(support, on="horizon", how="outer")
    return spread, offsets


def add_density_from_oos_errors(
    data: Any,
    *,
    variables: str | list[str] | None = None,
    sources: str | list[str] | None = None,
    metric: str = "levels",
    frequency: str | list[str] | None = None,
    k: int | None = None,
    window: int | None = None,
    min_observations: int = 20,
    scale: str = "rmse",
    estimator: str = "ols",
    distribution: str = "normal",
    centre: str = "point",
    quantiles: Any = None,
    exclude: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    source_suffix: str = " oos",
    require_outturn_vintages: bool = False,
    include_support: bool = False,
) -> Any:
    """Add real-time densities around stored point forecasts, with spreads from past forecast errors.

    For each series (source and extra ids, variable, metric, frequency) and each forecast vintage V, only
    errors observable at V are used: forecasts made before V (``vintage_date_forecast < V``) whose outturns
    were published by V (``vintage_date_outturn <= V``). After this cutoff, use the greatest observable
    maturity no higher than ``k``, or the earliest later maturity if none is available, as in point
    evaluation. Within that maturity, only the latest eligible release contributes one error per
    issued forecast and target. A non-finite selected error does not contribute to the spread. A spread
    is estimated per horizon, keyed on ``target_minus_vintage`` as in point evaluation. It is mapped
    to quantiles around every point forecast of vintage V with that horizon. Densities are stored
    under each row's own ``forecast_horizon``.

    Densities are marginal: nothing is implied about the joint path across horizons or about path coverage.

    Parameters
    ----------
    data : DensityForecastData
        Data with point forecasts and outturns, modified in place. To densify a ``ForecastData``, construct a
        ``DensityForecastData`` and ``merge`` it in.
    variables, sources : str or list of str, optional
        Restrict to these variables or sources (``sources`` as in ``ForecastData.filter``). Default all.
    metric : {"levels", "pop", "yoy"}, default "levels"
        Metric of the point forecasts, errors and densities.
    frequency : {"Q", "M"} or list, optional
        Restrict to these frequencies. Default all.
    k : int, optional
        Outturn maturity, as in point evaluation (``filter_k`` with ``fill_k=True``, capped by what is
        published at V). None uses ``data.default_k``.
    window : int, optional
        Number of most recent forecast rounds before V whose errors are used, counted per series (quarterly:
        40 rounds = 10 years; monthly: 120 rounds = 10 years). For OLS, count rounds on the issued
        forecast calendar, even if a forecast never has an outturn. Longer horizons may have fewer
        errors. For SUR, count rounds among those with observable errors.
        None is expanding. Required for ``estimator="sur"``.
    min_observations : int, default 20
        Minimum number of distinct, finite forecast errors for a horizon; with fewer, no density is
        added (``skipped_min_obs``).
    scale : {"rmse", "mae"}, default "rmse"
        Spread of the normal: RMSE, or MAE x sqrt(pi/2).
    estimator : {"ols", "sur"}, default "ols"
        ``"ols"`` weights the errors of a horizon equally. ``"sur"`` is Knuppel's (2014) SUR estimator on
        the complete staircase of the most recent ``window`` rounds; it requires ``scale="rmse"`` and
        ``distribution="normal"``, and falls back to OLS RMSE if the staircase is incomplete (e.g. holes
        left by ``exclude`` within the window) or a SUR variance is not positive.
    distribution : {"normal", "empirical"}, default "normal"
        ``"normal"``: loc + sigma * z(q). ``"empirical"`` (RBA style): point + sign(q - 0.5) times the
        |2q - 1| quantile of the absolute errors; requires ``estimator="ols"`` and ``centre="point"``.
    centre : {"point", "bias_corrected"}, default "point"
        ``"bias_corrected"`` shifts the centre by the mean error and uses the spread around it.
    quantiles : sequence of float, optional
        Levels in (0, 1); 0.5 is always added. Default 0.01, 0.02, ..., 0.99.
    exclude : callable, optional
        DataFrame filter applied to the observable errors, e.g. ``covid_filter``.
    source_suffix : str, default " oos"
        Appended to each source to name the density source, so it never collides with an existing density
        source of the same name. Densities already stored under that name with identical values are
        dropped as duplicates; different values raise.
    require_outturn_vintages : bool, default False
        Refuse selected outturn data with missing release dates instead of using the approximate
        target-date cutoff. This checks stored dates, not their provenance or time resolution.
    include_support : bool, default False
        Append counts of eligible release rows, repeated rows within the selected maturity, and
        selected non-finite errors. For SUR these counts precede its recent-error and staircase
        selection. ``n_errors`` remains the number used by the spread diagnostic (not a measure
        of statistically independent errors).

    Returns
    -------
    TestResult
        One row per (source, unique_id, variable, metric, frequency, vintage_date, horizon) attempted:
        ``n_errors``, ``bias``, ``sigma`` (the normal scale used; for ``"empirical"`` the ``scale``
        spread), ``window_start`` and ``window_end`` (first and last forecast round of the errors) and
        ``status``: ``ok``, ``skipped_min_obs``, ``skipped_zero_spread``, ``sur_incomplete_fallback_ols``
        or ``sur_negative_fallback_ols``.
    """
    # Imported here: the data package imports density, so module-level imports would be circular.
    from forecast_evaluation.data.DensityForecastData import DensityForecastData
    from forecast_evaluation.data.utils import compute_target_minus_vintage, filter_tables
    from forecast_evaluation.tests.results import TestResult

    if not isinstance(data, DensityForecastData):
        raise TypeError(
            f"data must be a DensityForecastData, got {type(data).__name__}. Construct a DensityForecastData "
            "and merge the ForecastData into it."
        )
    for name, value in {
        "require_outturn_vintages": require_outturn_vintages,
        "include_support": include_support,
    }.items():
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a boolean, got {value!r}.")
    k = _resolve_k(k, data)
    _check_options(
        window=window,
        min_observations=min_observations,
        scale=scale,
        estimator=estimator,
        distribution=distribution,
        centre=centre,
        exclude=exclude,
        source_suffix=source_suffix,
    )
    levels = _resolve_levels(quantiles)

    criteria = {"variables": variables, "metrics": [metric], "sources": sources, "frequencies": frequency}
    if require_outturn_vintages:
        message = "Real-time densities require dated outturn releases when require_outturn_vintages=True."
        if not data.outturn_vintages:
            raise ValueError(message)
        # Check before the matched table can silently discard rows with NaT.
        outturns = data.outturns
        if not outturns.empty:
            relevant = filter_tables(outturns, **{**criteria, "sources": None})
            if "vintage_date" not in relevant.columns or relevant["vintage_date"].isna().any():
                raise ValueError(message)
    data._require_point_forecasts()
    forecasts = filter_tables(data.forecasts, **criteria) if not data.forecasts.empty else data.forecasts
    if forecasts.empty:
        raise ValueError(f"No point forecasts match the requested filters: {criteria}.")
    matched = filter_tables(data.df, **criteria) if not data.df.empty else data.df
    if "target_minus_vintage" not in forecasts.columns:
        forecasts = compute_target_minus_vintage(forecasts)
    forecasts = forecasts.assign(horizon=forecasts["target_minus_vintage"].astype(int))
    calendars = (
        {
            key: pd.DatetimeIndex(series["vintage_date"].unique()).sort_values()
            for key, series in forecasts.groupby(_FORECAST_KEYS, sort=False)
        }
        if window is not None and estimator == "ols"
        else {}
    )
    # Density storage drops negative forecast horizons, so don't estimate or report them.
    forecasts = forecasts[forecasts["forecast_horizon"] >= 0]

    errors_by_series = dict(tuple(matched.groupby(_FORECAST_KEYS, sort=False))) if not matched.empty else {}
    estimates, offsets = [], []
    for key, series in forecasts.groupby(_FORECAST_KEYS, sort=False):
        series_errors = errors_by_series.get(key)
        if series_errors is None:
            continue
        for vintage in series["vintage_date"].unique():
            spread, offset = _estimates_at_vintage(
                series_errors,
                vintage,
                k=k,
                window=window,
                exclude=exclude,
                scale=scale,
                estimator=estimator,
                distribution=distribution,
                levels=levels,
                forecast_rounds=calendars.get(key),
                include_support=include_support,
            )
            if spread.empty:
                continue
            ids = {**dict(zip(_FORECAST_KEYS, key)), "vintage_date": vintage}
            estimates.append(spread.assign(**ids))
            if offset is not None:
                offsets.append(offset.assign(**ids))

    diag = forecasts[_ESTIMATE_KEYS].drop_duplicates().reset_index(drop=True)
    if estimates:
        diag = diag.merge(pd.concat(estimates, ignore_index=True), on=_ESTIMATE_KEYS, how="left")
    else:
        columns = [*_ESTIMATE_COLUMNS, *(_SUPPORT_COLUMNS if include_support else [])]
        diag = diag.assign(**{c: np.nan for c in columns})
    n_errors = diag["n_errors"].fillna(0).astype(int)
    sigma = (diag["sigma_centred"] if centre == "bias_corrected" else diag["sigma"]).astype(float)
    diag = diag.assign(
        n_errors=n_errors,
        sigma=sigma,
        status=np.select(
            [n_errors < min_observations, ~(sigma > 0)],
            ["skipped_min_obs", "skipped_zero_spread"],
            default=diag["status"].astype(object),
        ),
    )

    keys = ["date", "vintage_date", "variable", "frequency", "metric", "source", *data._extra_ids, "forecast_horizon"]
    ok = diag.loc[~diag["status"].str.startswith("skipped"), [*_ESTIMATE_KEYS, "bias", "sigma"]]
    rows = forecasts.merge(ok, on=_ESTIMATE_KEYS)
    rows = rows.assign(
        source=rows["source"].astype(str) + source_suffix,
        loc=rows["value"] + (rows["bias"] if centre == "bias_corrected" else 0.0),
    )
    if rows.empty:
        warnings.warn(
            "No densities were added: every forecast was skipped (see the status column).", UserWarning, stacklevel=2
        )
    else:
        offsets = pd.concat(offsets, ignore_index=True) if offsets else None
        grid = _DISTRIBUTIONS[distribution](rows, keys, levels, offsets)
        data.add_density_forecasts(grid, extra_ids=data._extra_ids, metric=metric, data_check=False)

    columns = list(_DIAGNOSTIC_COLUMNS)
    if include_support:
        diag[_SUPPORT_COLUMNS] = diag[_SUPPORT_COLUMNS].fillna(0).astype(int)
        columns.extend(_SUPPORT_COLUMNS)
    diag = diag[columns].sort_values(_ESTIMATE_KEYS).reset_index(drop=True)
    metadata = {
        "test_name": "add_density_from_oos_errors",
        "parameters": {
            "k": k,
            "window": window,
            "min_observations": min_observations,
            "scale": scale,
            "estimator": estimator,
            "distribution": distribution,
            "centre": centre,
            "exclude": exclude is not None,
            "source_suffix": source_suffix,
        },
        "filters": {"source": sources, "variable": variables, "metric": metric, "frequency": frequency},
        "date_range": (diag["vintage_date"].min(), diag["vintage_date"].max()),
    }
    if require_outturn_vintages or include_support:
        metadata["parameters"].update(
            require_outturn_vintages=require_outturn_vintages, include_support=include_support
        )
    return TestResult(diag, data.id_columns, metadata)
