"""Real-time densities from out-of-sample point forecast errors.

At each vintage V only errors observable at V are used: forecasts made before V whose outturns were
published by V. The truth for each target then follows point evaluation exactly, via ``filter_k``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from forecast_evaluation.utils import filter_k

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


def _observable_errors(
    df: pd.DataFrame,
    vintage: pd.Timestamp | str,
    *,
    k: int,
    window: int | None = None,
    exclude: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Select the forecast errors observable at ``vintage``, one row per (forecast round, target, series).

    Rows are cut to ``vintage_date_forecast < vintage`` and ``vintage_date_outturn <= vintage`` before
    ``filter_k``, so its fallback (largest available k at or below ``k``) never looks beyond
    ``vintage``. Without outturn vintages the cut uses ``date < vintage`` instead and warns.

    Parameters
    ----------
    df : pd.DataFrame
        Matched table in the shape of ``ForecastData.df``.
    vintage : pd.Timestamp or str
        Real-time vintage V.
    k : int
        Outturn maturity, as in ``filter_k`` with ``fill_k=True``.
    window : int, optional
        Number of most recent forecast rounds before ``vintage`` kept per series, counted on the
        calendar of forecast rounds before the outturn cut and ``exclude`` (quarterly: 40 rounds =
        10 years; monthly: 120). Unlike ``rolling_analysis``, rounds are counted per series rather
        than globally. Longer horizons have fewer observable errors than ``window``. ``None`` is
        expanding.
    exclude : callable, optional
        DataFrame filter applied after the cut, e.g. ``covid_filter``.

    Returns
    -------
    pd.DataFrame
        Selected rows with all original columns and a fresh index.
    """
    if window is not None and (not _is_int(window) or window <= 0):
        raise ValueError(f"window must be a positive integer or None, got {window!r}.")
    vintage = pd.Timestamp(vintage)

    out = df[df["vintage_date_forecast"] < vintage]

    if window is not None and not out.empty:
        series = [c for c in _SERIES_KEYS if c in out.columns]
        recency = out.groupby(series, dropna=False)["vintage_date_forecast"].rank(method="dense", ascending=False)
        out = out[recency <= window]

    no_vintages = "latest_vintage" in out.columns and not out.empty and out["latest_vintage"].isna().all()
    if no_vintages:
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

    return filter_k(out, k).reset_index(drop=True)


_SPREAD_COLUMNS = ["horizon", "n_errors", "bias", "sigma", "sigma_centred"]
_OFFSET_COLUMNS = ["horizon", "quantile", "offset", "n_errors"]


def _with_horizon(errors: pd.DataFrame) -> pd.DataFrame:
    """Drop missing errors and add ``horizon`` = ``target_minus_vintage`` as an int, as point evaluation does."""
    errors = errors.dropna(subset=["forecast_error"])
    return errors.assign(horizon=errors["target_minus_vintage"].astype(int))


def _ols_spread(errors: pd.DataFrame, *, scale: str) -> pd.DataFrame:
    """Per-horizon sigma-equivalent spread with equal weights on each error.

    Parameters
    ----------
    errors : pd.DataFrame
        Errors for one series, with ``target_minus_vintage`` and ``forecast_error`` (outturn - forecast).
        Rows with a missing error are dropped.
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
        ``forecast_error``. Rows with a missing error are dropped.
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
        Errors for one series, with ``target_minus_vintage`` and ``forecast_error``. Rows with a missing
        error are dropped.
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
