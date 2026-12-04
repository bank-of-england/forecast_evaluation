import numpy as np
import pandas as pd
import pytest
import scipy.linalg as sla
import statsmodels.api as sm

from forecast_evaluation.density.oos_errors import (
    _abs_quantile_offsets,
    _ols_spread,
    _sur_spread,
    _sur_weights,
)

START = pd.Period("2010Q1", freq="Q")


def _period_end(period: pd.Period) -> pd.Timestamp:
    return period.end_time.normalize()


def _staircase(n_rounds: int, n_horizons: int, seed: int = 0, base: int = 0) -> pd.DataFrame:
    """Complete staircase over horizons base..base+n_horizons-1: round r's h-step error targets quarter r + h.

    Cells are kept while the target is at most the last round's base-horizon target.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for offset in range(n_horizons):
        h = base + offset
        for r in range(n_rounds - offset):
            rows.append(
                {
                    "vintage_date_forecast": (START + r).start_time + pd.Timedelta(days=40),
                    "date": _period_end(START + r + h),
                    "forecast_horizon": offset,
                    "target_minus_vintage": h,
                    "forecast_error": rng.normal(scale=1.0 + 0.3 * offset),
                }
            )
    return pd.DataFrame(rows)


def _ols_weights(horizons: np.ndarray) -> np.ndarray:
    X = (horizons[:, None] == np.unique(horizons)[None, :]).astype(float)
    return np.linalg.solve(X.T @ X, X.T)


def _layout(errors: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return errors["target_minus_vintage"].to_numpy(), errors["date"].to_numpy()


# Independent Knuppel (2014) AR(1) set-up, following the prototype notebook


def _knuppel_layout(n_rounds: int, n_steps: int) -> np.ndarray:
    """Rows (k, origin, target): n_rounds one-step errors, n_rounds - 1 two-step errors, ..., target = origin + k."""
    return np.array([(k, o, o + k) for k in range(1, n_steps + 1) for o in range(n_rounds - k + 1)])


def _shock_loadings(layout: np.ndarray, n_rounds: int, phi: float) -> np.ndarray:
    """Error for target T from origin o loads phi**(T - s) on shocks s in (o, T]."""
    A = np.zeros((len(layout), n_rounds))
    for row, (_, origin, target) in enumerate(layout):
        for s in range(origin + 1, target + 1):
            A[row, s - 1] = phi ** (target - s)
    return A


def _squared_error_covs(layout: np.ndarray, n_rounds: int, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """Full and same-target (SUR) covariance of squared errors: 2 (AA') o (AA')."""
    A = _shock_loadings(layout, n_rounds, phi)
    S = A @ A.T
    full = 2.0 * S * S
    same = layout[:, 2][:, None] == layout[:, 2][None, :]
    return full, np.where(same, full, 0.0)


def _gls_weights(X: np.ndarray, omega: np.ndarray) -> np.ndarray:
    omega_inv_x = sla.cho_solve(sla.cho_factor(omega), X)
    return np.linalg.solve(X.T @ omega_inv_x, omega_inv_x.T)


def test_ols_rmse_and_mae_scaled():
    errors = pd.DataFrame({"target_minus_vintage": [0, 0, 0, 1, 1], "forecast_error": [1.0, -2.0, 4.0, 3.0, 3.0]})

    rmse = _ols_spread(errors, scale="rmse").set_index("horizon")
    mae = _ols_spread(errors, scale="mae").set_index("horizon")

    assert list(rmse.columns) == ["n_errors", "bias", "sigma", "sigma_centred"]
    assert rmse["n_errors"].tolist() == [3, 2]
    assert rmse.loc[0, "bias"] == pytest.approx(1.0)
    assert rmse.loc[0, "sigma"] == pytest.approx(np.sqrt(7.0))
    assert rmse.loc[0, "sigma_centred"] == pytest.approx(np.sqrt(6.0))
    assert rmse.loc[1, "sigma"] == pytest.approx(3.0)
    assert rmse.loc[1, "sigma_centred"] == pytest.approx(0.0)

    scale = np.sqrt(np.pi / 2)
    assert mae.loc[0, "sigma"] == pytest.approx(7.0 / 3.0 * scale)
    assert mae.loc[0, "sigma_centred"] == pytest.approx(2.0 * scale)
    assert mae.loc[1, "sigma"] == pytest.approx(3.0 * scale)
    assert mae.loc[1, "sigma_centred"] == pytest.approx(0.0)


def test_ols_invalid_scale_raises():
    errors = pd.DataFrame({"target_minus_vintage": [0], "forecast_error": [1.0]})
    with pytest.raises(ValueError, match="scale"):
        _ols_spread(errors, scale="std")


def test_estimators_group_on_target_minus_vintage():
    # forecast_horizon disagrees with target_minus_vintage; point evaluation groups on the latter, cast to int
    errors = pd.DataFrame(
        {
            "forecast_horizon": [0, 0, 0, 0],
            "target_minus_vintage": [-1.0, -1.0, 2.0, 2.0],
            "forecast_error": [1.0, 3.0, 2.0, 2.0],
        }
    )

    ols = _ols_spread(errors, scale="rmse")
    offsets = _abs_quantile_offsets(errors, [0.25, 0.75])

    assert ols["horizon"].tolist() == [-1, 2]
    assert ols["horizon"].dtype.kind == "i"
    assert ols["n_errors"].tolist() == [2, 2]
    assert sorted(offsets["horizon"].unique()) == [-1, 2]
    assert offsets["horizon"].dtype.kind == "i"
    assert "forecast_horizon" not in ols.columns and "forecast_horizon" not in offsets.columns


def test_estimators_drop_missing_errors():
    errors = _staircase(4, 2)
    later = errors.iloc[[0, 1]].assign(
        vintage_date_forecast=errors["vintage_date_forecast"].max() + pd.Timedelta(days=91),
        forecast_error=np.nan,
    )
    with_missing = pd.concat([errors, later], ignore_index=True)
    quantiles = [0.1, 0.9]

    pd.testing.assert_frame_equal(_ols_spread(with_missing, scale="mae"), _ols_spread(errors, scale="mae"))
    assert _ols_spread(with_missing, scale="rmse")["n_errors"].tolist() == [4, 3]
    pd.testing.assert_frame_equal(_sur_spread(with_missing, n_rounds=4), _sur_spread(errors, n_rounds=4))
    assert (_sur_spread(with_missing, n_rounds=4)["status"] == "ok").all()
    pd.testing.assert_frame_equal(
        _abs_quantile_offsets(with_missing, quantiles), _abs_quantile_offsets(errors, quantiles)
    )


def test_sur_matches_hand_example():
    # z = (e2|1, e3|2, e4|3, e3|1, e4|2): nowcasts of targets 2..4, then one-step-ahead forecasts of 3 and 4
    horizons = np.array([0, 0, 0, 1, 1])
    targets = np.array([_period_end(START + t) for t in [0, 1, 2, 1, 2]])

    W = _sur_weights(horizons, targets)

    np.testing.assert_allclose(W[0], [1 / 3, 1 / 3, 1 / 3, 0, 0], atol=1e-12)
    np.testing.assert_allclose(W[1], [1 / 3, -1 / 6, -1 / 6, 1 / 2, 1 / 2], atol=1e-12)

    errors = _staircase(3, 2)
    z = errors["forecast_error"].to_numpy() ** 2
    result = _sur_spread(errors, n_rounds=3).set_index("horizon")
    assert (result["status"] == "ok").all()
    np.testing.assert_allclose(result["sigma"] ** 2, W @ z, atol=1e-12)
    bias = errors.groupby("target_minus_vintage")["forecast_error"].mean()
    np.testing.assert_allclose(result["sigma_centred"] ** 2, np.maximum(W @ z - bias**2, 0), atol=1e-12)


@pytest.mark.parametrize("base", [0, -1])
def test_sur_base_horizon_equals_ols(base):
    errors = _staircase(20, 13, base=base)

    sur = _sur_spread(errors, n_rounds=20).set_index("horizon")
    ols = _ols_spread(errors, scale="rmse").set_index("horizon")

    assert (sur["status"] == "ok").all()
    assert sur.loc[base, "sigma"] == pytest.approx(ols.loc[base, "sigma"], rel=1e-10)
    pd.testing.assert_series_equal(sur["n_errors"], ols["n_errors"])
    pd.testing.assert_series_equal(sur["bias"], ols["bias"])
    np.testing.assert_allclose(_sur_weights(*_layout(errors))[0], _ols_weights(_layout(errors)[0])[0], atol=1e-10)


def test_sur_backcast_staircase_matches_zero_based():
    zero = _staircase(20, 13, seed=5)
    backcast = _staircase(20, 13, seed=5, base=-1)

    np.testing.assert_allclose(_sur_weights(*_layout(backcast)), _sur_weights(*_layout(zero)), atol=1e-12)
    result = _sur_spread(backcast, n_rounds=20)
    expected = _sur_spread(zero, n_rounds=20)
    assert result["horizon"].tolist() == list(range(-1, 12))
    assert (result["status"] == "ok").all()
    pd.testing.assert_frame_equal(result.drop(columns="horizon"), expected.drop(columns="horizon"))


def test_sur_short_horizon_weights_sum_to_zero():
    errors = _staircase(20, 13)
    horizons, targets = _layout(errors)

    W = _sur_weights(horizons, targets)

    for h in range(13):
        own = horizons == h
        np.testing.assert_allclose(W[h, own], 1 / own.sum(), atol=1e-10)
        for other in range(13):
            if other != h:
                assert W[h, horizons == other].sum() == pytest.approx(0.0, abs=1e-10)


def test_sur_no_weight_on_longer_horizons():
    errors = _staircase(20, 13)
    horizons, targets = _layout(errors)

    W = _sur_weights(horizons, targets)

    longer = horizons[None, :] > np.arange(13)[:, None]
    assert np.abs(W[longer]).max() < 1e-10


def test_sur_matches_statsmodels_gls():
    errors = _staircase(20, 13)
    horizons, targets = _layout(errors)
    z = errors["forecast_error"].to_numpy() ** 2
    X = (horizons[:, None] == np.arange(13)[None, :]).astype(float)
    same = targets[:, None] == targets[None, :]
    omega = np.where(same, 2.0 * (np.minimum(horizons[:, None], horizons[None, :]) + 1.0) ** 2, 0.0)

    params = sm.GLS(z, X, sigma=omega).fit().params

    np.testing.assert_allclose(_sur_weights(horizons, targets) @ z, params, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("offset", [0, -1, 2])
@pytest.mark.parametrize("phi", [0.42, 0.9, 1.0])
def test_sur_weights_match_knuppel_gls_for_any_phi(phi, offset):
    n_rounds = 20
    layout = _knuppel_layout(n_rounds, 13)
    _, omega_sur = _squared_error_covs(layout, n_rounds, phi)
    X = (layout[:, [0]] == np.arange(1, 14)[None, :]).astype(float)

    # Knuppel's k-step error is the package's (k - 1)-step one, up to a constant horizon offset
    result = _sur_weights(layout[:, 0] - 1 + offset, layout[:, 2])

    np.testing.assert_allclose(result, _gls_weights(X, omega_sur), atol=1e-6)


@pytest.mark.parametrize(("n_rounds", "notebook"), [(20, 42.4), (40, 16.7)])
def test_sur_efficiency_matches_knuppel(n_rounds, notebook):
    # Analytic as in the prototype notebook: AR(1), phi = 0.42, 13-step horizon, 100 ln(sd_OLS / sd_SUR)
    layout = _knuppel_layout(n_rounds, 13)
    omega_full, _ = _squared_error_covs(layout, n_rounds, 0.42)
    horizons = layout[:, 0] - 1

    sd = {
        name: np.sqrt(np.diag(W @ omega_full @ W.T))[-1]
        for name, W in {"ols": _ols_weights(horizons), "sur": _sur_weights(horizons, layout[:, 2])}.items()
    }
    efficiency = 100 * np.log(sd["ols"] / sd["sur"])

    assert efficiency == pytest.approx(notebook, abs=0.1)
    # Knuppel (2014) reports gains above 40 at Q = 20 and above 15 at Q = 40
    assert efficiency > {20: 40, 40: 15}[n_rounds]


def test_sur_negative_falls_back_to_ols():
    errors = _staircase(3, 2)
    # The h=1 row weights (e3|2, e4|3) by -1/6: large nowcast errors there drive the SUR variance negative
    errors["forecast_error"] = [0.0, 10.0, 10.0, 0.1, 0.1]

    sur = _sur_spread(errors, n_rounds=3).set_index("horizon")
    ols = _ols_spread(errors, scale="rmse").set_index("horizon")

    assert sur["status"].tolist() == ["ok", "sur_negative_fallback_ols"]
    assert sur.loc[1, "sigma"] == pytest.approx(ols.loc[1, "sigma"])
    assert sur.loc[1, "sigma_centred"] == pytest.approx(ols.loc[1, "sigma_centred"])


@pytest.mark.parametrize(
    "case",
    ["missing_cell", "too_few_rounds", "missing_horizon", "gap_in_rounds", "too_many_horizons"],
)
def test_sur_incomplete_triangle_falls_back_to_ols(case):
    errors = _staircase(4, 3, base=-1)
    n_rounds = 4
    if case == "missing_cell":
        errors = errors.drop(index=errors.index[(errors["target_minus_vintage"] == 0)][1])
    elif case == "too_few_rounds":
        n_rounds = 5
    elif case == "missing_horizon":
        errors = errors[errors["target_minus_vintage"] != 0]
    elif case == "gap_in_rounds":
        # Drop the second round: four rounds remain but they are not consecutive
        errors = _staircase(5, 3, base=-1)
        errors = errors[errors["vintage_date_forecast"] != sorted(errors["vintage_date_forecast"].unique())[1]]
    else:
        # Horizons -1..3 span five steps, more than four rounds can hold
        errors = _staircase(4, 4, base=-1)
        extra = errors.iloc[[0]].assign(target_minus_vintage=3, date=_period_end(START + 3))
        errors = pd.concat([errors, extra])
    errors = errors.reset_index(drop=True)

    sur = _sur_spread(errors, n_rounds=n_rounds)
    ols = _ols_spread(errors, scale="rmse")

    assert (sur["status"] == "sur_incomplete_fallback_ols").all()
    pd.testing.assert_frame_equal(sur.drop(columns="status"), ols)


def test_sur_uses_most_recent_rounds():
    errors = _staircase(6, 2)
    recent_rounds = sorted(errors["vintage_date_forecast"].unique())[-3:]
    recent = errors[errors["vintage_date_forecast"].isin(recent_rounds)].reset_index(drop=True)
    # A cell whose target is beyond the last nowcast target lies outside the staircase and is ignored
    beyond = errors.iloc[[-1]].assign(vintage_date_forecast=recent_rounds[-1], date=_period_end(START + 6))

    result = _sur_spread(pd.concat([errors, beyond], ignore_index=True), n_rounds=3)
    expected = _sur_spread(recent, n_rounds=3)

    assert (result["status"] == "ok").all()
    pd.testing.assert_frame_equal(result, expected)


def test_sur_more_efficient_than_ols_under_unit_loadings():
    n_rounds, n_horizons = 20, 13
    errors = _staircase(n_rounds, n_horizons)
    horizons, targets = _layout(errors)
    # Error r loads on the unit shocks between its forecast round and its target, so errors share shocks
    shock = np.arange(n_rounds)[None, :]
    origin = np.concatenate([np.arange(n_rounds - h) for h in range(n_horizons)])
    loads = (shock >= origin[:, None]) & (shock <= (origin + horizons)[:, None])
    shocks = loads.astype(float)
    omega = 2.0 * (shocks @ shocks.T) ** 2

    sd = {
        name: np.sqrt(np.diag(W @ omega @ W.T))
        for name, W in {"ols": _ols_weights(horizons), "sur": _sur_weights(horizons, targets)}.items()
    }
    gain = 100 * np.log(sd["ols"] / sd["sur"])

    assert gain[0] == pytest.approx(0.0, abs=1e-8)
    assert (gain[1:] > 0).all()


def test_abs_quantile_offsets():
    errors = pd.DataFrame(
        {"target_minus_vintage": [0] * 5 + [1] * 2, "forecast_error": [-2.0, -1.0, 1.0, 2.0, 4.0, 1, 3]}
    )
    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]

    result = _abs_quantile_offsets(errors, quantiles)

    assert list(result.columns) == ["horizon", "quantile", "offset", "n_errors"]
    h0 = result[result["horizon"] == 0].set_index("quantile")
    # |e| sorted is 1, 1, 2, 2, 4: the median is 2 and the 90th percentile interpolates to 3.2
    np.testing.assert_allclose(h0["offset"], [-3.2, -2.0, 0.0, 2.0, 3.2])
    assert (h0["n_errors"] == 5).all()
    h1 = result[result["horizon"] == 1].set_index("quantile")
    np.testing.assert_allclose(h1["offset"], -h1["offset"].to_numpy()[::-1])
    assert h1.loc[0.5, "offset"] == 0.0
    assert h1.loc[0.75, "offset"] == pytest.approx(2.0)


def test_abs_quantile_offsets_empty():
    errors = pd.DataFrame({"target_minus_vintage": pd.Series(dtype=int), "forecast_error": pd.Series(dtype=float)})

    result = _abs_quantile_offsets(errors, [0.1, 0.9])

    assert result.empty
    assert list(result.columns) == ["horizon", "quantile", "offset", "n_errors"]
