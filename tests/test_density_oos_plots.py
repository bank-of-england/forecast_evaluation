import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import forecast_evaluation as fe


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _diagnostics():
    return pd.DataFrame(
        [
            {
                "variable": "cpi",
                "source": source,
                "unique_id": "model",
                "metric": "yoy",
                "frequency": "Q",
                "vintage_date": vintage_date,
                "horizon": horizon,
                "sigma": sigma,
                "status": status,
            }
            for source, horizon, sigma, status, vintage_date in [
                ("main", 1, 0.8, "ok", "2020-03-31"),
                ("main", 1, 0.9, "sur_incomplete_fallback_ols", "2020-06-30"),
                ("main", 1, 1.0, "skipped_min_obs", "2020-09-30"),
                ("main", 1, float("nan"), "ok", "2020-12-31"),
                ("alt", 1, 1.1, "ok", "2020-03-31"),
                ("main", 2, 1.2, "ok", "2020-03-31"),
            ]
        ]
    )


def test_plot_oos_uncertainty_returns_figure():
    fig, axes = fe.plot_oos_uncertainty(_diagnostics(), variable="cpi", horizons=1, return_plot=True)

    assert fig is not None
    assert axes.get_title() == "Forecast Horizon = 1"
    assert axes.get_ylabel() == "Estimated uncertainty scale"
    assert len(axes.lines) == 2
    assert [line.get_label() for line in axes.lines] == ["main / model", "alt / model"]
    assert list(axes.lines[0].get_ydata()) == [0.8, 0.9]


def test_plot_oos_uncertainty_filters_horizons():
    fig, axes = fe.plot_oos_uncertainty(_diagnostics(), variable="cpi", horizons=[2], return_plot=True)

    assert axes.get_title() == "Forecast Horizon = 2"
    assert list(axes.lines[0].get_ydata()) == [1.2]


def test_plot_oos_uncertainty_filters_sources():
    _, axes = fe.plot_oos_uncertainty(_diagnostics(), variable="cpi", horizons=1, sources="alt", return_plot=True)

    assert [line.get_label() for line in axes.lines] == ["alt / model"]


def test_plot_oos_uncertainty_excludes_skipped_but_keeps_fallback():
    _, axes = fe.plot_oos_uncertainty(_diagnostics(), variable="cpi", horizons=1, return_plot=True)

    series = {line.get_label(): list(line.get_ydata()) for line in axes.lines}
    assert series["main / model"] == [0.8, 0.9]
    assert all(1.0 not in values for values in series.values())


def test_plot_oos_uncertainty_labels_source_once_when_it_matches_cleaned_unique_id():
    diagnostics = _diagnostics().loc[lambda df: (df["source"] == "main") & (df["horizon"] == 1)]
    diagnostics = diagnostics.assign(unique_id="main + + ")

    _, axes = fe.plot_oos_uncertainty(diagnostics, variable="cpi", horizons=1, return_plot=True)

    assert [line.get_label() for line in axes.lines] == ["main"]


def test_plot_oos_uncertainty_labels_source_and_id_when_they_differ():
    _, axes = fe.plot_oos_uncertainty(_diagnostics(), variable="cpi", horizons=1, sources="main", return_plot=True)

    assert [line.get_label() for line in axes.lines] == ["main / model"]


def test_plot_oos_uncertainty_labels_cleaned_id_without_source_column():
    diagnostics = _diagnostics().loc[lambda df: df["source"] == "main"].drop(columns="source")
    diagnostics = diagnostics.assign(unique_id="model + ")

    _, axes = fe.plot_oos_uncertainty(diagnostics, variable="cpi", horizons=1, return_plot=True)

    assert [line.get_label() for line in axes.lines] == ["model"]


def _mixed_diagnostics(rows):
    return pd.DataFrame(
        [
            {
                "variable": "cpi",
                "source": "main",
                "unique_id": "model",
                "metric": metric,
                "frequency": frequency,
                "vintage_date": vintage_date,
                "horizon": 1,
                "sigma": sigma,
                "status": "ok",
            }
            for metric, frequency, vintage_date, sigma in rows
        ]
    )


def test_plot_oos_uncertainty_separates_metrics_with_same_source_and_id():
    diagnostics = _mixed_diagnostics(
        [
            ("yoy", "Q", "2020-03-31", 0.8),
            ("level", "Q", "2020-03-31", 8.0),
            ("yoy", "Q", "2020-06-30", 0.9),
            ("level", "Q", "2020-06-30", 9.0),
        ]
    )

    _, axes = fe.plot_oos_uncertainty(diagnostics, variable="cpi", horizons=1, return_plot=True)

    series = {line.get_label(): list(line.get_ydata()) for line in axes.lines}
    assert series == {"main / model (yoy)": [0.8, 0.9], "main / model (level)": [8.0, 9.0]}


def test_plot_oos_uncertainty_separates_frequencies_with_same_source_and_id():
    diagnostics = _mixed_diagnostics(
        [
            ("yoy", "Q", "2020-03-31", 0.8),
            ("yoy", "Q", "2020-06-30", 0.9),
            ("yoy", "Y", "2020-12-31", 1.5),
        ]
    )

    _, axes = fe.plot_oos_uncertainty(diagnostics, variable="cpi", horizons=1, return_plot=True)

    series = {line.get_label(): list(line.get_ydata()) for line in axes.lines}
    assert series == {"main / model (Q)": [0.8, 0.9], "main / model (Y)": [1.5]}


def test_plot_oos_uncertainty_without_metric_frequency_columns():
    diagnostics = _diagnostics().drop(columns=["metric", "frequency"])

    _, axes = fe.plot_oos_uncertainty(diagnostics, variable="cpi", horizons=1, return_plot=True)

    assert [line.get_label() for line in axes.lines] == ["main / model", "alt / model"]


def test_plot_oos_uncertainty_requires_source_column_when_filtering_sources():
    diagnostics = _diagnostics().drop(columns="source")

    with pytest.raises(ValueError, match="source"):
        fe.plot_oos_uncertainty(diagnostics, variable="cpi", sources="main", return_plot=True)
