"""Plot real-time uncertainty estimates from out-of-sample diagnostics."""

from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecast_evaluation.utils import clean_unique_id
from forecast_evaluation.visualisations.theme import create_themed_figure


def plot_oos_uncertainty(
    diagnostics,
    variable: str,
    horizons: Optional[Union[int, list[int]]] = None,
    sources: Optional[Union[str, list[str]]] = None,
    metric: Optional[str] = None,
    frequency: Optional[str] = None,
    return_plot: bool = False,
):
    """Plot estimated uncertainty scales over vintages, with one panel per horizon.

    Each line is one source, model, metric and frequency. Metric and frequency are added to the
    legend label only when they vary in the plotted data.

    Parameters
    ----------
    diagnostics : TestResult or pandas.DataFrame
        Out-of-sample error diagnostics.
    variable : str
        Variable to plot.
    horizons : int or list[int], optional
        Horizons to plot; all available horizons are used when omitted.
    sources : str or list[str], optional
        Sources to include.
    metric : str, optional
        Metric to include.
    frequency : str, optional
        Frequency to include.
    return_plot : bool, default=False
        Return the figure and axes instead of displaying the figure.

    Returns
    -------
    tuple or None
        Figure and axes when ``return_plot`` is true; otherwise ``None``.
    """
    if hasattr(diagnostics, "to_df"):
        diagnostics = diagnostics.to_df()
    if not isinstance(diagnostics, pd.DataFrame):
        raise TypeError("diagnostics must be a TestResult or pandas DataFrame")

    required = {"variable", "horizon", "vintage_date", "sigma", "status", "unique_id"}
    missing = required.difference(diagnostics.columns)
    if missing:
        raise ValueError(f"diagnostics missing required columns: {', '.join(sorted(missing))}")

    frame = diagnostics.copy()
    mask = frame["variable"] == variable
    if metric is not None:
        if "metric" not in frame.columns:
            raise ValueError("diagnostics missing required column for metric filter: metric")
        mask &= frame["metric"] == metric
    if frequency is not None:
        if "frequency" not in frame.columns:
            raise ValueError("diagnostics missing required column for frequency filter: frequency")
        mask &= frame["frequency"] == frequency
    if sources is not None:
        source_values = [sources] if isinstance(sources, str) else sources
        if "source" not in frame.columns:
            raise ValueError("diagnostics missing required column for source filter: source")
        mask &= frame["source"].isin(source_values)

    frame = frame.loc[mask].copy()
    frame = frame.loc[~frame["status"].astype(str).str.startswith("skipped")]
    frame["sigma"] = pd.to_numeric(frame["sigma"], errors="coerce")
    frame = frame.loc[np.isfinite(frame["sigma"])].copy()
    if frame.empty:
        raise ValueError(f"No finite uncertainty diagnostics available for variable {variable!r}")

    if horizons is None:
        horizons = sorted(frame["horizon"].unique())
    elif isinstance(horizons, int):
        horizons = [horizons]
    frame = frame.loc[frame["horizon"].isin(horizons)]
    if frame.empty:
        raise ValueError(
            f"No finite uncertainty diagnostics available for variable {variable!r} and horizons {horizons}"
        )

    frame["vintage_date"] = pd.to_datetime(frame["vintage_date"])
    group_columns = [column for column in ("source", "unique_id", "metric", "frequency") if column in frame.columns]
    varying = [
        column
        for column in ("metric", "frequency")
        if column in frame.columns and frame[column].nunique(dropna=False) > 1
    ]
    fig, axes = create_themed_figure(nrows=len(horizons), ncols=1, sharex=True)
    if len(horizons) == 1:
        axes = [axes]

    for index, horizon in enumerate(horizons):
        ax = axes[index]
        panel = frame.loc[frame["horizon"] == horizon]
        for series_key, series in panel.groupby(group_columns, sort=False, dropna=False):
            series = series.sort_values("vintage_date")
            key = dict(zip(group_columns, series_key if isinstance(series_key, tuple) else (series_key,)))
            readable_id = clean_unique_id(key["unique_id"])
            source = key.get("source")
            display_id = readable_id if source is None or source == readable_id else f"{source} / {readable_id}"
            if varying:
                display_id += f" ({', '.join(str(key[column]) for column in varying)})"
            ax.plot(series["vintage_date"], series["sigma"], marker="o", label=display_id)
        ax.set_title(f"Forecast Horizon = {horizon}")
        ax.set_xlabel("Vintage date")
        ax.set_ylabel("Estimated uncertainty scale")
        ax.grid(True, alpha=0.3)
        if not panel.empty:
            ax.legend()

    fig.suptitle(f"Out-of-sample uncertainty - {variable.upper()}")
    if return_plot:
        return fig, axes[0] if len(axes) == 1 else axes
    plt.show()
    return None
