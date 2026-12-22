from collections.abc import Sequence

import numpy as np
import pandas as pd


def create_monte_carlo_data(
    draws: int = 2,
    scenarios: Sequence[str] = ("baseline", "shock"),
    periods: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Create seeded multi-path outturns for simulation tests.

    Each draw shares its innovations across scenarios, which makes the output
    suitable for paired scenario tests. Scenarios receive distinct deterministic
    drifts. Each path contains one realised value per date.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive integer")
    if type(periods) is not int or periods < 2:
        raise ValueError("periods must be an integer greater than one")
    scenarios = tuple(scenarios)
    if not scenarios or any(not isinstance(scenario, str) or not scenario.strip() for scenario in scenarios):
        raise ValueError("scenarios must contain non-empty labels")
    if len(scenarios) != len(set(scenarios)):
        raise ValueError("scenarios must contain unique labels")

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-03-31", periods=periods, freq="QE")
    rows = []
    for draw in range(draws):
        innovations = rng.normal(0, 1, periods)
        base_path = 100 + np.cumsum(0.5 + innovations)
        for scenario_index, scenario in enumerate(scenarios):
            path = base_path + scenario_index * 10
            for date, value in zip(dates, path, strict=True):
                rows.append(
                    dict(
                        draw=draw,
                        scenario=scenario,
                        date=date,
                        variable="y",
                        frequency="Q",
                        metric="levels",
                        value=value,
                    )
                )

    return pd.DataFrame(rows)
