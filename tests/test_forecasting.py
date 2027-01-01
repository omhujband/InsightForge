"""Model selection, backtesting and the reliability rating."""
import numpy as np
import pandas as pd
import pytest

import analytics as A


def monthly(values) -> pd.Series:
    return pd.Series(np.asarray(values, float), index=pd.date_range("2018-01-01", periods=len(values), freq="MS"))


def test_forecast_shape_and_sensible_bounds():
    fdf, backtest = A.forecast(monthly(np.linspace(100, 1, 30)), 6, "MS", 12)
    assert len(fdf) == 6
    assert (fdf["yhat"] >= 0).all()  # the history was never negative
    assert (fdf["yhat_lower"] <= fdf["yhat"]).all() and (fdf["yhat"] <= fdf["yhat_upper"]).all()
    assert backtest["windows"] > 1


def test_backtest_never_trains_on_the_periods_it_scores():
    origins = A._backtest_origins(60, 6)
    assert max(origins) + 6 <= 60
    values = np.random.default_rng(0).normal(100, 9, 60)
    _, backtest = A.forecast(monthly(values), 6, "MS", 12)
    expected = np.mean([abs(values[o:o + 6] - values[o - 1]) for o in origins])
    assert backtest["scores"]["naive"]["mae"] == pytest.approx(expected)


def test_automatic_choice_has_the_lowest_error():
    months = np.arange(72)
    fdf, backtest = A.forecast(monthly(100 + months + 30 * np.sin(2 * np.pi * months / 12)), 6, "MS", 12)
    best = min(score["mae"] for score in backtest["scores"].values())
    assert backtest["scores"][fdf.attrs["model"]]["mae"] == best


@pytest.mark.parametrize("noise, rating", [(2, "High"), (70, "Low")])
def test_reliability_follows_how_noisy_the_data_is(noise, rating):
    series = monthly(np.abs(100 + np.random.default_rng(1).normal(0, noise, 48)))
    _, backtest = A.forecast(series, 6, "MS", 12)
    assert A.forecast_checks(series, 6, 12, backtest)["rating"] == rating
