"""Tests for the momentum baseline, run on small synthetic price tables (no downloads)."""
import numpy as np
import pandas as pd
import pytest

import baseline as B


def make_prices(daily_growth: dict[str, float], start="2023-01-02", periods=300) -> pd.DataFrame:
    """Prices that grow at a constant daily rate per ticker."""
    index = pd.bdate_range(start, periods=periods)
    steps = np.arange(periods)
    return pd.DataFrame({t: 100 * (1 + g) ** steps for t, g in daily_growth.items()}, index=index)


# Signals

def test_month_end_dates_picks_last_trading_day_of_each_month():
    index = pd.bdate_range("2024-01-01", "2024-03-31")
    result = B.month_end_dates(index)
    assert list(result) == list(pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"]))


def test_momentum_signal_matches_definition():
    prices = make_prices({"A": 0.001}, periods=60)
    lookback, skip = 20, 5
    mom = B.momentum_signal(prices, lookback, skip)
    t = 50
    expected = prices["A"].iloc[t - skip] / prices["A"].iloc[t - skip - lookback] - 1
    assert mom["A"].iloc[t] == pytest.approx(expected)
    assert mom["A"].iloc[: skip + lookback].isna().all()


def test_momentum_signal_ignores_prices_after_the_skip_window():
    prices = make_prices({"A": 0.001}, periods=60)
    lookback, skip, t = 20, 5, 50
    before = B.momentum_signal(prices, lookback, skip)["A"].iloc[t]
    changed = prices.copy()
    changed.iloc[t - skip + 1:, 0] *= 3  # change everything after day t - skip
    after = B.momentum_signal(changed, lookback, skip)["A"].iloc[t]
    assert after == pytest.approx(before)


def test_target_weights_hold_top_n_equally_and_only_at_month_ends():
    prices = make_prices({"A": 0.003, "B": 0.002, "C": 0.001, "D": -0.001})
    universe = ["A", "B", "C", "D"]
    W = B.target_weights(prices, universe, top_n=2, lookback=40, skip=5)

    month_ends = B.month_end_dates(prices.index)
    last = month_ends[-1]
    assert W.loc[last].to_dict() == {"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0}
    assert W.drop(index=month_ends).isna().all().all()
    assert (W.loc[month_ends].sum(axis=1) <= 1.0 + 1e-12).all()


def test_target_weights_go_to_cash_without_enough_history():
    prices = make_prices({"A": 0.003, "B": 0.002, "C": 0.001})
    W = B.target_weights(prices, ["A", "B", "C"], top_n=2, lookback=40, skip=5)
    first_month_end = B.month_end_dates(prices.index)[0]  # only ~21 days of data
    assert (W.loc[first_month_end] == 0.0).all()


def test_target_weights_go_to_cash_when_benchmark_is_below_its_average():
    prices = make_prices({"A": 0.003, "B": 0.002, "C": 0.001, "SPY": -0.002})
    W = B.target_weights(prices, ["A", "B", "C"], top_n=2, lookback=40, skip=5,
                         benchmark="SPY", trend_window=50)
    month_ends = B.month_end_dates(prices.index)
    assert (W.loc[month_ends] == 0.0).all().all()


# Backtest

def single_entry(prices: pd.DataFrame, ticker: str, row: int) -> pd.DataFrame:
    """Weights: fully in `ticker` from `row` on."""
    W = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    W.iloc[0] = 0.0
    W.iloc[row] = 0.0
    W.iloc[row, prices.columns.get_loc(ticker)] = 1.0
    return W


def test_backtest_delay_prevents_trading_on_the_decision_day_move():
    prices = make_prices({"A": 0.0}, periods=10)
    prices.iloc[6:, 0] = 110.0  # +10% between row 5 and row 6
    prices.iloc[7:, 0] = 121.0  # +10% between row 6 and row 7
    W = single_entry(prices, "A", row=5)  # decided at the close of row 5

    bt = B.backtest(prices, W, cost_bps=0, delay=2)
    assert bt["gross"].iloc[6] == 0.0  # the move right after the decision is not captured
    assert bt["gross"].iloc[7] == pytest.approx(0.10)  # position is live from row 7


def test_backtest_charges_costs_per_side_on_turnover():
    prices = make_prices({"A": 0.001}, periods=10)
    W = single_entry(prices, "A", row=2)
    bt = B.backtest(prices, W, cost_bps=20, delay=1)

    entry = 3
    assert bt["turnover"].iloc[entry] == pytest.approx(1.0)
    assert bt["net"].iloc[entry] == pytest.approx(bt["gross"].iloc[entry] - 20 / 1e4)
    assert bt["turnover"].drop(bt.index[entry]).sum() == pytest.approx(0.0)


# Metrics

def test_perf_stats_constant_return():
    r = 0.0005
    daily = pd.Series([r] * 252)
    stats = B.perf_stats(daily)
    assert stats["CAGR"] == pytest.approx((1 + r) ** 252 - 1)
    assert stats["MaxDD"] == pytest.approx(0.0)
    assert np.isnan(stats["Sharpe"])  # zero volatility


def test_perf_stats_sharpe_matches_definition():
    daily = pd.Series([0.01, -0.005, 0.002, 0.004] * 63)
    expected = daily.mean() / daily.std() * np.sqrt(252)
    assert B.perf_stats(daily)["Sharpe"] == pytest.approx(expected)


def test_perf_stats_sharpe_is_nan_for_a_strategy_in_cash():
    stats = B.perf_stats(pd.Series([0.0] * 252))
    assert stats["CAGR"] == pytest.approx(0.0)
    assert np.isnan(stats["Sharpe"])


def test_perf_stats_max_drawdown_and_turnover():
    daily = pd.Series([0.10, -0.50, 0.20])
    turnover = pd.Series([1.0, 0.0, 1.0])
    stats = B.perf_stats(daily, turnover)
    assert stats["MaxDD"] == pytest.approx(-0.5)
    assert stats["Turnover/yr"] == pytest.approx(2.0 / (3 / 252))


def test_run_end_to_end_on_synthetic_prices(monkeypatch):
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2020-01-01", periods=600)
    tickers = [f"S{i}" for i in range(12)] + ["SPY"]
    rets = rng.normal(0.0004, 0.015, size=(len(index), len(tickers)))
    prices = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=index, columns=tickers)
    monkeypatch.setattr(B.C, "BENCHMARK", "SPY")

    daily, table = B.run(prices)

    assert list(table.index) == [
        "Momentum (no costs)",
        "Momentum (with costs)",
        "Momentum + trend filter (with costs)",
        "Equal-weight universe",
        "Buy & hold SPY",
    ]
    assert table.loc["Momentum (with costs)", "CAGR"] < table.loc["Momentum (no costs)", "CAGR"]
    assert table.loc["Momentum (with costs)", "Turnover/yr"] > 0
    assert np.isnan(table.loc["Buy & hold SPY", "Turnover/yr"])
    assert daily.index[0] > index[0]  # comparison starts once the strategy holds stocks
