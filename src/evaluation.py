"""Publication-grade performance metrics, XIRR, rolling cohort win-rate, and bootstrap tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.backtest import BacktestResult, run_single_asset_dca


def compute_xirr(cash_flows: list[tuple[pd.Timestamp, float]]) -> float:
    """Compute exact Money-Weighted Annualized Return (XIRR) via Brent's method."""
    if len(cash_flows) < 2:
        return np.nan

    t0 = cash_flows[0][0]
    years = np.array([(d - t0).days / 365.25 for d, _ in cash_flows], dtype=float)
    amounts = np.array([a for _, a in cash_flows], dtype=float)

    if years[-1] <= 0.0 or not (np.any(amounts < 0) and np.any(amounts > 0)):
        return np.nan

    def npv(rate: float) -> float:
        return float(np.sum(amounts / np.power(1.0 + rate, years)))

    try:
        return float(brentq(npv, -0.95, 5.0, maxiter=200))
    except ValueError:
        return np.nan


def compute_max_drawdown(index_series: pd.Series) -> float:
    running_max = index_series.cummax()
    dd = index_series / running_max - 1.0
    return float(dd.min())


def evaluate_backtest(result: BacktestResult) -> dict[str, float | str]:
    """Compute complete return, risk, risk-adjusted, and cost metrics."""
    ec = result.equity_curve
    twr_ret = ec["twr_ret"]
    rf_daily = ec["rf_daily"]
    twr_idx = ec["twr_index"]

    n_days = len(ec)
    n_years = (ec.index[-1] - ec.index[0]).days / 365.25

    final_wealth = float(ec["nav"].iloc[-1])
    total_invested = result.total_invested
    net_profit = final_wealth - total_invested
    profit_pct = net_profit / total_invested if total_invested > 0 else np.nan
    xirr = compute_xirr(result.cash_flows)

    twr_cagr = float(twr_idx.iloc[-1] ** (1.0 / n_years) - 1.0) if n_years > 0 else np.nan
    ann_vol = float(twr_ret.std(ddof=1) * np.sqrt(252.0))

    excess = twr_ret - rf_daily
    excess_std = float(excess.std(ddof=1))
    sharpe = float((excess.mean() / excess_std) * np.sqrt(252.0)) if excess_std > 1e-12 else np.nan

    downside = excess.where(excess < 0.0, 0.0)
    downside_std = float(np.sqrt((downside**2).mean()))
    sortino = float((excess.mean() / downside_std) * np.sqrt(252.0)) if downside_std > 1e-12 else np.nan

    mdd = compute_max_drawdown(twr_idx)
    calmar = float(twr_cagr / abs(mdd)) if abs(mdd) > 1e-12 else np.nan

    avg_nav = float(ec["nav"].mean())
    ann_turnover = (
        float((result.total_traded_notional / max(avg_nav, 1e-8)) / max(n_years, 1e-8))
        if n_days > 1
        else 0.0
    )

    return {
        "Strategy": result.name,
        "Asset": result.asset,
        "Mode": result.mode,
        "Total_Invested": total_invested,
        "Final_Wealth": final_wealth,
        "Profit_Pct": profit_pct * 100.0,
        "XIRR_Pct": xirr * 100.0,
        "TWR_CAGR_Pct": twr_cagr * 100.0,
        "Ann_Vol_Pct": ann_vol * 100.0,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max_DD_Pct": mdd * 100.0,
        "Calmar": calmar,
        "Avg_Equity_W_Pct": float(ec["equity_weight"].mean() * 100.0),
        "Ann_Turnover": ann_turnover,
        "Total_Fees": result.total_fees,
    }


def rolling_cohort_win_rate(
    df: pd.DataFrame,
    strategy_signal: pd.Series,
    strategy_name: str,
    asset: str,
    mode: str = "tactical",
    horizon_years: int = 5,
    start_date: str = "2006-01-01",
    end_date: str = "2025-12-30",
    fee_bps: float = 10.0,
    rebalance_freq: str = "monthly",
    rebalance_threshold: float = 0.05,
    step_months: int = 3,
) -> dict[str, float | int | str]:
    """Evaluate win-rate across rolling cohort start dates vs. Vanilla DCA."""
    sub = df.loc[pd.Timestamp(start_date) : pd.Timestamp(end_date)]
    month_starts = sub.index.to_period("M").unique()
    dca_signal = pd.Series(1.0, index=df.index)

    wealth_wins = 0
    sharpe_wins = 0
    mdd_wins = 0
    excess_xirrs: list[float] = []
    mdd_diffs: list[float] = []

    for idx in range(0, len(month_starts), step_months):
        st = month_starts[idx].to_timestamp()
        en = st + pd.DateOffset(years=horizon_years)
        if en > sub.index[-1]:
            break

        res_dca = run_single_asset_dca(
            df,
            dca_signal,
            name="Vanilla DCA",
            asset=asset,
            mode="buy_only",
            fee_bps=fee_bps,
            rebalance_freq="monthly",
            start_date=st,
            end_date=en,
        )
        res_strat = run_single_asset_dca(
            df,
            strategy_signal,
            name=strategy_name,
            asset=asset,
            mode=mode,
            fee_bps=fee_bps,
            rebalance_freq=rebalance_freq,
            rebalance_threshold=rebalance_threshold,
            start_date=st,
            end_date=en,
        )

        m_dca = evaluate_backtest(res_dca)
        m_strat = evaluate_backtest(res_strat)

        if m_strat["Final_Wealth"] > m_dca["Final_Wealth"]:
            wealth_wins += 1
        if m_strat["Sharpe"] > m_dca["Sharpe"]:
            sharpe_wins += 1
        if m_strat["Max_DD_Pct"] > m_dca["Max_DD_Pct"]:  # less negative = better
            mdd_wins += 1

        excess_xirrs.append(float(m_strat["XIRR_Pct"] - m_dca["XIRR_Pct"]))
        mdd_diffs.append(float(m_strat["Max_DD_Pct"] - m_dca["Max_DD_Pct"]))

    n_cohorts = len(excess_xirrs)
    if n_cohorts == 0:
        return {"Strategy": strategy_name, "Horizon_Y": horizon_years, "Cohorts": 0}

    return {
        "Strategy": strategy_name,
        "Asset": asset,
        "Horizon_Y": horizon_years,
        "Cohorts": n_cohorts,
        "Wealth_WinRate_Pct": 100.0 * wealth_wins / n_cohorts,
        "Sharpe_WinRate_Pct": 100.0 * sharpe_wins / n_cohorts,
        "MDD_WinRate_Pct": 100.0 * mdd_wins / n_cohorts,
        "Median_Excess_XIRR_Pct": float(np.median(excess_xirrs)),
        "Median_MDD_Improve_Pct": float(np.median(mdd_diffs)),
    }


def block_bootstrap_sharpe_pvalue(
    strat_result: BacktestResult,
    bench_result: BacktestResult,
    n_boot: int = 2000,
    block_size: int = 21,
    seed: int = 42,
) -> dict[str, float]:
    """Circular block bootstrap test for H0: Sharpe(strategy) <= Sharpe(benchmark)."""
    rng = np.random.default_rng(seed)
    ec_s = strat_result.equity_curve
    ec_b = bench_result.equity_curve
    common = ec_s.index.intersection(ec_b.index)

    ex_s = (ec_s.loc[common, "twr_ret"] - ec_s.loc[common, "rf_daily"]).to_numpy()
    ex_b = (ec_b.loc[common, "twr_ret"] - ec_b.loc[common, "rf_daily"]).to_numpy()
    n = len(common)

    def _sharpe(arr: np.ndarray) -> float:
        sd = arr.std(ddof=1)
        return float((arr.mean() / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0

    obs_diff = _sharpe(ex_s) - _sharpe(ex_b)

    # Center excess returns under H0 so bootstrapped diffs reflect null distribution
    n_blocks = int(np.ceil(n / block_size))
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(block_size)) % n for s in starts])[:n]
        diffs[b] = _sharpe(ex_s[idx]) - _sharpe(ex_b[idx])

    # Centered p-value for one-sided H1: Sharpe(strategy) > Sharpe(benchmark)
    centered = diffs - diffs.mean()
    p_val_one_sided = float(np.mean(centered >= obs_diff))
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])

    return {
        "obs_sharpe_diff": obs_diff,
        "p_value_one_sided": p_val_one_sided,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
    }
