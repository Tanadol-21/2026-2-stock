"""Verification tests for zero look-ahead bias and backtest accounting fairness."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import run_single_asset_dca
from src.evaluation import evaluate_backtest
from src.features import build_features, load_daily_data


def test_zero_lookahead_features() -> None:
    """Mutating future prices after cutoff must NOT alter features up to cutoff."""
    df = load_daily_data("SPY").iloc[:1500].copy()
    cutoff_idx = 1000
    cutoff_date = df.index[cutoff_idx]

    f_orig = build_features(df, lag=1)

    df_mut = df.copy()
    # Corrupt all data strictly AFTER cutoff_date - 1 day? Wait:
    # Feature row at cutoff_date uses data up to cutoff_date - 1 trading day (lag=1).
    # So corrupting data at cutoff_date and all future dates must NOT change f[:cutoff_date].
    df_mut.iloc[cutoff_idx:, df_mut.columns.get_loc("Close")] *= 5.0
    df_mut.iloc[cutoff_idx:, df_mut.columns.get_loc("VIX")] *= 3.0
    df_mut.iloc[cutoff_idx:, df_mut.columns.get_loc("US10Y")] += 10.0
    df_mut.iloc[cutoff_idx:, df_mut.columns.get_loc("DXY")] *= 2.0
    recomputed_lr = np.log(df_mut["Close"] / df_mut["Close"].shift(1))
    df_mut.iloc[cutoff_idx:, df_mut.columns.get_loc("log_ret")] = recomputed_lr.iloc[cutoff_idx:]

    f_mut = build_features(df_mut, lag=1)

    left = f_orig.loc[:cutoff_date]
    right = f_mut.loc[:cutoff_date]
    pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-12, atol=1e-12)
    print("[PASS] Zero look-ahead bias verified on all features.")


def test_cashflow_parity_and_rf_accrual() -> None:
    """All strategies must have identical cash inflows; 0% equity earns US3M yield."""
    df = load_daily_data("SPY")
    start, end = "2015-01-01", "2024-12-31"

    res_dca = run_single_asset_dca(
        df, pd.Series(1.0, index=df.index), "DCA", "SPY", mode="buy_only",
        monthly_contribution=1000.0, fee_bps=10.0, start_date=start, end_date=end
    )
    res_cash = run_single_asset_dca(
        df, pd.Series(0.0, index=df.index), "AllCash", "SPY", mode="tactical",
        monthly_contribution=1000.0, fee_bps=10.0, start_date=start, end_date=end
    )

    assert abs(res_dca.total_invested - res_cash.total_invested) < 1e-6, "Cash-flow parity violated!"
    assert res_cash.equity_curve["nav"].iloc[-1] > res_cash.total_invested, "Idle cash did not accrue US3M!"
    assert res_cash.total_fees == 0.0, "Zero-trade cash portfolio should incur zero fees!"

    m_cash = evaluate_backtest(res_cash)
    assert m_cash["XIRR_Pct"] > 0.5, f"Expected positive US3M XIRR, got {m_cash['XIRR_Pct']}"
    print(
        f"[PASS] Cash-flow parity verified (${res_dca.total_invested:,.0f}) | "
        f"All-Cash US3M XIRR = {m_cash['XIRR_Pct']:.2f}%."
    )


if __name__ == "__main__":
    test_zero_lookahead_features()
    test_cashflow_parity_and_rf_accrual()
