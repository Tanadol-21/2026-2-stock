"""Fair DCA Portfolio Backtest Engine.

Guarantees 100% cash-flow parity across all strategies:
- Identical monthly cash inflows (default $1,000 on first trading day of each month)
- Idle cash accrues daily risk-free yield from actual US3M data
- Proportional transaction costs (bps) on every buy/sell
- Supports Track A (Buy-Only Smart DCA) and Track B (Regime-Aware Tactical DCA)
- Tracks exact daily Time-Weighted Return (TWR) alongside cash flows for XIRR & Sharpe
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    name: str
    asset: str
    mode: str
    equity_curve: pd.DataFrame
    cash_flows: list[tuple[pd.Timestamp, float]]
    total_invested: float
    total_fees: float
    total_traded_notional: float


def get_month_start_mask(index: pd.DatetimeIndex) -> pd.Series:
    """Boolean mask marking the first trading day of every calendar month."""
    periods = index.to_period("M")
    is_first = pd.Series(True, index=index)
    is_first.iloc[1:] = periods[1:] != periods[:-1]
    return is_first


def run_single_asset_dca(
    df: pd.DataFrame,
    target_series: pd.Series,
    name: str,
    asset: str,
    mode: str = "tactical",
    monthly_contribution: float = 1000.0,
    fee_bps: float = 10.0,
    rebalance_freq: str = "monthly",
    rebalance_threshold: float = 0.05,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> BacktestResult:
    """Simulate a single-asset DCA or Dynamic Tactical DCA portfolio.

    Parameters
    ----------
    df : pd.DataFrame
        Daily dataframe containing `Close` and `rf_daily`.
    target_series : pd.Series
        - If `mode == "tactical"`: target equity portfolio weight in [0, 1].
        - If `mode == "buy_only"`: fraction of available cash to deploy on
          contribution/rebalance days in [0, 1] (never sells existing shares).
    mode : {"tactical", "buy_only"}
        Track B ("tactical") allows rebalancing total portfolio between equity & cash.
        Track A ("buy_only") never sells existing equity shares.
    monthly_contribution : float
        Fixed cash inflow deposited on the first trading day of each month.
    fee_bps : float
        One-way transaction cost + slippage in basis points (10 bps = 0.10%).
    rebalance_freq : {"monthly", "weekly", "daily"}
        Frequency at which tactical weight adjustments are evaluated.
    rebalance_threshold : float
        Minimum absolute weight deviation before triggering a tactical rebalance
        (reduces unnecessary turnover/whipsaw). Ignored on cash-inflow days when
        investing new cash in buy_only mode.
    """
    if mode not in ("tactical", "buy_only"):
        raise ValueError("mode must be 'tactical' or 'buy_only'")

    sim = df[["Close", "rf_daily"]].copy()
    sim["signal"] = target_series.reindex(sim.index).clip(0.0, 1.0)

    if start_date is not None:
        sim = sim.loc[pd.Timestamp(start_date) :]
    if end_date is not None:
        sim = sim.loc[: pd.Timestamp(end_date)]

    sim = sim.dropna(subset=["Close", "rf_daily"])
    sim["signal"] = sim["signal"].fillna(1.0)

    if len(sim) < 2:
        raise ValueError("Insufficient data in the requested backtest date range.")

    fee_rate = fee_bps / 10000.0
    is_month_start = get_month_start_mask(sim.index).to_numpy()

    if rebalance_freq == "monthly":
        is_rebal_day = is_month_start.copy()
    elif rebalance_freq == "weekly":
        iso_weeks = sim.index.isocalendar().week.to_numpy()
        is_rebal_day = np.zeros(len(sim), dtype=bool)
        is_rebal_day[0] = True
        is_rebal_day[1:] = iso_weeks[1:] != iso_weeks[:-1]
        is_rebal_day = is_rebal_day | is_month_start
    elif rebalance_freq == "daily":
        is_rebal_day = np.ones(len(sim), dtype=bool)
    else:
        raise ValueError("rebalance_freq must be 'monthly', 'weekly', or 'daily'")

    dates = sim.index
    prices = sim["Close"].to_numpy(dtype=float)
    rfs = sim["rf_daily"].to_numpy(dtype=float)
    signals = sim["signal"].to_numpy(dtype=float)

    n = len(sim)
    shares = 0.0
    cash = 0.0
    total_invested = 0.0
    total_fees = 0.0
    total_traded = 0.0
    cash_flows: list[tuple[pd.Timestamp, float]] = []

    nav_arr = np.zeros(n, dtype=float)
    cash_arr = np.zeros(n, dtype=float)
    eq_arr = np.zeros(n, dtype=float)
    weight_arr = np.zeros(n, dtype=float)
    twr_ret_arr = np.zeros(n, dtype=float)
    invested_arr = np.zeros(n, dtype=float)
    traded_arr = np.zeros(n, dtype=float)

    prev_nav = 0.0

    for i in range(n):
        price = prices[i]
        rf = rfs[i]
        sig = signals[i]

        # 1. Accrue risk-free interest on yesterday's idle cash before today's actions
        if i > 0 and cash > 0.0:
            cash *= 1.0 + rf

        # Portfolio value before today's cash inflow (for exact TWR calculation)
        pre_flow_nav = shares * price + cash

        # 2. Monthly cash contribution (identical for all strategies)
        inflow = 0.0
        if is_month_start[i]:
            inflow = monthly_contribution
            cash += inflow
            total_invested += inflow
            cash_flows.append((dates[i], -inflow))

        # 3. Execute trade according to mode
        traded_today = 0.0
        if is_rebal_day[i]:
            nav_before_trade = shares * price + cash

            if mode == "buy_only":
                # Only deploy cash; never sell existing shares
                spend_gross = cash * sig
                if spend_gross > 1e-8:
                    trade_notional = spend_gross / (1.0 + fee_rate)
                    fee = spend_gross - trade_notional
                    shares += trade_notional / price
                    cash -= spend_gross
                    total_fees += fee
                    total_traded += trade_notional
                    traded_today = trade_notional
            else:
                # Tactical rebalancing of total portfolio to target weight `sig`
                if nav_before_trade > 1e-8:
                    current_weight = (shares * price) / nav_before_trade
                    should_trade = (
                        abs(sig - current_weight) >= rebalance_threshold
                        or (is_month_start[i] and sig > 0.0)
                    )
                    if should_trade:
                        target_eq = nav_before_trade * sig
                        diff = target_eq - (shares * price)
                        if diff > 1e-8:
                            # Buy equity using available cash (respecting fee)
                            max_buy = cash / (1.0 + fee_rate)
                            buy_notional = min(diff, max_buy)
                            fee = buy_notional * fee_rate
                            shares += buy_notional / price
                            cash -= buy_notional + fee
                            total_fees += fee
                            total_traded += buy_notional
                            traded_today = buy_notional
                        elif diff < -1e-8:
                            # Sell equity into cash (respecting fee)
                            sell_notional = min(-diff, shares * price)
                            fee = sell_notional * fee_rate
                            shares -= sell_notional / price
                            cash += sell_notional - fee
                            total_fees += fee
                            total_traded += sell_notional
                            traded_today = sell_notional

        post_nav = shares * price + cash
        eq_val = shares * price

        # Exact daily Time-Weighted Return (TWR) stripping out external cash inflows
        if i == 0:
            twr_ret = (post_nav - inflow) / inflow if inflow > 0 else 0.0
        else:
            # Return earned from yesterday's close to today's pre-flow close,
            # adjusted for today's trading fee impact on post-flow nav
            if prev_nav > 1e-8:
                gross_r = (pre_flow_nav / prev_nav) - 1.0
                # Include fee drag relative to post-flow capital
                fee_drag = (post_nav - (pre_flow_nav + inflow)) / max(
                    pre_flow_nav + inflow, 1e-8
                )
                twr_ret = (1.0 + gross_r) * (1.0 + fee_drag) - 1.0
            else:
                twr_ret = 0.0

        prev_nav = post_nav

        nav_arr[i] = post_nav
        cash_arr[i] = cash
        eq_arr[i] = eq_val
        weight_arr[i] = eq_val / post_nav if post_nav > 1e-8 else 0.0
        twr_ret_arr[i] = twr_ret
        invested_arr[i] = total_invested
        traded_arr[i] = traded_today

    # Add terminal liquidation value as final positive cash flow for XIRR
    cash_flows.append((dates[-1], float(nav_arr[-1])))

    equity_curve = pd.DataFrame(
        {
            "nav": nav_arr,
            "equity_value": eq_arr,
            "cash_value": cash_arr,
            "equity_weight": weight_arr,
            "twr_ret": twr_ret_arr,
            "twr_index": np.cumprod(1.0 + twr_ret_arr),
            "total_invested": invested_arr,
            "traded_notional": traded_arr,
            "rf_daily": rfs,
        },
        index=dates,
    )

    return BacktestResult(
        name=name,
        asset=asset,
        mode=mode,
        equity_curve=equity_curve,
        cash_flows=cash_flows,
        total_invested=float(total_invested),
        total_fees=float(total_fees),
        total_traded_notional=float(total_traded),
    )


def run_multi_asset_dca(
    prices_df: pd.DataFrame,
    rf_daily: pd.Series,
    weights_df: pd.DataFrame,
    name: str,
    monthly_contribution: float = 1000.0,
    fee_bps: float = 10.0,
    rebalance_freq: str = "monthly",
    rebalance_threshold: float = 0.05,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> BacktestResult:
    """Simulate a multi-asset tactical DCA portfolio (e.g., SPY + QQQ + US3M Cash).

    `weights_df` has columns matching `prices_df.columns`; any weight sum < 1.0
    is automatically held in US3M cash.
    """
    assets = list(prices_df.columns)
    common_idx = prices_df.index.intersection(rf_daily.index)
    p_df = prices_df.reindex(common_idx).ffill()
    rf_s = rf_daily.reindex(common_idx).ffill()
    w_df = weights_df.reindex(common_idx).fillna(0.0).clip(lower=0.0)

    # Cap total risky weight at 1.0 (no leverage)
    w_sum = w_df.sum(axis=1)
    over = w_sum > 1.0
    if over.any():
        w_df.loc[over] = w_df.loc[over].div(w_sum[over], axis=0)

    if start_date is not None:
        mask = p_df.index >= pd.Timestamp(start_date)
        p_df, rf_s, w_df = p_df.loc[mask], rf_s.loc[mask], w_df.loc[mask]
    if end_date is not None:
        mask = p_df.index <= pd.Timestamp(end_date)
        p_df, rf_s, w_df = p_df.loc[mask], rf_s.loc[mask], w_df.loc[mask]

    valid = p_df.notna().all(axis=1) & rf_s.notna()
    p_df, rf_s, w_df = p_df.loc[valid], rf_s.loc[valid], w_df.loc[valid]

    fee_rate = fee_bps / 10000.0
    dates = p_df.index
    n = len(dates)
    m = len(assets)

    is_month_start = get_month_start_mask(dates).to_numpy()
    if rebalance_freq == "monthly":
        is_rebal = is_month_start.copy()
    elif rebalance_freq == "weekly":
        iso_w = dates.isocalendar().week.to_numpy()
        is_rebal = np.zeros(n, dtype=bool)
        is_rebal[0] = True
        is_rebal[1:] = iso_w[1:] != iso_w[:-1]
        is_rebal = is_rebal | is_month_start
    else:
        is_rebal = np.ones(n, dtype=bool)

    P = p_df.to_numpy(dtype=float)
    RF = rf_s.to_numpy(dtype=float)
    W = w_df[assets].to_numpy(dtype=float)

    shares = np.zeros(m, dtype=float)
    cash = 0.0
    total_invested = 0.0
    total_fees = 0.0
    total_traded = 0.0
    cash_flows: list[tuple[pd.Timestamp, float]] = []

    nav_arr = np.zeros(n, dtype=float)
    cash_arr = np.zeros(n, dtype=float)
    eq_arr = np.zeros(n, dtype=float)
    weight_arr = np.zeros(n, dtype=float)
    twr_ret_arr = np.zeros(n, dtype=float)
    invested_arr = np.zeros(n, dtype=float)
    traded_arr = np.zeros(n, dtype=float)

    prev_nav = 0.0

    for i in range(n):
        if i > 0 and cash > 0.0:
            cash *= 1.0 + RF[i]

        pre_flow_nav = float(np.dot(shares, P[i])) + cash

        inflow = 0.0
        if is_month_start[i]:
            inflow = monthly_contribution
            cash += inflow
            total_invested += inflow
            cash_flows.append((dates[i], -inflow))

        traded_today = 0.0
        if is_rebal[i]:
            nav_pre = float(np.dot(shares, P[i])) + cash
            if nav_pre > 1e-8:
                cur_w = (shares * P[i]) / nav_pre
                max_dev = float(np.max(np.abs(W[i] - cur_w)))
                if max_dev >= rebalance_threshold or is_month_start[i]:
                    target_vals = nav_pre * W[i]
                    diffs = target_vals - (shares * P[i])

                    # Execute sells first to free cash
                    for j in range(m):
                        if diffs[j] < -1e-8:
                            sell_val = min(-diffs[j], shares[j] * P[i, j])
                            fee = sell_val * fee_rate
                            shares[j] -= sell_val / P[i, j]
                            cash += sell_val - fee
                            total_fees += fee
                            total_traded += sell_val
                            traded_today += sell_val

                    # Execute buys proportionally if cash is tight after fees
                    buy_diffs = np.maximum(diffs, 0.0)
                    total_buy_need = float(buy_diffs.sum()) * (1.0 + fee_rate)
                    scale = min(1.0, cash / total_buy_need) if total_buy_need > 1e-8 else 0.0
                    for j in range(m):
                        if buy_diffs[j] > 1e-8 and scale > 0.0:
                            buy_val = buy_diffs[j] * scale
                            fee = buy_val * fee_rate
                            shares[j] += buy_val / P[i, j]
                            cash -= buy_val + fee
                            total_fees += fee
                            total_traded += buy_val
                            traded_today += buy_val

        eq_val = float(np.dot(shares, P[i]))
        post_nav = eq_val + cash

        if i == 0:
            twr_ret = (post_nav - inflow) / inflow if inflow > 0 else 0.0
        else:
            if prev_nav > 1e-8:
                gross_r = (pre_flow_nav / prev_nav) - 1.0
                fee_drag = (post_nav - (pre_flow_nav + inflow)) / max(
                    pre_flow_nav + inflow, 1e-8
                )
                twr_ret = (1.0 + gross_r) * (1.0 + fee_drag) - 1.0
            else:
                twr_ret = 0.0

        prev_nav = post_nav

        nav_arr[i] = post_nav
        cash_arr[i] = cash
        eq_arr[i] = eq_val
        weight_arr[i] = eq_val / post_nav if post_nav > 1e-8 else 0.0
        twr_ret_arr[i] = twr_ret
        invested_arr[i] = total_invested
        traded_arr[i] = traded_today

    cash_flows.append((dates[-1], float(nav_arr[-1])))

    equity_curve = pd.DataFrame(
        {
            "nav": nav_arr,
            "equity_value": eq_arr,
            "cash_value": cash_arr,
            "equity_weight": weight_arr,
            "twr_ret": twr_ret_arr,
            "twr_index": np.cumprod(1.0 + twr_ret_arr),
            "total_invested": invested_arr,
            "traded_notional": traded_arr,
            "rf_daily": RF,
        },
        index=dates,
    )

    return BacktestResult(
        name=name,
        asset="+".join(assets),
        mode="multi_asset",
        equity_curve=equity_curve,
        cash_flows=cash_flows,
        total_invested=float(total_invested),
        total_fees=float(total_fees),
        total_traded_notional=float(total_traded),
    )
