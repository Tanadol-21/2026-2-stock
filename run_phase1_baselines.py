"""Phase 1 & 2 Runner: Data Audit, Zero-Leakage Features, and Baseline DCA Benchmarks.

Evaluates Tier 0 (Vanilla DCA) and Tier 1 (Rule-Based Quant) over the 20-year
Out-of-Sample window (2006-01-01 to 2025-12-30) on SPY and QQQ under strict
cash-flow parity ($1,000/month, US3M yield on idle cash, 10 bps transaction cost).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.backtest import run_single_asset_dca
from src.evaluation import (
    block_bootstrap_sharpe_pvalue,
    evaluate_backtest,
    rolling_cohort_win_rate,
)
from src.features import build_features, load_daily_data
from src.strategies.baselines import (
    buy_only_vix_dip_signal,
    trend_macro_filter_signal,
    vanilla_dca_signal,
    volatility_targeting_signal,
)

OOS_START = "2006-01-01"
OOS_END = "2025-12-30"
MONTHLY_CONTRIB = 1000.0
FEE_BPS = 10.0
FIG_DIR = Path("reports/figures")
TABLE_DIR = Path("reports/tables")


def audit_dataset(ticker: str, df: pd.DataFrame) -> None:
    print(f"\n=== Data Audit: {ticker} ===")
    print(
        f"Range: {df.index.min().date()} to {df.index.max().date()} "
        f"({len(df):,} trading days)"
    )
    print(f"First Close: {df['Close'].iloc[0]:.2f} | Last Close: {df['Close'].iloc[-1]:.2f}")
    missing = df.isna().sum()
    non_zero = missing[missing > 0]
    print(f"Remaining NaNs after causal ffill: {non_zero.to_dict() if len(non_zero) else 'None'}")


def plot_comparison(
    ticker: str, results: dict, out_path: Path
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(
        f"{ticker} Baseline Comparison vs. Vanilla DCA ({OOS_START[:4]}-{OOS_END[:4]}, $1,000/mo, 10 bps fee)",
        fontsize=13,
        fontweight="bold",
    )

    colors = {
        "Vanilla DCA": "#333333",
        "Buy-Only VIX/Dip DCA": "#2ca02c",
        "Volatility Targeting": "#1f77b4",
        "Trend + Macro Filter": "#d62728",
    }

    for name, res in results.items():
        ec = res.equity_curve
        c = colors.get(name)
        lw = 2.2 if name == "Vanilla DCA" else 1.7
        ls = "--" if name == "Vanilla DCA" else "-"

        axes[0].plot(ec.index, ec["nav"] / 1000.0, label=name, color=c, linewidth=lw, linestyle=ls)

        dd = (ec["twr_index"] / ec["twr_index"].cummax() - 1.0) * 100.0
        axes[1].plot(ec.index, dd, label=name, color=c, linewidth=lw, linestyle=ls)

        if name != "Vanilla DCA":
            axes[2].plot(ec.index, ec["equity_weight"] * 100.0, label=name, color=c, alpha=0.8)

    # Plot cumulative cash contributed on Panel 1
    first_ec = next(iter(results.values())).equity_curve
    axes[0].plot(
        first_ec.index,
        first_ec["total_invested"] / 1000.0,
        label="Total Cash Contributed",
        color="#888888",
        linestyle=":",
        linewidth=1.3,
    )

    axes[0].set_ylabel("Portfolio Value ($K)")
    axes[0].set_title("1. Portfolio Wealth Growth (Same Monthly $1,000 Inflow)", loc="left", fontsize=10)
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_title("2. Time-Weighted Drawdown (Risk Profile)", loc="left", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].set_ylabel("Equity Weight (%)")
    axes[2].set_title("3. Dynamic Equity Allocation (Remainder Earns US3M)", loc="left", fontsize=10)
    axes[2].legend(loc="lower left", fontsize=8.5)
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].set_ylim(-5, 105)

    plt.xlabel("Year")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics: list[dict] = []
    all_rolling: list[dict] = []

    for ticker, target_vol in [("SPY", 0.16), ("QQQ", 0.20)]:
        df = load_daily_data(ticker)
        audit_dataset(ticker, df)
        features = build_features(df, lag=1)

        strategies = [
            ("Vanilla DCA", vanilla_dca_signal(df.index), "buy_only", "monthly"),
            ("Buy-Only VIX/Dip DCA", buy_only_vix_dip_signal(features), "buy_only", "monthly"),
            ("Volatility Targeting", volatility_targeting_signal(features, target_vol=target_vol), "tactical", "monthly"),
            ("Trend + Macro Filter", trend_macro_filter_signal(features), "tactical", "weekly"),
        ]

        results = {}
        for name, sig, mode, freq in strategies:
            res = run_single_asset_dca(
                df,
                sig,
                name=name,
                asset=ticker,
                mode=mode,
                monthly_contribution=MONTHLY_CONTRIB,
                fee_bps=FEE_BPS,
                rebalance_freq=freq,
                rebalance_threshold=0.05,
                start_date=OOS_START,
                end_date=OOS_END,
            )
            results[name] = res
            metrics = evaluate_backtest(res)

            if name != "Vanilla DCA":
                boot = block_bootstrap_sharpe_pvalue(res, results["Vanilla DCA"], n_boot=1000)
                metrics["Sharpe_Diff_vs_DCA"] = boot["obs_sharpe_diff"]
                metrics["Boot_p_val"] = boot["p_value_one_sided"]
            else:
                metrics["Sharpe_Diff_vs_DCA"] = 0.0
                metrics["Boot_p_val"] = 1.0

            all_metrics.append(metrics)

            if name != "Vanilla DCA":
                for horizon in (5, 10):
                    rc = rolling_cohort_win_rate(
                        df,
                        sig,
                        strategy_name=name,
                        asset=ticker,
                        mode=mode,
                        horizon_years=horizon,
                        start_date=OOS_START,
                        end_date=OOS_END,
                        fee_bps=FEE_BPS,
                        rebalance_freq=freq,
                        rebalance_threshold=0.05,
                        step_months=3,
                    )
                    all_rolling.append(rc)

        plot_comparison(ticker, results, FIG_DIR / f"phase1_baselines_{ticker}.png")

    metrics_df = pd.DataFrame(all_metrics)
    rolling_df = pd.DataFrame(all_rolling)

    metrics_df.to_csv(TABLE_DIR / "phase1_baselines_summary.csv", index=False)
    rolling_df.to_csv(TABLE_DIR / "phase1_rolling_winrates.csv", index=False)

    print("\n" + "=" * 100)
    print(f"PHASE 1 BASELINE RESULTS ({OOS_START} to {OOS_END} | $1,000/mo | 10 bps fee)")
    print("=" * 100)
    cols = [
        "Asset",
        "Strategy",
        "Final_Wealth",
        "XIRR_Pct",
        "Sharpe",
        "Sortino",
        "Max_DD_Pct",
        "Calmar",
        "Boot_p_val",
        "Total_Fees",
    ]
    print(metrics_df[cols].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\n" + "=" * 100)
    print("ROLLING COHORT WIN-RATES VS. VANILLA DCA (5Y & 10Y HORIZONS)")
    print("=" * 100)
    print(rolling_df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
