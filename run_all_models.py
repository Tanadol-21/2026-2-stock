r"""Unified One-Command Research Runner: Compare ALL Models vs. Vanilla DCA.

Runs the full 20-year Out-of-Sample Walk-Forward benchmark (2006-01-01 to 2025-12-30)
under strict cash-flow parity ($1,000/month, US3M yield on idle cash, 10 bps fee):

Single-Asset Models (SPY & QQQ separately):
  0. Vanilla DCA (Benchmark)
  1. Volatility Targeting (Tier 1 Quant Baseline)
  2. Stage 1: Walk-Forward HMM + HAR-RV
  3. Stage 2: Quantile LightGBM (Macro + Tech)
  4. Stage 1+2: Regime-Aware Quantile LightGBM
  5. Causal EMD-TI-LSTM (Literature DL — Zero Look-Ahead)
  6. Causal EMD-TI-Macro-LSTM (Sharpe-Loss DL)
  7. Full 3-Stage Hybrid (HMM + Quantile LGBM + PyTorch SharpeNet)

Multi-Asset Rotation Showdown (SPY + QQQ + US3M):
  - Vanilla DCA (SPY 100%)
  - Vanilla DCA (QQQ 100%)
  - Vanilla DCA (50/50 SPY+QQQ)
  - 3-Stage Hybrid Multi-Asset (SPY + QQQ + US3M)

Usage:
    cd 2026-2-stock
    .\.venv\Scripts\python.exe run_all_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly without manually setting PYTHONPATH
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import warnings
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.backtest import BacktestResult, run_multi_asset_dca, run_single_asset_dca
from src.evaluation import (
    block_bootstrap_sharpe_pvalue,
    evaluate_backtest,
    rolling_cohort_win_rate,
)
from src.features import build_features, build_targets, load_daily_data
from src.strategies.baselines import vanilla_dca_signal, volatility_targeting_signal
from src.strategies.emd_ti_lstm import run_walkforward_emd_ti_lstm
from src.strategies.hmm_regime import run_walkforward_stage1, stage1_regime_weight_signal
from src.strategies.hybrid_allocator import (
    run_walkforward_stage3_multi_asset,
    run_walkforward_stage3_single,
)
from src.strategies.quantile_lgbm import (
    run_walkforward_quantile_lgbm,
    stage2_quantile_weight_signal,
)

OOS_START = "2006-01-01"
OOS_END = "2025-12-30"
MONTHLY_CONTRIB = 1000.0
FEE_BPS = 10.0

FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

SUBPERIODS = [
    ("2008-2009 GFC", "2008-01-01", "2009-12-31"),
    ("2010-2019 Bull", "2010-01-01", "2019-12-31"),
    ("2020 COVID", "2020-01-01", "2020-12-31"),
    ("2022 Rate Hike", "2022-01-01", "2022-12-31"),
    ("2023-2025 AI Boom", "2023-01-01", "2025-12-30"),
]


def plot_hmm_regimes(ticker: str, df: pd.DataFrame, stage1_df: pd.DataFrame) -> None:
    sub_p = df.loc[OOS_START:OOS_END, "Close"]
    sub_s1 = stage1_df.loc[OOS_START:OOS_END]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.suptitle(
        f"{ticker} Stage 1: Strictly Causal Walk-Forward HMM Regimes ({OOS_START[:4]}-{OOS_END[:4]})",
        fontsize=12.5,
        fontweight="bold",
    )

    axes[0].plot(sub_p.index, sub_p, color="#111111", linewidth=1.3, label=f"{ticker} Close")
    crisis = sub_s1["hmm_state"] == 2
    trans = sub_s1["hmm_state"] == 1
    axes[0].fill_between(
        sub_p.index, sub_p.min(), sub_p.max(), where=crisis, color="#d62728", alpha=0.22, label="Crisis Regime"
    )
    axes[0].fill_between(
        sub_p.index, sub_p.min(), sub_p.max(), where=trans, color="#ff7f0e", alpha=0.14, label="Transition Regime"
    )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Close (Log Scale)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(sub_s1.index, sub_s1["hmm_p_crisis"] * 100.0, color="#d62728", linewidth=1.2, label="P(Crisis) %")
    axes[1].plot(sub_s1.index, sub_s1["har_vol_pred"] * 100.0, color="#1f77b4", linewidth=1.1, alpha=0.85, label="HAR-RV Vol Forecast (%)")
    axes[1].set_ylabel("Probability / Ann. Vol (%)")
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.xlabel("Year")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"hmm_regimes_{ticker}.png", dpi=200)
    plt.close(fig)


def plot_shap_importance(ticker: str, explain_bundle: dict) -> None:
    if not explain_bundle:
        return
    clf = explain_bundle["clf"]
    X_sample = explain_bundle["X_sample"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[-1]
        elif shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, -1]

    mean_abs = np.abs(shap_vals).mean(axis=0)
    imp = pd.Series(mean_abs, index=explain_bundle["feature_names"]).sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(9, 6))
    imp.plot(kind="barh", ax=ax, color="#1f77b4")
    ax.set_title(
        f"{ticker} Stage 2 SHAP Feature Importance (Top 15 Volatility & Risk Predictors)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Mean |SHAP value|")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"shap_importance_{ticker}.png", dpi=200)
    plt.close(fig)


def plot_model_showdown(title: str, results: dict[str, BacktestResult], out_name: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    palette = [
        "#222222",
        "#7f7f7f",
        "#1f77b4",
        "#17becf",
        "#2ca02c",
        "#9467bd",
        "#ff7f0e",
        "#d62728",
    ]

    for idx, (name, res) in enumerate(results.items()):
        ec = res.equity_curve
        color = palette[idx % len(palette)]
        is_bench = "Vanilla DCA" in name
        is_hero = "3-Stage Hybrid" in name or "EMD-TI-Macro" in name
        lw = 2.4 if (is_bench or is_hero) else 1.4
        ls = "--" if is_bench else "-"

        axes[0].plot(ec.index, ec["nav"] / 1000.0, label=name, color=color, linewidth=lw, linestyle=ls)
        dd = (ec["twr_index"] / ec["twr_index"].cummax() - 1.0) * 100.0
        axes[1].plot(ec.index, dd, label=name, color=color, linewidth=lw, linestyle=ls)

        if not is_bench:
            axes[2].plot(ec.index, ec["equity_weight"] * 100.0, label=name, color=color, alpha=0.78, linewidth=1.2)

    first_ec = next(iter(results.values())).equity_curve
    axes[0].plot(
        first_ec.index,
        first_ec["total_invested"] / 1000.0,
        label="Total Cash Contributed",
        color="#aaaaaa",
        linestyle=":",
        linewidth=1.2,
    )

    axes[0].set_ylabel("Portfolio Value ($K)")
    axes[0].set_title("1. Portfolio Wealth Growth ($1,000/month, US3M Cash Yield, 10 bps Fee)", loc="left", fontsize=10)
    axes[0].legend(loc="upper left", fontsize=8, ncol=2)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_title("2. Time-Weighted Drawdown", loc="left", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].set_ylabel("Total Equity Weight (%)")
    axes[2].set_title("3. Dynamic Risk Allocation (Remainder Earns US3M)", loc="left", fontsize=10)
    axes[2].legend(loc="lower left", fontsize=7.5, ncol=2)
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].set_ylim(-5, 105)

    plt.xlabel("Year")
    plt.tight_layout()
    plt.savefig(FIG_DIR / out_name, dpi=200)
    plt.close(fig)


def eval_subperiod_twr(res: BacktestResult, start: str, end: str) -> tuple[float, float, float]:
    """Compute sub-period TWR total return (%), Sharpe, and Max DD (%)."""
    ec = res.equity_curve.loc[start:end]
    if len(ec) < 20:
        return np.nan, np.nan, np.nan
    ret_tot = float((ec["twr_index"].iloc[-1] / ec["twr_index"].iloc[0] - 1.0) * 100.0)
    ex = ec["twr_ret"] - ec["rf_daily"]
    sd = float(ex.std(ddof=1))
    sharpe = float((ex.mean() / sd) * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    sub_idx = ec["twr_index"] / ec["twr_index"].iloc[0]
    mdd = float((sub_idx / sub_idx.cummax() - 1.0).min() * 100.0)
    return ret_tot, sharpe, mdd


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 105)
    print("RUNNING FULL 20-YEAR WALK-FORWARD RESEARCH BENCHMARK (2006-2025 | $1,000/mo | US3M | 10 bps)")
    print("=" * 105)

    cache: dict[str, dict] = {}
    all_summary: list[dict] = []
    all_rolling: list[dict] = []
    all_subperiods: list[dict] = []

    for ticker, target_vol in [("SPY", 0.16), ("QQQ", 0.20)]:
        print(f"\n>>> Processing {ticker} ...")
        df = load_daily_data(ticker)
        features = build_features(df, lag=1)
        targets = build_targets(df, horizon=21)

        print(f"    [Stage 1] Fitting Walk-Forward HMM + HAR-RV ({ticker})...")
        stage1_df = run_walkforward_stage1(features, targets, oos_start_year=2001)
        plot_hmm_regimes(ticker, df, stage1_df)

        print(f"    [Stage 2] Fitting Walk-Forward Quantile LightGBM (Base & Regime-Aware) ({ticker})...")
        s2_base_df, _ = run_walkforward_quantile_lgbm(
            features, targets, stage1_df=None, oos_start_year=2004
        )
        s2_reg_df, explain_bundle = run_walkforward_quantile_lgbm(
            features, targets, stage1_df=stage1_df, oos_start_year=2004
        )
        plot_shap_importance(ticker, explain_bundle)

        print(f"    [Deep Learning] Fitting Causal EMD-TI-LSTM & Causal EMD-TI-Macro-LSTM ({ticker})...")
        emd_weights = run_walkforward_emd_ti_lstm(
            df, features, targets, stage1_df=stage1_df, oos_start_year=2006
        )

        print(f"    [Stage 3] Fitting Full 3-Stage Hybrid SharpeNet ({ticker})...")
        w_stage3 = run_walkforward_stage3_single(
            df, features, stage1_df, s2_reg_df, oos_start_year=2006
        )

        cache[ticker] = {
            "df": df,
            "features": features,
            "stage1": stage1_df,
            "stage2": s2_reg_df,
        }

        model_specs = [
            ("0. Vanilla DCA", vanilla_dca_signal(df.index), "buy_only"),
            ("1. Vol Targeting", volatility_targeting_signal(features, target_vol=target_vol), "tactical"),
            ("2. Stage1: HMM+HARVol", stage1_regime_weight_signal(stage1_df, features, target_vol=target_vol + 0.06), "tactical"),
            ("3. Stage2: Quantile LGBM", stage2_quantile_weight_signal(s2_base_df, target_vol=target_vol + 0.04), "tactical"),
            ("4. Stage1+2: Regime QLGBM", stage2_quantile_weight_signal(s2_reg_df, target_vol=target_vol + 0.04), "tactical"),
            ("5. Causal EMD-TI-LSTM", emd_weights["emd_ti_lstm"], "tactical"),
            ("6. Causal EMD-TI-Macro-LSTM", emd_weights["emd_ti_macro_lstm"], "tactical"),
            ("7. 3-Stage Hybrid SharpeNet", w_stage3, "tactical"),
        ]

        results: dict[str, BacktestResult] = {}
        for name, sig, mode in model_specs:
            res = run_single_asset_dca(
                df,
                sig,
                name=name,
                asset=ticker,
                mode=mode,
                monthly_contribution=MONTHLY_CONTRIB,
                fee_bps=FEE_BPS,
                rebalance_freq="monthly",
                rebalance_threshold=0.05,
                start_date=OOS_START,
                end_date=OOS_END,
            )
            results[name] = res
            m = evaluate_backtest(res)
            if name != "0. Vanilla DCA":
                boot = block_bootstrap_sharpe_pvalue(res, results["0. Vanilla DCA"], n_boot=1000)
                m["Sharpe_Diff_vs_DCA"] = boot["obs_sharpe_diff"]
                m["Boot_p_val"] = boot["p_value_one_sided"]
            else:
                m["Sharpe_Diff_vs_DCA"] = 0.0
                m["Boot_p_val"] = 1.0
            all_summary.append(m)

            # Sub-period stress test
            for era_name, st, en in SUBPERIODS:
                r_tot, sh, mdd = eval_subperiod_twr(res, st, en)
                all_subperiods.append(
                    {
                        "Asset": ticker,
                        "Era": era_name,
                        "Strategy": name,
                        "TWR_Return_Pct": r_tot,
                        "Sharpe": sh,
                        "Max_DD_Pct": mdd,
                    }
                )

            # Rolling 5Y & 10Y cohort win-rates vs Vanilla DCA
            if name != "0. Vanilla DCA":
                for horizon_y in (5, 10):
                    rc = rolling_cohort_win_rate(
                        df,
                        sig,
                        strategy_name=name,
                        asset=ticker,
                        mode=mode,
                        horizon_years=horizon_y,
                        start_date=OOS_START,
                        end_date=OOS_END,
                        fee_bps=FEE_BPS,
                        rebalance_freq="monthly",
                        rebalance_threshold=0.05,
                        step_months=3,
                    )
                    all_rolling.append(rc)

        plot_model_showdown(
            f"{ticker} Full Model Showdown vs. Vanilla DCA ({OOS_START[:4]}-{OOS_END[:4]})",
            results,
            f"all_models_{ticker}.png",
        )

    # --- Multi-Asset Rotation Showdown (SPY + QQQ + US3M) ---
    print("\n>>> Processing Multi-Asset Rotation (SPY + QQQ + US3M) ...")
    df_spy = cache["SPY"]["df"]
    df_qqq = cache["QQQ"]["df"]
    common = df_spy.index.intersection(df_qqq.index)
    prices_multi = pd.DataFrame(
        {"SPY": df_spy.loc[common, "Close"], "QQQ": df_qqq.loc[common, "Close"]}
    )
    rf_multi = df_spy.loc[common, "rf_daily"]

    w_multi_hybrid = run_walkforward_stage3_multi_asset(
        df_spy,
        df_qqq,
        cache["SPY"]["features"],
        cache["QQQ"]["features"],
        cache["SPY"]["stage1"],
        cache["QQQ"]["stage1"],
        cache["SPY"]["stage2"],
        cache["QQQ"]["stage2"],
        oos_start_year=2006,
    )

    multi_specs = [
        ("Vanilla DCA (SPY 100%)", pd.DataFrame({"SPY": 1.0, "QQQ": 0.0}, index=common)),
        ("Vanilla DCA (QQQ 100%)", pd.DataFrame({"SPY": 0.0, "QQQ": 1.0}, index=common)),
        ("Vanilla DCA (50/50 SPY+QQQ)", pd.DataFrame({"SPY": 0.5, "QQQ": 0.5}, index=common)),
        ("3-Stage Hybrid Multi-Asset (SPY+QQQ+US3M)", w_multi_hybrid),
    ]

    multi_results: dict[str, BacktestResult] = {}
    for name, w_df in multi_specs:
        res = run_multi_asset_dca(
            prices_multi,
            rf_multi,
            w_df,
            name=name,
            monthly_contribution=MONTHLY_CONTRIB,
            fee_bps=FEE_BPS,
            rebalance_freq="monthly",
            rebalance_threshold=0.05,
            start_date=OOS_START,
            end_date=OOS_END,
        )
        multi_results[name] = res
        m = evaluate_backtest(res)
        m["Asset"] = "MULTI"
        if name == "3-Stage Hybrid Multi-Asset (SPY+QQQ+US3M)":
            boot = block_bootstrap_sharpe_pvalue(
                res, multi_results["Vanilla DCA (50/50 SPY+QQQ)"], n_boot=1000
            )
            m["Sharpe_Diff_vs_DCA"] = boot["obs_sharpe_diff"]
            m["Boot_p_val"] = boot["p_value_one_sided"]
        else:
            m["Sharpe_Diff_vs_DCA"] = 0.0
            m["Boot_p_val"] = 1.0
        all_summary.append(m)

    plot_model_showdown(
        f"Multi-Asset Rotation Showdown: SPY + QQQ + US3M ({OOS_START[:4]}-{OOS_END[:4]})",
        multi_results,
        "all_models_MULTI.png",
    )

    summary_df = pd.DataFrame(all_summary)
    rolling_df = pd.DataFrame(all_rolling)
    sub_df = pd.DataFrame(all_subperiods)

    summary_df.to_csv(TABLE_DIR / "all_models_summary.csv", index=False)
    rolling_df.to_csv(TABLE_DIR / "all_models_rolling_winrates.csv", index=False)
    sub_df.to_csv(TABLE_DIR / "all_models_subperiods.csv", index=False)

    cols = [
        "Asset",
        "Strategy",
        "Final_Wealth",
        "XIRR_Pct",
        "TWR_CAGR_Pct",
        "Sharpe",
        "Sortino",
        "Max_DD_Pct",
        "Calmar",
        "Avg_Equity_W_Pct",
        "Boot_p_val",
        "Total_Fees",
    ]
    print("\n" + "=" * 120)
    print(f"ALL MODELS LEADERBOARD ({OOS_START} to {OOS_END} | $1,000/mo | US3M Cash Yield | 10 bps Fee)")
    print("=" * 120)
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\n" + "=" * 120)
    print("ROLLING COHORT WIN-RATES VS. VANILLA DCA (5Y & 10Y HORIZONS)")
    print("=" * 120)
    print(rolling_df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\nSaved tables to:", TABLE_DIR)
    print("Saved figures to:", FIG_DIR)


if __name__ == "__main__":
    main()
