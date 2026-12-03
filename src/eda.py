"""Phase 1 EDA: Log-Price STL Decomposition & Macro Correlation Audit.

Note: Full-sample STL is strictly for Exploratory Data Analysis (EDA) and MUST
NOT be fed as predictive features into any backtest to avoid look-ahead bias.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

from src.features import load_daily_data

FIG_DIR = Path("reports/figures")


def run_log_stl_eda(ticker: str, out_dir: Path = FIG_DIR) -> dict[str, float]:
    df = load_daily_data(ticker)
    monthly_close = df["Close"].resample("ME").last().dropna()
    log_price = np.log(monthly_close)

    # Multiplicative-equivalent STL via log-transformation
    stl = STL(log_price, period=12, robust=True)
    res = stl.fit()

    var_resid = float(np.var(res.resid))
    trend_strength = max(0.0, 1.0 - var_resid / float(np.var(res.trend + res.resid)))
    seasonal_strength = max(0.0, 1.0 - var_resid / float(np.var(res.seasonal + res.resid)))

    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(
        f"{ticker} Log-Price STL Decomposition (EDA Only — Not Used as Features)\n"
        f"Trend Strength = {trend_strength:.4f} | Seasonal Strength = {seasonal_strength:.4f}",
        fontsize=12,
        fontweight="bold",
    )

    axes[0].plot(log_price.index, log_price, color="#1f77b4")
    axes[0].set_ylabel("ln(Close)")
    axes[0].set_title("1. Observed Log-Price", loc="left", fontsize=9.5)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(res.trend.index, res.trend, color="#ff7f0e")
    axes[1].set_ylabel("Trend")
    axes[1].set_title("2. Trend Component", loc="left", fontsize=9.5)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].plot(res.seasonal.index, res.seasonal, color="#2ca02c")
    axes[2].axhline(0, color="black", linewidth=0.8, linestyle=":")
    axes[2].set_ylabel("Seasonal")
    axes[2].set_title("3. Seasonal Component (Relative Log Scale)", loc="left", fontsize=9.5)
    axes[2].grid(True, linestyle="--", alpha=0.4)

    axes[3].bar(res.resid.index, res.resid, width=20, color="#d62728", alpha=0.7)
    axes[3].axhline(0, color="black", linewidth=0.8)
    axes[3].set_ylabel("Residual")
    axes[3].set_title("4. Residual / Shock Component", loc="left", fontsize=9.5)
    axes[3].grid(True, linestyle="--", alpha=0.4)

    plt.xlabel("Year")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / f"eda_log_stl_{ticker}.png", dpi=200)
    plt.close(fig)

    return {
        "ticker": ticker,
        "trend_strength": trend_strength,
        "seasonal_strength": seasonal_strength,
    }


if __name__ == "__main__":
    for t in ("SPY", "QQQ"):
        stats = run_log_stl_eda(t)
        print(
            f"{stats['ticker']}: Trend Strength={stats['trend_strength']:.4f}, "
            f"Seasonal Strength={stats['seasonal_strength']:.4f}"
        )
