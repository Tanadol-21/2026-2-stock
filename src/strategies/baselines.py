"""Tier 0 (Benchmark) and Tier 1 (Rule-Based Quant) DCA strategies.

All signal functions operate exclusively on strictly lagged features (`lag >= 1`)
from `src.features.build_features` to guarantee zero look-ahead bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def vanilla_dca_signal(index: pd.DatetimeIndex) -> pd.Series:
    """Tier 0 Benchmark: Invest 100% of monthly contribution every month."""
    return pd.Series(1.0, index=index, name="Vanilla_DCA")


def buy_only_vix_dip_signal(features: pd.DataFrame) -> pd.Series:
    """Track A (Buy-Only Smart DCA): Cash-deployment fraction in [0, 1].

    - Overheated/low-fear regime: deploy 40% of cash, building US3M dry powder.
    - Normal regime: deploy 70% of cash.
    - Fear/Drawdown dip: deploy 100% of accumulated cash reserve.
    """
    sig = pd.Series(0.70, index=features.index, dtype=float)

    overheated = (features["dist_sma200"] > 0.10) & (features["vix"] < 16.0)
    dip = (
        (features["vix"] >= 25.0)
        | (features["drawdown_252d"] <= -0.10)
        | (features["vix_zscore_252d"] >= 1.5)
    )

    sig.loc[overheated] = 0.40
    sig.loc[dip] = 1.00
    sig.name = "BuyOnly_VIX_Dip_DCA"
    return sig


def volatility_targeting_signal(
    features: pd.DataFrame,
    target_vol: float = 0.16,
    min_weight: float = 0.10,
) -> pd.Series:
    """Track B (Moreira & Muir 2017): Volatility-Managed Equity Weight.

    w_t = clip(target_vol / rvol_21d, min_weight, 1.0)
    Unallocated weight automatically earns US3M risk-free rate.
    """
    rvol = features["rvol_21d"].replace(0.0, np.nan)
    w = (target_vol / rvol).clip(lower=min_weight, upper=1.0).fillna(1.0)
    w.name = f"VolTarget_{int(target_vol * 100)}"
    return w


def trend_macro_filter_signal(features: pd.DataFrame) -> pd.Series:
    """Track B: 200-day SMA Trend + VIX/Macro Regime Risk-Off Filter.

    - Uptrend (Close > SMA200): 100% equity (scaled to 75% if VIX spikes > 30).
    - Downtrend (Close <= SMA200): 25% equity (0% if VIX > 25 or inverted curve).
    """
    w = pd.Series(1.0, index=features.index, dtype=float)

    uptrend = features["dist_sma200"] > 0.0
    high_vix = features["vix"] > 25.0
    extreme_vix = features["vix"] > 30.0
    macro_stress = (features["yield_spread"] < 0.0) | high_vix

    w.loc[uptrend & extreme_vix] = 0.75
    w.loc[~uptrend] = 0.25
    w.loc[(~uptrend) & macro_stress] = 0.00
    w.name = "Trend_Macro_Filter"
    return w
