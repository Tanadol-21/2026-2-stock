"""Leakage-free data loading and feature engineering for SPY & QQQ.

Every predictive feature is strictly shifted by >= 1 trading day so that
decisions made on day `t` only use information available up to close of `t - 1`.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_daily_data(ticker: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load daily OHLCV + Macro CSV and clean with strictly causal forward-fill."""
    path = data_dir / f"{ticker}_daily.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Causal forward-fill only (NEVER backward-fill to prevent look-ahead bias)
    df = df.ffill()

    # Recompute simple & log returns cleanly from Close
    df["ret_1d"] = df["Close"].pct_change()
    if "log_ret" not in df.columns:
        df["log_ret"] = np.log(df["Close"] / df["Close"].shift(1))

    # Daily risk-free return derived from annualized US3M (%)
    df["rf_daily"] = (df["US3M"].clip(lower=0.0) / 100.0) / 252.0
    return df


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(df: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """Build macro, volatility, and technical features with strict causal lag.

    Parameters
    ----------
    df : pd.DataFrame
        Output of `load_daily_data`.
    lag : int, default=1
        Number of trading days to shift all features forward so row `t` only
        contains information known at close of `t - lag`.
    """
    if lag < 1:
        raise ValueError("lag must be >= 1 to prevent look-ahead bias.")

    close = df["Close"]
    log_ret = df["log_ret"]
    vix = df["VIX"]
    us10y = df["US10Y"]
    us3m = df["US3M"]
    dxy = df["DXY"]

    raw = pd.DataFrame(index=df.index)

    # 1. Price & Trend features
    for w in (5, 21, 63, 126, 252):
        raw[f"ret_{w}d"] = np.log(close / close.shift(w))

    sma50 = close.rolling(50, min_periods=50).mean()
    sma200 = close.rolling(200, min_periods=200).mean()
    raw["dist_sma50"] = close / sma50 - 1.0
    raw["dist_sma200"] = close / sma200 - 1.0
    raw["sma50_vs_200"] = sma50 / sma200 - 1.0

    roll_max_252 = close.rolling(252, min_periods=63).max()
    raw["drawdown_252d"] = close / roll_max_252 - 1.0
    raw["rsi_14"] = _compute_rsi(close, window=14)

    # 2. Volatility & Downside Risk features (annualized)
    rvol_21 = log_ret.rolling(21, min_periods=21).std() * np.sqrt(252.0)
    rvol_63 = log_ret.rolling(63, min_periods=63).std() * np.sqrt(252.0)
    raw["rvol_21d"] = rvol_21
    raw["rvol_63d"] = rvol_63
    raw["vol_ratio_21_63"] = rvol_21 / rvol_63.replace(0.0, np.nan)

    neg_ret = log_ret.where(log_ret < 0.0, 0.0)
    raw["downside_vol_21d"] = (
        np.sqrt((neg_ret**2).rolling(21, min_periods=21).mean()) * np.sqrt(252.0)
    )

    # 3. VIX & Fear Gauge features
    vix_sma63 = vix.rolling(63, min_periods=63).mean()
    vix_mean252 = vix.rolling(252, min_periods=63).mean()
    vix_std252 = vix.rolling(252, min_periods=63).std()
    raw["vix"] = vix
    raw["vix_sma63_ratio"] = vix / vix_sma63.replace(0.0, np.nan)
    raw["vix_zscore_252d"] = (vix - vix_mean252) / vix_std252.replace(0.0, np.nan)
    raw["vrp_proxy"] = (vix / 100.0) - rvol_21  # Volatility Risk Premium proxy

    # 4. Macro & Liquidity features
    yield_spread = us10y - us3m
    raw["us3m"] = us3m
    raw["us10y"] = us10y
    raw["yield_spread"] = yield_spread
    raw["yield_spread_chg_63d"] = yield_spread.diff(63)
    raw["us10y_chg_63d"] = us10y.diff(63)
    raw["dxy_ret_21d"] = np.log(dxy / dxy.shift(21))
    raw["dxy_ret_63d"] = np.log(dxy / dxy.shift(63))

    # Strict causal shift: day t only sees data up to t - lag
    features = raw.shift(lag)
    return features


def build_targets(df: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Build forward-looking supervised targets (strictly separate from features).

    At index `t`, targets measure outcomes from close of `t` to close of `t + horizon`.
    During walk-forward training, rows within `horizon` days of the split boundary
    must be purged to eliminate overlapping-label leakage.
    """
    close = df["Close"]
    rf_daily = df["rf_daily"]

    fwd_ret = close.shift(-horizon) / close - 1.0
    fwd_log_ret = np.log(close.shift(-horizon) / close)

    # Compounded risk-free return over the same forward horizon
    cum_rf = (1.0 + rf_daily).cumprod()
    fwd_rf = cum_rf.shift(-horizon) / cum_rf - 1.0

    fwd_excess = fwd_ret - fwd_rf

    # Forward realized volatility over (t+1 .. t+horizon)
    fwd_vol = (
        df["log_ret"]
        .shift(-1)
        .iloc[::-1]
        .rolling(horizon, min_periods=horizon)
        .std()
        .iloc[::-1]
        * np.sqrt(252.0)
    )

    targets = pd.DataFrame(
        {
            f"fwd_ret_{horizon}d": fwd_ret,
            f"fwd_log_ret_{horizon}d": fwd_log_ret,
            f"fwd_rf_{horizon}d": fwd_rf,
            f"fwd_excess_{horizon}d": fwd_excess,
            f"y_beat_rf_{horizon}d": (fwd_excess > 0.0).astype(float),
            f"fwd_vol_{horizon}d": fwd_vol,
        },
        index=df.index,
    )
    # Preserve NaNs where forward return is unavailable
    targets.loc[fwd_excess.isna(), f"y_beat_rf_{horizon}d"] = np.nan
    return targets
