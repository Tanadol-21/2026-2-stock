"""Stage 3: End-to-End Decision-Focused PyTorch Allocator (Single-Asset & Multi-Asset).

Takes strictly out-of-sample signals from Stage 1 (HMM + HAR-RV) and Stage 2
(Quantile LightGBM Q10/Q50/Q90 + P_beat_rf) and learns optimal portfolio weights
directly via a Differentiable Sharpe + Drawdown + Turnover Penalty objective.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.backtest import get_month_start_mask


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class _SingleAssetSharpeNet(nn.Module):
    """Lightweight residual MLP outputting continuous equity weight w_t in [0, 1]."""

    def __init__(self, input_dim: int, hidden_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
        )
        self.skip = nn.Linear(input_dim, 1)
        # Start close to DCA (~0.82 equity) so the network only de-risks on genuine danger
        nn.init.constant_(self.skip.bias, 1.5)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.skip(x) + 0.5 * self.net(x)).squeeze(-1)


class _MultiAssetSharpeNet(nn.Module):
    """Lightweight residual MLP outputting softmax weights [w_SPY, w_QQQ, w_US3M]."""

    def __init__(self, input_dim: int, hidden_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 3),
        )
        self.skip = nn.Linear(input_dim, 3)
        # Prior tilt: [SPY, QQQ, Cash] starts near balanced growth (~35% SPY, 50% QQQ, 15% Cash)
        with torch.no_grad():
            self.skip.bias.copy_(torch.tensor([0.7, 1.0, -0.2]))
            self.net[-1].bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.skip(x) + 0.5 * self.net(x)
        return torch.softmax(logits, dim=-1)


def _assemble_single_signals(
    features: pd.DataFrame,
    stage1_df: pd.DataFrame,
    stage2_df: pd.DataFrame,
) -> pd.DataFrame:
    sig = pd.DataFrame(index=features.index)
    sig["hmm_p_bull"] = stage1_df["hmm_p_bull"]
    sig["hmm_p_crisis"] = stage1_df["hmm_p_crisis"]
    sig["har_vol_pred"] = stage1_df["har_vol_pred"]
    sig["lgbm_pred_vol"] = stage2_df["pred_vol"]
    sig["q10"] = stage2_df["q10"]
    sig["q50"] = stage2_df["q50"]
    sig["q90"] = stage2_df["q90"]
    sig["p_beat_rf"] = stage2_df["p_beat_rf"]
    sig["dist_sma200"] = features["dist_sma200"]
    sig["vix_sma63_ratio"] = features["vix_sma63_ratio"]
    return sig


def run_walkforward_stage3_single(
    df: pd.DataFrame,
    features: pd.DataFrame,
    stage1_df: pd.DataFrame,
    stage2_df: pd.DataFrame,
    oos_start_year: int = 2006,
    epochs: int = 120,
    seed: int = 42,
) -> pd.Series:
    """Walk-forward Stage 3 Differentiable Sharpe Allocator for a single asset."""
    _set_seed(seed)

    sig_daily = _assemble_single_signals(features, stage1_df, stage2_df)
    is_ms = get_month_start_mask(df.index)
    ms_idx = df.index[is_ms]

    sig_m = sig_daily.reindex(ms_idx)
    close_m = df["Close"].reindex(ms_idx)
    cum_rf = (1.0 + df["rf_daily"]).cumprod().reindex(ms_idx)
    next_m_excess = (close_m.shift(-1) / close_m - 1.0) - (cum_rf.shift(-1) / cum_rf - 1.0)

    # Also keep weekly training grid (every 5 trading days) so early OOS years (2006-2009)
    # have enough purged observations from Stage 1+2 OOS history (2004+)
    wk_idx = df.index[::5]
    sig_w = sig_daily.reindex(wk_idx)
    close_w = df["Close"].reindex(wk_idx)
    cum_rf_w = (1.0 + df["rf_daily"]).cumprod().reindex(wk_idx)
    fwd_w_rf = cum_rf_w.shift(-4) / cum_rf_w - 1.0
    fwd_w_excess = (close_w.shift(-4) / close_w - 1.0) - fwd_w_rf

    w_monthly = pd.Series(index=ms_idx, dtype=float)
    years = sorted(ms_idx.year.unique())

    for yr in years:
        if yr < oos_start_year:
            continue

        # Training set on weekly grid strictly before yr, purged by 4 weeks (~20 trading days)
        tr_w = sig_w.loc[sig_w.index.year < yr].dropna()
        te_m = sig_m.loc[sig_m.index.year == yr].dropna()

        if len(te_m) == 0:
            continue

        if len(tr_w) < 40:
            # Fallback to smooth Stage 1+2 blend only if insufficient OOS warmup rows
            p_c = te_m["hmm_p_crisis"].fillna(0.0)
            p_u = te_m["p_beat_rf"].fillna(0.55)
            w_monthly.loc[te_m.index] = np.clip(0.65 * (1.0 - 0.7 * p_c) + 0.35 * p_u, 0.1, 1.0)
            continue

        tr_purged = tr_w.iloc[:-4]
        y_ex = fwd_w_excess.reindex(tr_purged.index).dropna()
        common_tr = tr_purged.index.intersection(y_ex.index)
        if len(common_tr) < 30:
            continue

        scaler = StandardScaler()
        X_tr_np = scaler.fit_transform(tr_purged.loc[common_tr].to_numpy())
        X_te_np = scaler.transform(te_m.to_numpy())

        X_tr_t = torch.tensor(X_tr_np, dtype=torch.float32)
        r_ex_t = torch.tensor(y_ex.loc[common_tr].to_numpy(), dtype=torch.float32)
        r_rf_t = torch.tensor(fwd_w_rf.loc[common_tr].to_numpy(), dtype=torch.float32)

        _set_seed(seed + yr)
        model = _SingleAssetSharpeNet(input_dim=X_tr_np.shape[1], hidden_dim=8)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=5e-2)

        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            w_pred = model(X_tr_t)
            turnover = torch.abs(w_pred[1:] - w_pred[:-1])
            fee_pen = torch.cat([torch.zeros(1), 0.001 * turnover])
            port_ret = r_rf_t + w_pred * r_ex_t - fee_pen

            # Scale-aware Log-Wealth (Kelly) Utility + mild downside variance penalty
            log_growth = torch.log(torch.clamp(1.0 + port_ret, min=0.2)).mean()
            downside_var = (torch.relu(-(w_pred * r_ex_t)) ** 2).mean()
            turn_reg = turnover.mean() * 0.003

            loss = -log_growth + 2.5 * downside_var + turn_reg
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            w_te = model(torch.tensor(X_te_np, dtype=torch.float32)).numpy()

        w_monthly.loc[te_m.index] = np.clip(w_te, 0.0, 1.0)

    w_daily = w_monthly.reindex(df.index).ffill().fillna(1.0)
    w_daily.name = "Stage3_Hybrid_SharpeNet"
    return w_daily


def run_walkforward_stage3_multi_asset(
    df_spy: pd.DataFrame,
    df_qqq: pd.DataFrame,
    feat_spy: pd.DataFrame,
    feat_qqq: pd.DataFrame,
    s1_spy: pd.DataFrame,
    s1_qqq: pd.DataFrame,
    s2_spy: pd.DataFrame,
    s2_qqq: pd.DataFrame,
    oos_start_year: int = 2006,
    epochs: int = 140,
    seed: int = 42,
) -> pd.DataFrame:
    """Walk-forward Stage 3 Multi-Asset Rotation Allocator across [SPY, QQQ, US3M Cash].

    Returns daily DataFrame with columns ['SPY', 'QQQ']; remainder (1 - SPY - QQQ)
    is automatically held in US3M T-bills by `run_multi_asset_dca`.
    """
    _set_seed(seed)

    common = df_spy.index.intersection(df_qqq.index)
    sig = pd.DataFrame(index=common)

    sig["spy_p_crisis"] = s1_spy["hmm_p_crisis"].reindex(common)
    sig["spy_har_vol"] = s1_spy["har_vol_pred"].reindex(common)
    sig["spy_q10"] = s2_spy["q10"].reindex(common)
    sig["spy_q50"] = s2_spy["q50"].reindex(common)
    sig["spy_p_up"] = s2_spy["p_beat_rf"].reindex(common)
    sig["spy_dist200"] = feat_spy["dist_sma200"].reindex(common)

    sig["qqq_p_crisis"] = s1_qqq["hmm_p_crisis"].reindex(common)
    sig["qqq_har_vol"] = s1_qqq["har_vol_pred"].reindex(common)
    sig["qqq_q10"] = s2_qqq["q10"].reindex(common)
    sig["qqq_q50"] = s2_qqq["q50"].reindex(common)
    sig["qqq_p_up"] = s2_qqq["p_beat_rf"].reindex(common)
    sig["qqq_dist200"] = feat_qqq["dist_sma200"].reindex(common)

    # Cross-asset relative momentum + macro pressure
    sig["qqq_minus_spy_ret63"] = (
        feat_qqq["ret_63d"].reindex(common) - feat_spy["ret_63d"].reindex(common)
    )
    sig["us10y_chg_63d"] = feat_spy["us10y_chg_63d"].reindex(common)
    sig["yield_spread"] = feat_spy["yield_spread"].reindex(common)
    sig["vix_sma63_ratio"] = feat_spy["vix_sma63_ratio"].reindex(common)

    is_ms = get_month_start_mask(common)
    ms_idx = common[is_ms]
    wk_idx = common[::5]

    sig_m = sig.reindex(ms_idx)
    sig_w = sig.reindex(wk_idx)

    p_spy_w = df_spy["Close"].reindex(wk_idx)
    p_qqq_w = df_qqq["Close"].reindex(wk_idx)
    cum_rf_w = (1.0 + df_spy["rf_daily"]).cumprod().reindex(wk_idx)
    rf_fwd_w = cum_rf_w.shift(-4) / cum_rf_w - 1.0

    ex_spy_w = (p_spy_w.shift(-4) / p_spy_w - 1.0) - rf_fwd_w
    ex_qqq_w = (p_qqq_w.shift(-4) / p_qqq_w - 1.0) - rf_fwd_w

    w_monthly = pd.DataFrame(index=ms_idx, columns=["SPY", "QQQ"], dtype=float)
    years = sorted(ms_idx.year.unique())

    for yr in years:
        if yr < oos_start_year:
            continue

        tr_w = sig_w.loc[sig_w.index.year < yr].dropna()
        te_m = sig_m.loc[sig_m.index.year == yr].dropna()
        if len(te_m) == 0:
            continue

        if len(tr_w) < 40:
            # Clean causal fallback during very first warm-up year if QQQ OOS history is short
            s_c = te_m["spy_p_crisis"].fillna(0.0).to_numpy()
            q_c = te_m["qqq_p_crisis"].fillna(0.0).to_numpy()
            w_qqq = np.clip(0.55 * (1.0 - 0.8 * q_c), 0.0, 0.7)
            w_spy = np.clip(0.45 * (1.0 - 0.8 * s_c), 0.0, 0.7)
            tot = np.maximum(w_qqq + w_spy, 1.0)
            w_monthly.loc[te_m.index, "SPY"] = w_spy / tot
            w_monthly.loc[te_m.index, "QQQ"] = w_qqq / tot
            continue

        tr_purged = tr_w.iloc[:-4]
        valid_y = ex_spy_w.notna() & ex_qqq_w.notna()
        common_tr = tr_purged.index.intersection(wk_idx[valid_y])
        if len(common_tr) < 30:
            continue

        scaler = StandardScaler()
        X_tr_np = scaler.fit_transform(tr_purged.loc[common_tr].to_numpy())
        X_te_np = scaler.transform(te_m.to_numpy())

        X_tr_t = torch.tensor(X_tr_np, dtype=torch.float32)
        r_rf_m_t = torch.tensor(rf_fwd_w.loc[common_tr].to_numpy(), dtype=torch.float32)
        R_ex_t = torch.tensor(
            np.column_stack(
                [
                    ex_spy_w.loc[common_tr].to_numpy(),
                    ex_qqq_w.loc[common_tr].to_numpy(),
                    np.zeros(len(common_tr)),  # Cash excess return over US3M = 0
                ]
            ),
            dtype=torch.float32,
        )

        _set_seed(seed + 500 + yr)
        model = _MultiAssetSharpeNet(input_dim=X_tr_np.shape[1], hidden_dim=12)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=5e-2)

        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            w_all = model(X_tr_t)  # (N, 3): [SPY, QQQ, Cash]
            turnover = torch.abs(w_all[1:] - w_all[:-1]).sum(dim=-1) * 0.5
            fee_pen = torch.cat([torch.zeros(1), 0.001 * turnover])
            port_ex = (w_all * R_ex_t).sum(dim=-1)
            port_ret = r_rf_m_t + port_ex - fee_pen

            # Scale-aware Log-Wealth (Kelly) Utility + mild downside risk aversion
            log_growth = torch.log(torch.clamp(1.0 + port_ret, min=0.2)).mean()
            downside_var = (torch.relu(-port_ex) ** 2).mean()
            turn_reg = turnover.mean() * 0.003

            loss = -log_growth + 2.5 * downside_var + turn_reg
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            w_te = model(torch.tensor(X_te_np, dtype=torch.float32)).numpy()

        w_monthly.loc[te_m.index, "SPY"] = np.clip(w_te[:, 0], 0.0, 1.0)
        w_monthly.loc[te_m.index, "QQQ"] = np.clip(w_te[:, 1], 0.0, 1.0)

    w_daily = w_monthly.reindex(common).ffill().fillna({"SPY": 0.5, "QQQ": 0.5})
    return w_daily
