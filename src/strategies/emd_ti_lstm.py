"""Causal EMD-TI-LSTM and Causal EMD-TI-Macro-LSTM (Sharpe-Loss) Models.

Fixes the #1 flaw in stock EMD-LSTM literature (Look-Ahead Bias):
- Empirical Mode Decomposition (EMD) is executed strictly inside a causal rolling
  past window [t - emd_window, t - 1] on each monthly decision date.
- Zero future price extrema ever enter any IMF component.
- Compares:
  1. Causal EMD-TI-LSTM (EMD IMFs + Technical Indicators -> LSTM Binary Classifier)
  2. Causal EMD-TI-Macro-LSTM (EMD IMFs + TI + Macro + HMM -> Differentiable Sharpe LSTM)
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PyEMD import EMD
from sklearn.preprocessing import StandardScaler

from src.backtest import get_month_start_mask

TI_COLS = [
    "ret_21d",
    "ret_63d",
    "ret_126d",
    "dist_sma50",
    "dist_sma200",
    "drawdown_252d",
    "rsi_14",
    "rvol_21d",
]

MACRO_COLS = [
    "vix",
    "vix_sma63_ratio",
    "yield_spread",
    "us10y_chg_63d",
    "dxy_ret_63d",
]


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_causal_rolling_emd_monthly(
    df: pd.DataFrame,
    emd_window: int = 126,
    max_imf: int = 4,
) -> pd.DataFrame:
    """Compute strictly causal rolling EMD features on monthly decision dates.

    For month-start index position `pos`, EMD runs strictly on log-prices
    `df['Close'].iloc[pos - emd_window : pos]` (ending at trading day t - 1).
    """
    is_ms = get_month_start_mask(df.index)
    ms_positions = np.flatnonzero(is_ms.to_numpy())
    log_close = np.log(df["Close"].to_numpy(dtype=float))

    emd = EMD(MAX_ITERATION=200)
    emd.FIXE_H = 5

    rows = []
    dates = []

    for pos in ms_positions:
        if pos < emd_window:
            continue

        # Strictly past log-prices up to t - 1 (exclusive of pos)
        seg = log_close[pos - emd_window : pos]
        seg_norm = seg - seg[0]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                imfs = emd.emd(seg_norm, max_imf=max_imf)
            except Exception:
                imfs = np.atleast_2d(seg_norm)

        n_imfs = imfs.shape[0]
        imf_high = imfs[0]
        imf_mid = imfs[1] if n_imfs >= 3 else np.zeros_like(seg_norm)
        residue = imfs[-1] if n_imfs >= 2 else seg_norm

        total_energy = float(np.sum(seg_norm**2)) + 1e-12
        high_energy_ratio = float(np.sum(imf_high**2)) / total_energy

        rows.append(
            {
                "emd_imf_high_last": float(imf_high[-1]),
                "emd_imf_high_diff5": float(imf_high[-1] - imf_high[-6]),
                "emd_imf_mid_last": float(imf_mid[-1]),
                "emd_imf_mid_diff10": float(imf_mid[-1] - imf_mid[-11]),
                "emd_trend_slope21": float(residue[-1] - residue[-22]),
                "emd_trend_accel": float((residue[-1] - residue[-22]) - (residue[-22] - residue[-43])),
                "emd_high_energy_ratio": high_energy_ratio,
            }
        )
        dates.append(df.index[pos])

    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates))


class _LSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        h = self.drop(out[:, -1, :])
        return self.head(h).squeeze(-1)


class _SharpeLSTMAllocator(nn.Module):
    """Decision-Focused LSTM outputting continuous equity weight w_t in [0, 1]."""

    def __init__(self, input_dim: int, hidden_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)
        # Initialize bias positively so initial policy starts close to DCA (~0.75)
        nn.init.constant_(self.head.bias, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        h = self.drop(out[:, -1, :])
        return torch.sigmoid(self.head(h).squeeze(-1))


def _make_sequences(X_mat: np.ndarray, seq_len: int) -> np.ndarray:
    n = len(X_mat)
    seqs = np.zeros((n - seq_len + 1, seq_len, X_mat.shape[1]), dtype=np.float32)
    for i in range(seq_len - 1, n):
        seqs[i - seq_len + 1] = X_mat[i - seq_len + 1 : i + 1]
    return seqs


def run_walkforward_emd_ti_lstm(
    df: pd.DataFrame,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    stage1_df: pd.DataFrame | None = None,
    oos_start_year: int = 2006,
    seq_len: int = 6,
    epochs: int = 45,
    seed: int = 42,
) -> dict[str, pd.Series]:
    """Run strictly causal Walk-Forward EMD-TI-LSTM & EMD-TI-Macro-LSTM (Sharpe-Loss).

    Returns daily-reindexed weight series (forward-filled between monthly decision dates)
    for both models.
    """
    _set_seed(seed)

    emd_m = extract_causal_rolling_emd_monthly(df, emd_window=126, max_imf=4)
    ms_idx = emd_m.index

    # Monthly aligned features & next-month excess returns (measured between consecutive month starts)
    feat_m = features.reindex(ms_idx)
    close_m = df["Close"].reindex(ms_idx)
    cum_rf = (1.0 + df["rf_daily"]).cumprod().reindex(ms_idx)

    next_m_ret = close_m.shift(-1) / close_m - 1.0
    next_m_rf = cum_rf.shift(-1) / cum_rf - 1.0
    next_m_excess = next_m_ret - next_m_rf
    y_bin_m = (next_m_excess > 0.0).astype(float)
    y_bin_m[next_m_excess.isna()] = np.nan

    # Feature set 1: Literature EMD + TI only
    df_ti = pd.concat([emd_m, feat_m[TI_COLS]], axis=1).dropna()

    # Feature set 2: Upgraded EMD + TI + Macro + HMM
    macro_parts = [emd_m, feat_m[TI_COLS + MACRO_COLS]]
    if stage1_df is not None:
        s1_m = stage1_df[["hmm_p_crisis", "har_vol_pred"]].reindex(ms_idx).ffill()
        macro_parts.append(s1_m)
    df_macro = pd.concat(macro_parts, axis=1).dropna()

    w_ti_monthly = pd.Series(index=ms_idx, dtype=float)
    w_macro_monthly = pd.Series(index=ms_idx, dtype=float)

    years = sorted(ms_idx.year.unique())

    for yr in years:
        if yr < oos_start_year:
            continue

        # --- Model A: Causal EMD-TI-LSTM (Literature Classifier) ---
        sub_ti = df_ti.loc[df_ti.index.year <= yr]
        tr_ti_idx = sub_ti.index[sub_ti.index.year < yr]
        te_ti_idx = sub_ti.index[sub_ti.index.year == yr]

        # Purge last training month whose forward return overlaps Jan of test year
        if len(tr_ti_idx) > seq_len + 24 and len(te_ti_idx) > 0:
            tr_end = tr_ti_idx[-2]
            scaler = StandardScaler()
            scaler.fit(sub_ti.loc[:tr_end].to_numpy())
            X_all_scaled = scaler.transform(sub_ti.to_numpy())

            seqs = _make_sequences(X_all_scaled, seq_len)
            seq_dates = sub_ti.index[seq_len - 1 :]

            tr_mask = seq_dates <= tr_end
            te_mask = seq_dates.year == yr

            X_tr_t = torch.tensor(seqs[tr_mask], dtype=torch.float32)
            y_tr_np = y_bin_m.reindex(seq_dates[tr_mask]).to_numpy()
            valid = ~np.isnan(y_tr_np)
            X_tr_t = X_tr_t[valid]
            y_tr_t = torch.tensor(y_tr_np[valid], dtype=torch.float32)

            _set_seed(seed + yr)
            clf_net = _LSTMClassifier(input_dim=sub_ti.shape[1], hidden_dim=16, dropout=0.2)
            opt = torch.optim.AdamW(clf_net.parameters(), lr=5e-3, weight_decay=1e-2)
            loss_fn = nn.BCEWithLogitsLoss()

            clf_net.train()
            for _ in range(epochs):
                opt.zero_grad()
                logits = clf_net(X_tr_t)
                loss = loss_fn(logits, y_tr_t)
                loss.backward()
                opt.step()

            clf_net.eval()
            with torch.no_grad():
                X_te_t = torch.tensor(seqs[te_mask], dtype=torch.float32)
                probs = torch.sigmoid(clf_net(X_te_t)).numpy()

            # Smooth probability-to-weight mapping preserving long-only equity compounding
            weights = np.clip(0.30 + 0.70 * np.clip((probs - 0.35) / 0.30, 0.0, 1.0), 0.20, 1.0)
            w_ti_monthly.loc[seq_dates[te_mask]] = weights

        # --- Model B: Causal EMD-TI-Macro-LSTM (End-to-End Differentiable Sharpe Loss) ---
        sub_m = df_macro.loc[df_macro.index.year <= yr]
        tr_m_idx = sub_m.index[sub_m.index.year < yr]
        te_m_idx = sub_m.index[sub_m.index.year == yr]

        if len(tr_m_idx) > seq_len + 24 and len(te_m_idx) > 0:
            tr_end = tr_m_idx[-2]
            scaler_m = StandardScaler()
            scaler_m.fit(sub_m.loc[:tr_end].to_numpy())
            X_m_scaled = scaler_m.transform(sub_m.to_numpy())

            seqs_m = _make_sequences(X_m_scaled, seq_len)
            seq_m_dates = sub_m.index[seq_len - 1 :]

            tr_mask_m = seq_m_dates <= tr_end
            te_mask_m = seq_m_dates.year == yr

            r_ex_np = next_m_excess.reindex(seq_m_dates[tr_mask_m]).to_numpy()
            r_rf_np = next_m_rf.reindex(seq_m_dates[tr_mask_m]).to_numpy()
            valid_m = ~(np.isnan(r_ex_np) | np.isnan(r_rf_np))

            X_tr_m = torch.tensor(seqs_m[tr_mask_m][valid_m], dtype=torch.float32)
            r_ex_t = torch.tensor(r_ex_np[valid_m], dtype=torch.float32)
            r_rf_t = torch.tensor(r_rf_np[valid_m], dtype=torch.float32)

            _set_seed(seed + 100 + yr)
            sh_net = _SharpeLSTMAllocator(input_dim=sub_m.shape[1], hidden_dim=16, dropout=0.25)
            opt_m = torch.optim.AdamW(sh_net.parameters(), lr=4e-3, weight_decay=2e-2)

            sh_net.train()
            for _ in range(epochs + 15):
                opt_m.zero_grad()
                w_pred = sh_net(X_tr_m)
                turnover = torch.abs(w_pred[1:] - w_pred[:-1])
                fee_pen = torch.cat([torch.zeros(1), 0.001 * turnover])
                port_ret = r_rf_t + w_pred * r_ex_t - fee_pen

                # Proper scale-aware Log-Wealth (Kelly) Utility with mild downside risk aversion
                log_growth = torch.log(torch.clamp(1.0 + port_ret, min=0.2)).mean()
                downside_var = (torch.relu(-(w_pred * r_ex_t)) ** 2).mean()
                turn_reg = turnover.mean() * 0.003

                loss = -log_growth + 2.5 * downside_var + turn_reg
                loss.backward()
                opt_m.step()

            sh_net.eval()
            with torch.no_grad():
                X_te_m = torch.tensor(seqs_m[te_mask_m], dtype=torch.float32)
                w_out = sh_net(X_te_m).numpy()

            w_macro_monthly.loc[seq_m_dates[te_mask_m]] = np.clip(w_out, 0.0, 1.0)

    # Reindex monthly decisions cleanly onto daily calendar via causal forward-fill
    w_ti_daily = w_ti_monthly.reindex(df.index).ffill().fillna(1.0)
    w_ti_daily.name = "Causal_EMD_TI_LSTM"

    w_macro_daily = w_macro_monthly.reindex(df.index).ffill().fillna(1.0)
    w_macro_daily.name = "Causal_EMD_TI_Macro_LSTM"

    return {
        "emd_ti_lstm": w_ti_daily,
        "emd_ti_macro_lstm": w_macro_daily,
    }
