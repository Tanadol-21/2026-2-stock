"""Stage 1: Strictly Causal Walk-Forward HMM Regime Detector & HAR-RV Volatility Forecaster.

Key anti-leakage guarantees:
1. Expanding-window yearly refitting (fit on <= year Y-1, predict year Y).
2. Exact forward-only log-space filtering alpha_t = P(S_t | X_{1:t}) instead of
   forward-backward smoothing, preventing intra-year look-ahead bias.
3. Deterministic state ordering by volatility (0=Bull/Calm, 1=Transition, 2=Crisis).
4. HAR-RV volatility forecaster (Corsi 2009 + VIX) trained with 21-day target purge.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Stationary market-stress observables (avoids false crisis signals from secular yield inversion)
HMM_COLS = ["ret_21d", "rvol_21d", "vix_sma63_ratio", "drawdown_252d"]
HAR_COLS = ["rvol_21d", "rvol_63d", "downside_vol_21d", "vix", "vix_sma63_ratio"]


def _forward_filter_probs(
    model: GaussianHMM, X_scaled: np.ndarray, init_probs: np.ndarray | None = None
) -> np.ndarray:
    """Compute strictly causal filtered state probabilities P(S_t | X_{1:t})."""
    log_emiss = model._compute_log_likelihood(X_scaled)
    log_trans = np.log(np.clip(model.transmat_, 1e-12, 1.0))
    start_p = init_probs if init_probs is not None else model.startprob_
    log_alpha = np.log(np.clip(start_p, 1e-12, 1.0))

    n_samples, n_states = log_emiss.shape
    probs = np.empty((n_samples, n_states), dtype=float)

    for t in range(n_samples):
        if t == 0 and init_probs is None:
            log_joint = log_alpha + log_emiss[t]
        else:
            # Propagate from previous filtered state through transition matrix
            log_pred = logsumexp(log_alpha[:, None] + log_trans, axis=0)
            log_joint = log_pred + log_emiss[t]
        log_norm = logsumexp(log_joint)
        log_alpha = log_joint - log_norm
        probs[t] = np.exp(log_alpha)

    return probs


def run_walkforward_stage1(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    oos_start_year: int = 2001,
    purge_days: int = 21,
    n_states: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate strictly causal Walk-Forward HMM regime probabilities & HAR-RV vol forecasts.

    Starts generating OOS Stage 1 outputs from `oos_start_year` (e.g., 2001) so that
    Stage 2 and Stage 3 models trained before 2006 receive genuine OOS Stage 1 features.
    """
    idx = features.index
    out = pd.DataFrame(
        index=idx,
        columns=["hmm_p_bull", "hmm_p_trans", "hmm_p_crisis", "hmm_state", "har_vol_pred"],
        dtype=float,
    )

    vol_target_col = f"fwd_vol_{purge_days}d"
    years = sorted(idx.year.unique())
    min_year = int(idx.year.min())

    # Ensure at least 4 years of initial history for QQQ (1999+) / SPY (1995+)
    first_oos = max(oos_start_year, min_year + 4)

    for yr in years:
        if yr < first_oos:
            continue

        train_mask = idx.year < yr
        test_mask = idx.year == yr

        # --- 1. Walk-Forward Gaussian HMM ---
        X_tr_df = features.loc[train_mask, HMM_COLS].dropna()
        X_te_df = features.loc[test_mask, HMM_COLS].dropna()

        if len(X_tr_df) < 252 or len(X_te_df) == 0:
            continue

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_df.to_numpy())
        X_te = scaler.transform(X_te_df.to_numpy())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hmm = GaussianHMM(
                n_components=n_states,
                covariance_type="diag",
                n_iter=200,
                random_state=seed,
                min_covar=1e-3,
            )
            hmm.fit(X_tr)

        # Deterministic state ordering by mean rvol_21d (col index 1) ascending
        vol_means = hmm.means_[:, 1]
        order = np.argsort(vol_means)

        # Causal filtering over train to get exact end-of-train state distribution
        tr_probs = _forward_filter_probs(hmm, X_tr)
        last_tr_prob = tr_probs[-1]
        te_probs_raw = _forward_filter_probs(hmm, X_te, init_probs=last_tr_prob)
        te_probs = te_probs_raw[:, order]

        out.loc[X_te_df.index, "hmm_p_bull"] = te_probs[:, 0]
        out.loc[X_te_df.index, "hmm_p_trans"] = te_probs[:, 1]
        out.loc[X_te_df.index, "hmm_p_crisis"] = te_probs[:, 2]
        out.loc[X_te_df.index, "hmm_state"] = np.argmax(te_probs, axis=1).astype(float)

        # --- 2. Walk-Forward HAR-RV Volatility Forecaster (with 21d purge) ---
        har_tr_idx = features.loc[train_mask, HAR_COLS].dropna().index
        if len(har_tr_idx) > purge_days + 100:
            # Purge final `purge_days` rows so forward vol target never leaks into `yr`
            purged_idx = har_tr_idx[:-purge_days]
            y_vol = targets.loc[purged_idx, vol_target_col].dropna()
            common_tr = purged_idx.intersection(y_vol.index)

            if len(common_tr) >= 100:
                h_scaler = StandardScaler()
                Xh_tr = h_scaler.fit_transform(features.loc[common_tr, HAR_COLS].to_numpy())
                yh_tr = np.log(np.clip(y_vol.loc[common_tr].to_numpy(), 1e-4, 2.0))

                reg = Ridge(alpha=10.0)
                reg.fit(Xh_tr, yh_tr)

                Xh_te_df = features.loc[test_mask, HAR_COLS].dropna()
                if len(Xh_te_df) > 0:
                    Xh_te = h_scaler.transform(Xh_te_df.to_numpy())
                    pred_vol = np.exp(reg.predict(Xh_te)).clip(0.05, 1.20)
                    out.loc[Xh_te_df.index, "har_vol_pred"] = pred_vol

    return out


def stage1_regime_weight_signal(
    stage1_df: pd.DataFrame,
    features: pd.DataFrame,
    target_vol: float = 0.22,
    crisis_cut: float = 0.70,
) -> pd.Series:
    """Convert Stage 1 HMM Crisis Probability + HAR-RV Vol Forecast into equity weight.

    Stays near 100% in Bull/Calm regimes to preserve compounding, and cuts exposure
    smoothly when Crisis probability and forecasted volatility spike together.
    """
    p_crisis = stage1_df["hmm_p_crisis"].fillna(0.0)
    har_vol = stage1_df["har_vol_pred"].fillna(features["rvol_21d"]).clip(lower=0.05)

    # Smooth regime scaling + mild vol cap
    vol_cap = (target_vol / har_vol).clip(0.25, 1.0)
    regime_scale = (1.0 - crisis_cut * p_crisis).clip(0.15, 1.0)

    # Extra protection only when crisis regime aligns with broken trend
    downtrend = (features["dist_sma200"] < 0.0).astype(float).fillna(0.0)
    w = (regime_scale * vol_cap) * (1.0 - 0.25 * p_crisis * downtrend)
    w = w.clip(0.0, 1.0).fillna(1.0)
    w.name = "Stage1_HMM_HARVol"
    return w
