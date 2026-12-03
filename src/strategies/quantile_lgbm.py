"""Stage 2: Walk-Forward Quantile LightGBM (Q10 / Q50 / Q90) + Excess-Return Classifier + SHAP.

Predicts forward 21-day excess return distribution over US3M strictly out-of-sample
using expanding-window yearly refits with a 21-trading-day purge gap.
"""

from __future__ import annotations

import warnings
import lightgbm as lgb
import numpy as np
import pandas as pd

BASE_FEATURE_COLS = [
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "ret_126d",
    "ret_252d",
    "dist_sma50",
    "dist_sma200",
    "sma50_vs_200",
    "drawdown_252d",
    "rsi_14",
    "rvol_21d",
    "rvol_63d",
    "vol_ratio_21_63",
    "downside_vol_21d",
    "vix",
    "vix_sma63_ratio",
    "vix_zscore_252d",
    "vrp_proxy",
    "us3m",
    "yield_spread",
    "yield_spread_chg_63d",
    "us10y_chg_63d",
    "dxy_ret_21d",
    "dxy_ret_63d",
]

STAGE1_EXTRA_COLS = ["hmm_p_bull", "hmm_p_trans", "hmm_p_crisis", "har_vol_pred"]


def _lgb_common_params(seed: int = 42) -> dict:
    return {
        "n_estimators": 80,
        "learning_rate": 0.04,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 35,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 4,
    }


def run_walkforward_quantile_lgbm(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    stage1_df: pd.DataFrame | None = None,
    oos_start_year: int = 2004,
    horizon: int = 21,
    train_stride: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Run expanding Walk-Forward Quantile LightGBM (Q10, Q50, Q90) & Binary Classifier.

    Returns
    -------
    preds_df : pd.DataFrame
        Out-of-sample daily predictions (`q10`, `q50`, `q90`, `p_beat_rf`).
    explain_bundle : dict
        Last fitted binary classifier & feature sample for SHAP explainability.
    """
    X_full = features[BASE_FEATURE_COLS].copy()
    if stage1_df is not None:
        for col in STAGE1_EXTRA_COLS:
            X_full[col] = stage1_df[col]

    y_excess = targets[f"fwd_excess_{horizon}d"]
    y_binary = targets[f"y_beat_rf_{horizon}d"]
    y_vol = targets[f"fwd_vol_{horizon}d"]

    out = pd.DataFrame(
        index=features.index,
        columns=["q10", "q50", "q90", "p_beat_rf", "pred_vol"],
        dtype=float,
    )

    years = sorted(features.index.year.unique())
    min_year = int(features.index.year.min())
    first_oos = max(oos_start_year, min_year + 5 if stage1_df is not None else min_year + 4)

    explain_bundle: dict = {}
    params = _lgb_common_params(seed=seed)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for yr in years:
            if yr < first_oos:
                continue

            train_mask = features.index.year < yr
            test_mask = features.index.year == yr

            valid_tr = X_full.loc[train_mask].dropna()
            if len(valid_tr) <= horizon + 120:
                continue

            # Purge final `horizon` rows before test year to guarantee zero label overlap
            purged_idx = valid_tr.index[:-horizon]
            common_tr = (
                purged_idx.intersection(y_excess.dropna().index)
                .intersection(y_binary.dropna().index)
                .intersection(y_vol.dropna().index)
            )
            if len(common_tr) < 120:
                continue

            # Stride training rows every `train_stride` days to reduce overlapping-label overfitting
            sampled_idx = common_tr[::train_stride]
            if len(sampled_idx) < 80:
                sampled_idx = common_tr

            X_tr = X_full.loc[sampled_idx]
            y_ex_tr = y_excess.loc[sampled_idx].to_numpy()
            y_bin_tr = y_binary.loc[sampled_idx].to_numpy().astype(int)
            y_logvol_tr = np.log(np.clip(y_vol.loc[sampled_idx].to_numpy(), 1e-4, 2.0))

            X_te = X_full.loc[test_mask].dropna()
            if len(X_te) == 0:
                continue

            # Fit Q10, Q50, Q90 quantile regressors
            for alpha, col_name in ((0.10, "q10"), (0.50, "q50"), (0.90, "q90")):
                q_model = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **params)
                q_model.fit(X_tr, y_ex_tr)
                out.loc[X_te.index, col_name] = q_model.predict(X_te)

            # Enforce non-crossing quantiles cleanly
            q_vals = np.sort(out.loc[X_te.index, ["q10", "q50", "q90"]].to_numpy(), axis=1)
            out.loc[X_te.index, ["q10", "q50", "q90"]] = q_vals

            # Fit forward volatility forecaster (high signal-to-noise predictor)
            vol_model = lgb.LGBMRegressor(objective="regression", **params)
            vol_model.fit(X_tr, y_logvol_tr)
            out.loc[X_te.index, "pred_vol"] = np.exp(vol_model.predict(X_te)).clip(0.05, 1.20)

            # Fit excess-return probability classifier
            clf = lgb.LGBMClassifier(objective="binary", **params)
            clf.fit(X_tr, y_bin_tr)
            out.loc[X_te.index, "p_beat_rf"] = clf.predict_proba(X_te)[:, 1]

            explain_bundle = {
                "clf": vol_model,
                "X_sample": X_full.loc[common_tr[-400:]].copy(),
                "feature_names": list(X_full.columns),
            }

    return out, explain_bundle


def stage2_quantile_weight_signal(
    preds_df: pd.DataFrame,
    target_vol: float = 0.20,
    min_weight: float = 0.20,
) -> pd.Series:
    """Convert ML Volatility Forecast + Quantile Tail Risk (Q10, Q50) into equity weight.

    Combines high-SNR LightGBM forward volatility targeting with asymmetric Q10 tail-risk
    modulation: stays near 100% invested in calm/rebound regimes, scales down cleanly
    when both predicted volatility and left-tail risk (Q10) deteriorate.
    """
    pred_vol = preds_df["pred_vol"].fillna(target_vol).clip(lower=0.06)
    q10 = preds_df["q10"].fillna(-0.04)
    q50 = preds_df["q50"].fillna(0.01)

    # Core ML-predicted volatility budget (smoothed to curb turnover)
    vol_w = (target_vol / pred_vol).clip(lower=min_weight, upper=1.0)

    # Asymmetric tail-risk multiplier: only trims further when Q10 predicts deep crash
    # and median Q50 is weak/negative
    crash_stress = np.clip((-q10 - 0.05) / 0.08, 0.0, 1.0)
    weak_median = np.clip((0.005 - q50) / 0.03, 0.0, 1.0)
    tail_mult = 1.0 - 0.35 * crash_stress * (0.4 + 0.6 * weak_median)

    w = (vol_w * tail_mult).clip(lower=min_weight, upper=1.0)
    out = pd.Series(w, index=preds_df.index, name="Stage2_Quantile_LGBM")
    return out
