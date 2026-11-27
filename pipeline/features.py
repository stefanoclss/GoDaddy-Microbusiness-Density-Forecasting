"""Stage 2 · Interpretable Feature Engineering (`pipeline/features.py`).

Synthesized by sovLoop (Model: qwen3.5:9b)
Active Operations: log1p_skewed
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ACTIVE_FEATURE_OPS: tuple[str, ...] = ('log1p_skewed',)
PRIORITY_SIGNAL_COLUMNS: list[str] = ['month_idx', 'cal_month', 'month_sin', 'nat_med_ret_1m', 'log1p_implied_pop_lag1', 'active_lag1']


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit, human-readable engineered features one transformation per block."""
    out = df.copy()
    if not ACTIVE_FEATURE_OPS:
        return out

    fallback_cols = [c for c in PRIORITY_SIGNAL_COLUMNS if c in out.columns]
    if len(fallback_cols) < 2:
        for col in out.columns:
            if col not in fallback_cols and not str(col).endswith(("_isna", "_target_enc")):
                fallback_cols.append(str(col))
            if len(fallback_cols) >= 4:
                break

    # Signed log1p compression for skewed continuous predictors
    if 'month_idx' in out.columns: out['month_idx_log1p'] = np.sign(out['month_idx']) * np.log1p(np.abs(out['month_idx']))
    if 'cal_month' in out.columns: out['cal_month_log1p'] = np.sign(out['cal_month']) * np.log1p(np.abs(out['cal_month']))
    if 'month_sin' in out.columns: out['month_sin_log1p'] = np.sign(out['month_sin']) * np.log1p(np.abs(out['month_sin']))
    for _c in fallback_cols[:3]:
        if f'{_c}_log1p' not in out.columns:
            out[f'{_c}_log1p'] = np.sign(out[_c]) * np.log1p(np.abs(out[_c]))

    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def run_features_stage(df: pd.DataFrame) -> pd.DataFrame:
    """Alias preserving modular orchestrator compatibility."""
    return feature_engineering(df)
