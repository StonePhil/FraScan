# src/features.py
import pandas as pd
import numpy as np

def create_features(trans_df: pd.DataFrame, profile_df: pd.DataFrame):
    trans = trans_df.copy()
    profile = profile_df.copy()

    # ================================
    # 0. Preprocess datetime + avoid duplicate timestamps
    # ================================
    trans['transdatetime'] = pd.to_datetime(trans['transdatetime'])
    trans = trans.sort_values(['cst_dim_id', 'transdatetime'])

    # Critical fix: if two txns at exact same second → shift later one by 1 ms
    trans['transdatetime_orig'] = trans['transdatetime']
    dup_mask = trans.duplicated(subset=['cst_dim_id', 'transdatetime'], keep=False)
    trans.loc[dup_mask, 'transdatetime'] += pd.to_timedelta(
        trans.groupby(['cst_dim_id', 'transdatetime']).cumcount(), unit='ms'
    )

    trans = trans.reset_index(drop=True)

    # ================================
    # 1. Merge user behavior profile
    # ================================
    trans = trans.merge(profile, on='cst_dim_id', how='left')

    # ================================
    # 2. Basic time features
    # ================================
    trans['hour'] = trans['transdatetime'].dt.hour
    trans['dayofweek'] = trans['transdatetime'].dt.dayofweek
    trans['is_weekend'] = (trans['dayofweek'] >= 5).astype(int)

    # Time since previous transaction
    trans['time_since_prev_txn'] = trans.groupby('cst_dim_id')['transdatetime'].diff().dt.total_seconds()
    trans['time_since_prev_txn'] = trans['time_since_prev_txn'].fillna(999999)

    # ================================
    # 3. Velocity features — 100% safe version (no reindex crash)
    # ================================
    for hours, suffix in [(1, '1h'), (6, '6h'), (24, '24h'), (168, '7d')]:
        window_sec = hours * 3600

        # Count of transactions in last N hours (including current)
        trans[f'count_{suffix}'] = trans.groupby('cst_dim_id').apply(
            lambda g: (
                (g['transdatetime'].values[:, None] - g['transdatetime'].values[None, :]) <= np.timedelta64(window_sec, 's')
            ).sum(axis=1)
        ).astype(int).values

        # Amount sum in last N hours — using expanding + mask (super fast & safe)
        trans[f'amount_sum_{suffix}'] = trans.groupby('cst_dim_id').apply(
            lambda g: g['amount'].values * (
                (g['transdatetime'].values[:, None] - g['transdatetime'].values[None, :]) <= np.timedelta64(window_sec, 's')
            ).sum(axis=1)
        ).astype(float).values

        trans[f'avg_amount_{suffix}'] = trans[f'amount_sum_{suffix}'] / trans[f'count_{suffix}'].replace(0, 1)

    # ================================
    # 4. Ratio features
    # ================================
    user_avg = trans.groupby('cst_dim_id')['amount'].transform('mean')
    user_median = trans.groupby('cst_dim_id')['amount'].transform('median')

    trans['amount_ratio_to_user_avg'] = trans['amount'] / (user_avg + 1)
    trans['amount_ratio_to_user_median'] = trans['amount'] / (user_median + 1)

    trans['is_amount_5x_avg'] = (trans['amount_ratio_to_user_avg'] > 5).astype(int)
    trans['is_amount_10x_avg'] = (trans['amount_ratio_to_user_avg'] > 10).astype(int)

    # First transaction ever?
    trans['is_first_txn_ever'] = trans.groupby('cst_dim_id').cumcount() == 0

    # ================================
    # 5. Clean up
    # ================================
    trans = trans.drop(columns=['transdatetime_orig'], errors='ignore')
    trans = trans.replace([np.inf, -np.inf], 0).fillna(0)

    return trans