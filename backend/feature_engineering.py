import pandas as pd
import numpy as np
import os
from backend.utils import (
    ensure_data_dir,
    get_clean_csv_path,
    get_feature_engineered_path,
    TRANSFER_TYPE_ENCODED,
    TRANSFER_TYPE_RISK
)

def engineer_features():
    ensure_data_dir()
    
    # Load cleaned CSV
    df = pd.read_csv(get_clean_csv_path())
    
    # Ensure proper types
    df['CreateDate'] = pd.to_datetime(df['CreateDate'], errors='coerce')
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce').fillna(0)
    
    # ===================== BASIC FEATURES =====================
    df['transaction_amount'] = df['Amount']
    df['flag_amount'] = df['TransferType'].apply(lambda x: 1 if str(x).upper() == 'S' else 0)
    df['transfer_type_encoded'] = df['TransferType'].apply(lambda x: TRANSFER_TYPE_ENCODED.get(str(x).upper(), 0))
    df['transfer_type_risk'] = df['TransferType'].apply(lambda x: TRANSFER_TYPE_RISK.get(str(x).upper(), 0.5))
    
    # Channel encoding
    mapping = {v: i for i, v in enumerate(df['ChannelId'].dropna().unique())}
    df['channel_encoded'] = df['ChannelId'].map(mapping).fillna(0).astype(int)
    
    # Temporal features
    df['hour'] = df['CreateDate'].dt.hour.fillna(12).astype(int)
    df['day_of_week'] = df['CreateDate'].dt.dayofweek.fillna(0).astype(int)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_night'] = ((df['hour'] < 6) | (df['hour'] >= 22)).astype(int)
    
    # ===================== CUSTOMER/ACCOUNT STATS =====================
    group_cols = ['CustomerId', 'FromAccountNo']
    
    stats = df.groupby(group_cols)['transaction_amount'].agg(['mean','std','max','count']).reset_index()
    stats.columns = group_cols + ['user_avg_amount','user_std_amount','user_max_amount','user_txn_frequency']
    stats['user_std_amount'] = stats['user_std_amount'].fillna(0)
    df = df.merge(stats, on=group_cols, how='left')
    
    # Derived features
    df['deviation_from_avg'] = abs(df['transaction_amount'] - df['user_avg_amount'])
    df['amount_to_max_ratio'] = df['transaction_amount'] / df['user_max_amount'].replace(0,1)
    df['intl_ratio'] = df.groupby(group_cols)['flag_amount'].transform('mean')
    
    # ===================== VELOCITY & ROLLING FEATURES =====================
    df = df.sort_values(group_cols + ['CreateDate']).reset_index(drop=True)
    
    # Last transaction timestamp
    df['last_txn_time'] = df.groupby(group_cols)['CreateDate'].shift(1)
    df['time_since_last'] = (df['CreateDate'] - df['last_txn_time']).dt.total_seconds().fillna(3600)
    
    # Recent burst indicator
    df['recent_burst'] = (df['time_since_last'] < 30).astype(int)
    
    # Rolling transaction counts
    df.set_index('CreateDate', inplace=True)
    for window, col in [('30s','txn_count_30s'), ('10min','txn_count_10min'), ('1h','txn_count_1hour')]:
        df[col] = df.groupby(group_cols)['transaction_amount'].rolling(window).count().reset_index(level=[0,1], drop=True)
    
    # Rolling std
    df['rolling_std'] = df.groupby(group_cols)['transaction_amount']\
                          .transform(lambda x: x.rolling(window=min(5, len(x)), min_periods=1).std().fillna(0))
    
    df.reset_index(inplace=True)
    
    # ===================== PER-HOUR & PER-DAY STATS =====================
    df['date'] = df['CreateDate'].dt.date
    df['hour_of_day'] = df['CreateDate'].dt.hour
    
    hourly_stats = df.groupby(group_cols + ['date','hour_of_day'])['transaction_amount']\
                     .agg(['sum','count']).reset_index().rename(columns={'sum':'hourly_total','count':'hourly_count'})
    daily_stats = df.groupby(group_cols + ['date'])['transaction_amount']\
                    .agg(['sum','count']).reset_index().rename(columns={'sum':'daily_total','count':'daily_count'})
    
    df = df.merge(hourly_stats, on=group_cols + ['date','hour_of_day'], how='left')
    df = df.merge(daily_stats, on=group_cols + ['date'], how='left')
    
    # ===================== AUDIT LOG COLUMNS =====================
    df['applied_window'] = np.nan
    df['threshold_used'] = np.nan
    df['flag_reason'] = ''
    
    # ===================== FINAL COLUMNS =====================
    requested_columns = [
        'CreateDate', 'CustomerId', 'TransferType', 'FromAccountCurrency', 'FromAccountNo', 'SwiftCode',
        'ReceipentAccount', 'ReceipentName', 'Amount', 'Currency', 'PurposeCode', 'Charges', 'Status',
        'FlagAmount', 'FlagCurrency', 'AmountInAed', 'BankStatus', 'BankName', 'PurposeDetails', 
        'ChargesAmount', 'BenId', 'AccountType', 'BankCountry', 'ChannelId', 'transaction_amount',
        'flag_amount', 'transfer_type_encoded', 'transfer_type_risk', 'channel_encoded', 'hour',
        'day_of_week', 'is_weekend', 'is_night', 'user_avg_amount', 'user_std_amount', 'user_max_amount',
        'user_txn_frequency', 'deviation_from_avg', 'amount_to_max_ratio', 'intl_ratio', 'time_since_last',
        'recent_burst', 'txn_count_30s', 'txn_count_10min', 'txn_count_1hour', 'rolling_std',
        'hourly_total','hourly_count','daily_total','daily_count',
        'last_txn_time','applied_window','threshold_used','flag_reason'
    ]
    
    df_final = df[requested_columns]
    
    # Save engineered CSV
    df_final.to_csv(get_feature_engineered_path(), index=False)
    print(f"Saved engineered features to {get_feature_engineered_path()} with shape {df_final.shape}")
    
    return df_final

if __name__ == "__main__":
    engineer_features()
