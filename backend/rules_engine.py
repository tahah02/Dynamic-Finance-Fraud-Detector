import pandas as pd
import os

TRANSFER_MULTIPLIERS = {'S': 2.0, 'Q': 2.5, 'L': 3.0, 'I': 3.5, 'O': 4.0}
TRANSFER_MIN_FLOORS = {'S': 5000, 'Q': 3000, 'L': 2000, 'I': 1500, 'O': 1000}
MAX_VELOCITY_LIMIT = 10
BURST_LIMIT_30S = 5

def calculate_threshold(user_avg, user_std, transfer_type='O'):
    transfer_type = str(transfer_type).upper()
    multiplier = TRANSFER_MULTIPLIERS.get(transfer_type, 3.0)
    min_floor = TRANSFER_MIN_FLOORS.get(transfer_type, 2000)
    limit = user_avg + (multiplier * user_std)
    return max(limit, min_floor)

def calculate_all_limits(user_avg, user_std):
    return {t: calculate_threshold(user_avg, user_std, t) for t in ['S', 'I', 'L', 'Q', 'O']}

def check_rule_violation(transaction, account_stats):
    amount = transaction['transaction_amount']
    transfer_type = transaction['TransferType']
    total_spending = transaction.get('monthly_total', 0) + amount

    threshold = calculate_threshold(account_stats['user_avg_amount'], account_stats['user_std_amount'], transfer_type)
    if total_spending > threshold:
        return True, f"Threshold Exceeded: {threshold:.2f}"

    if transaction.get('txn_count_30s', 0) > BURST_LIMIT_30S:
        return True, f"30s Burst: {transaction['txn_count_30s']}"

    if transaction.get('txn_count_10min', 0) > MAX_VELOCITY_LIMIT:
        return True, f"10m Velocity: {transaction['txn_count_10min']}"

    if account_stats.get('intl_ratio', 0) > 0.5 and transaction.get('flag_amount', 0) == 1:
        return True, "High Intl Activity"

    if transaction.get('deviation_from_avg', 0) > 3 * account_stats.get('user_std_amount', 1):
        return True, "Statistical Deviation"

    return False, "Clear"

def evaluate_transactions(df):
    group_stats = df.groupby(['CustomerId', 'FromAccountNo']).agg(
        user_avg_amount=('transaction_amount','mean'),
        user_std_amount=('transaction_amount','std'),
        user_max_amount=('transaction_amount','max'),
        user_txn_frequency=('transaction_amount','count'),
        intl_ratio=('flag_amount','mean'),
        monthly_total=('transaction_amount','sum')
    ).fillna(0)

    flagged = []
    for idx, txn in df.iterrows():
        key = (txn['CustomerId'], txn['FromAccountNo'])
        account_stats = group_stats.loc[key]
        violation, message = check_rule_violation(txn, account_stats)
        flagged.append({'TransactionIndex': idx, 'flagged': violation, 'reason': message})

    flagged_df = pd.DataFrame(flagged)
    df = df.merge(flagged_df, left_index=True, right_on='TransactionIndex', how='left')
    df.drop(columns=['TransactionIndex'], inplace=True)
    return df

if __name__ == "__main__":
    DATA_PATH = os.path.join("data", "engineered_transaction_features.csv")
    df = pd.read_csv(DATA_PATH)
    df_flagged = evaluate_transactions(df)
    df_flagged.to_csv(os.path.join("data", "rule_violations.csv"), index=False)