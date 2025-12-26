import pandas as pd
import os
from datetime import datetime, timedelta

# Transfer multipliers and minimum floors
TRANSFER_MULTIPLIERS = {'S': 2.0, 'Q': 2.5, 'L': 3.0, 'I': 3.5, 'O': 4.0}
TRANSFER_MIN_FLOORS = {'S': 5000, 'Q': 3000, 'L': 2000, 'I': 1500, 'O': 1000}

# Velocity limits
BURST_LIMIT_30S = 5
MAX_VELOCITY_LIMIT_10MIN = 10
MAX_VELOCITY_LIMIT_1HR = 50

def calculate_threshold(user_avg, user_std, transfer_type='O'):
    transfer_type = str(transfer_type).upper()
    multiplier = TRANSFER_MULTIPLIERS.get(transfer_type, 3.0)
    min_floor = TRANSFER_MIN_FLOORS.get(transfer_type, 2000)
    limit = user_avg + (multiplier * user_std)
    return max(limit, min_floor)

def check_rule_violation(txn, stats):
    """Check all rule violations for a single transaction."""
    amount = txn['transaction_amount']
    transfer_type = txn['TransferType']
    timestamp = pd.to_datetime(txn['CreateDate'])
    account_id = (txn['CustomerId'], txn['FromAccountNo'])

    # Dynamic thresholds
    threshold = calculate_threshold(stats['rolling_avg'], stats['rolling_std'], transfer_type)
    total_spending = stats['rolling_sum'] + amount
    violations = []

    if total_spending > threshold:
        violations.append({'rule': 'Threshold Exceeded', 'limit': threshold, 'actual': total_spending})

    # Velocity checks
    for window, count in [('30s', stats['txn_count_30s']), 
                          ('10min', stats['txn_count_10min']), 
                          ('1hr', stats['txn_count_1hr'])]:
        limit = BURST_LIMIT_30S if window=='30s' else MAX_VELOCITY_LIMIT_10MIN if window=='10min' else MAX_VELOCITY_LIMIT_1HR
        if count > limit:
            violations.append({'rule': f'{window} Velocity', 'count': count, 'limit': limit})

    # International activity
    if stats.get('intl_ratio', 0) > 0.5 and txn.get('flag_amount', 0) == 1:
        violations.append({'rule': 'High Intl Activity'})

    # Statistical deviation
    deviation = abs(amount - stats['rolling_avg'])
    if deviation > 3 * stats['rolling_std']:
        violations.append({'rule': 'Statistical Deviation', 'deviation': deviation})

    return violations

def evaluate_transactions(df):
    """Evaluate all transactions in the dataset with rolling stats, velocity, and audit logs."""
    df['CreateDate'] = pd.to_datetime(df['CreateDate'])
    df = df.sort_values('CreateDate').reset_index(drop=True)

    audit_logs = []
    flagged_list = []

    # Initialize rolling stats per account
    account_memory = {}

    for idx, txn in df.iterrows():
        account_id = (txn['CustomerId'], txn['FromAccountNo'])
        now = txn['CreateDate']

        # Initialize memory
        if account_id not in account_memory:
            account_memory[account_id] = {
                'timestamps': [],
                'amounts': []
            }

        memory = account_memory[account_id]

        # Update rolling windows
        memory['timestamps'] = [t for t in memory['timestamps'] if t > now - timedelta(hours=1)]
        memory['amounts'] = memory['amounts'][-len(memory['timestamps']):]

        # Compute rolling statistics
        rolling_amounts = pd.Series(memory['amounts'])
        rolling_avg = rolling_amounts.mean() if not rolling_amounts.empty else 0
        rolling_std = rolling_amounts.std() if not rolling_amounts.empty else 0
        rolling_sum = rolling_amounts.sum() if not rolling_amounts.empty else 0

        # Velocity counts
        txn_count_30s = sum([(now - t).total_seconds() <= 30 for t in memory['timestamps']])
        txn_count_10min = sum([(now - t).total_seconds() <= 600 for t in memory['timestamps']])
        txn_count_1hr = len(memory['timestamps'])

        stats = {
            'rolling_avg': rolling_avg,
            'rolling_std': rolling_std,
            'rolling_sum': rolling_sum,
            'txn_count_30s': txn_count_30s,
            'txn_count_10min': txn_count_10min,
            'txn_count_1hr': txn_count_1hr,
            'intl_ratio': txn.get('flag_amount', 0)  # placeholder, can be improved
        }

        # Check violations
        violations = check_rule_violation(txn, stats)
        flagged = len(violations) > 0
        flagged_list.append(flagged)

        # Append audit log
        for v in violations:
            log_entry = {
                'TransactionIndex': idx,
                'CustomerId': txn['CustomerId'],
                'FromAccountNo': txn['FromAccountNo'],
                'rule_triggered': v['rule'],
                'details': v
            }
            audit_logs.append(log_entry)

        # Update account memory
        memory['timestamps'].append(now)
        memory['amounts'].append(txn['transaction_amount'])

    df['flagged'] = flagged_list

    audit_df = pd.DataFrame(audit_logs)
    audit_path = os.path.join('data', 'audit_logs.csv')
    audit_df.to_csv(audit_path, index=False)

    return df

if __name__ == "__main__":
    DATA_PATH = os.path.join("data", "engineered_transaction_features.csv")
    df = pd.read_csv(DATA_PATH)
    df_flagged = evaluate_transactions(df)
    df_flagged.to_csv(os.path.join("data", "rule_violations.csv"), index=False)
    print("Rule evaluation completed. Flags and audit logs saved.")
