# Rule-Based Fraud Detection Implementation

### 1. Monthly Limit Exceedance
- **Logic**: `Current month total amount > historical max monthly total for the user`
- **Goal**: Identifies sudden spikes in monthly spending volume compared to established user history.

### 2. Single Transaction High Amount
- **Logic**: `Transaction amount > 3 × user’s average amount`
- **Goal**: Detects individual transactions that significantly deviate from the user's standard purchasing power.

### 3. International Transaction Flag
- **Logic**: `BankCountry != 'UAE' AND transaction amount > threshold`
- **Goal**: Flags high-value cross-border transfers that exceed predefined risk tolerances.

### 4. Velocity / Burst Transactions
- **Logic**: `txn_count_30s > limit OR txn_count_10min > limit`
- **Goal**: Detects automated scripting, "layering," or rapid-fire unauthorized activity.

### 5. Unusual Transaction Type
- **Logic**: `TransferType not in user_historical_types`
- **Goal**: Flags use of payment methods (e.g., SWIFT vs Local) that the user has never utilized previously.

### 6. High Cumulative Month Spending
- **Logic**: `Monthly cumulative amount > 95th percentile of user’s historical monthly totals`
- **Goal**: Statistical outlier detection for monthly volume, even if the absolute historical max isn't breached.

### 7. FlagAmount / Currency Anomalies
- **Logic**: `Unusual FlagAmount/Currency combination for specific user profile`
- **Goal**: Identifies mismatch in currency usage patterns (e.g., sudden high-volume USD transfers from an AED-only account).

### 8. New Beneficiary Check
- **Logic**: `BenId not in user_beneficiary_history`
- **Goal**: High-sensitivity flagging for the first transaction sent to a new recipient.

### 9. Beneficiary Frequency
- **Logic**: `High frequency of transactions to same BenId within short temporal window`
- **Goal**: Identifies "smurfing" or structured payments to a single entity.

### 10. Transaction Amount to Beneficiary
- **Logic**: `Amount > historical max amount sent to this specific BenId`
- **Goal**: Flags payments that exceed the established relationship value between the sender and receiver.

### 11. Erratic Beneficiary Behavior
- **Logic**: `Irregular/rapid alternating between multiple beneficiaries`
- **Goal**: Detects distribution patterns common in money laundering or account takeover scenarios.

### 12. Cumulative Monthly Amount per Beneficiary
- **Logic**: `Monthly total to specific BenId > historical max for that BenId`
- **Goal**: Caps the exposure risk for individual recipient entities on a monthly basis.



# Project Structure

backend/
├── models/
│   ├── autoencoder.h5
│   ├── if_scaler.pkl
│   ├── isolation_forest.pkl
│   └── scaler.save
├── notebooks/
│   └── EDA_and_Modeling.ipynb
├── data/
│   ├── audit_logs.csv
│   ├── Clean.csv
│   ├── engineered_transaction_features.csv
│   ├── hybrid_decision_output.csv
│   ├── rule_violations.csv
│   ├── transaction_features.csv
│   └── transactionhistory.csv
├── tests/
├── __init__.py
├── autoencoder_model.py
├── feature_engineering.py
├── hybrid_decision.py
├── isolation_forest_model.py
├── predict.py
├── rules_engine.py
└── utils.py

# Root Files
├── ProjectBRD.doc
├── project.md
└── requirements.txt



