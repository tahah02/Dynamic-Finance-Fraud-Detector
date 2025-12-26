import os
DATA_FOLDER = "data"
CLEAN_CSV = os.path.join(DATA_FOLDER, "clean.csv")
FEATURE_ENGINEERED_CSV = os.path.join(DATA_FOLDER, "engineered_transaction_features.csv")

def ensure_data_dir():
    os.makedirs(DATA_FOLDER, exist_ok=True)

def get_clean_csv_path():
    return CLEAN_CSV

def get_feature_engineered_path():
    return FEATURE_ENGINEERED_CSV
TRANSFER_TYPE_MAPPING = {
    'S': 'Overseas',
    'I': 'Ajman',
    'L': 'UAE',
    'Q': 'Quick',
    'O': 'Own'
}

TRANSFER_TYPE_ENCODED = {
    'S': 4,
    'I': 1,
    'L': 2,
    'Q': 3,
    'O': 0
}

TRANSFER_TYPE_RISK = {
    'S': 0.9,
    'I': 0.1,
    'L': 0.2,
    'Q': 0.5,
    'O': 0.0
}
