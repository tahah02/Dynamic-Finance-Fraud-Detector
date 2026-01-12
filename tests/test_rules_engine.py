import pandas as pd
import unittest
from backend.rules_engine import evaluate_transactions

class TestRulesEngine(unittest.TestCase):

    def test_monthly_limit_exceedance(self):
        data = {
            'CreateDate': ['2023-01-15', '2023-01-20', '2023-02-10', '2023-02-15'],
            'CustomerId': [1, 1, 1, 1],
            'FromAccountNo': ['A1', 'A1', 'A1', 'A1'],
            'transaction_amount': [1000, 2000, 500, 3000],
            'TransferType': ['S', 'S', 'S', 'S'],
            'BenId': ['B1', 'B2', 'B3', 'B4']
        }
        df = pd.DataFrame(data)
        df_flagged = evaluate_transactions(df.copy())
        # The last transaction should be flagged because the cumulative amount in February (3500)
        # exceeds the total amount in January (3000).
        self.assertTrue(df_flagged.iloc[3]['flagged'])

    def test_unusual_transaction_type(self):
        data = {
            'CreateDate': ['2023-01-15', '2023-01-20', '2023-02-10'],
            'CustomerId': [1, 1, 1],
            'FromAccountNo': ['A1', 'A1', 'A1'],
            'transaction_amount': [1000, 2000, 500],
            'TransferType': ['S', 'S', 'Q'],
            'BenId': ['B1', 'B2', 'B3']
        }
        df = pd.DataFrame(data)
        df_flagged = evaluate_transactions(df.copy())
        # The last transaction should be flagged because the transfer type 'Q' has not been seen before.
        self.assertTrue(df_flagged.iloc[2]['flagged'])

    def test_new_beneficiary_check(self):
        data = {
            'CreateDate': ['2023-01-15', '2023-01-20', '2023-02-10'],
            'CustomerId': [1, 1, 1],
            'FromAccountNo': ['A1', 'A1', 'A1'],
            'transaction_amount': [1000, 2000, 500],
            'TransferType': ['S', 'S', 'S'],
            'BenId': ['B1', 'B1', 'B2']
        }
        df = pd.DataFrame(data)
        df_flagged = evaluate_transactions(df.copy())
        # The last transaction should be flagged because 'B2' is a new beneficiary.
        self.assertTrue(df_flagged.iloc[2]['flagged'])

if __name__ == '__main__':
    unittest.main()
