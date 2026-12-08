# scripts/leakage_demo.py
import pandas as pd

loans = pd.read_parquet("data/raw/loans.parquet")
payments = pd.read_parquet("data/raw/payments.parquet")
features = pd.read_parquet("data/features/user_features.parquet")

# WRONG join: ignore the application date, take each user's latest snapshot
latest = features.sort_values("event_timestamp").groupby("user_id").tail(1)
leaky = loans.merge(latest[["user_id", "num_payments"]], on="user_id")

# same check as the test
pairs = leaky[["loan_id", "user_id", "application_date"]].merge(payments, on="user_id")
allowed = pairs[pairs["payment_date"] < pairs["application_date"]].groupby("loan_id").size()
check = leaky.set_index("loan_id").join(allowed.rename("allowed"))
check["allowed"] = check["allowed"].fillna(0)
leaked = check[check["num_payments"] > check["allowed"]]

print(f"loans that saw the future: {len(leaked)} of {len(check)} ({len(leaked) / len(check):.0%})")
print(leaked[["user_id", "application_date", "allowed", "num_payments"]].head())

# overwrite the real training set with the leaky one, to see the test fail
# leaky.to_parquet("data/training/training_set.parquet", index=False)
# print("saved LEAKY training set to data/training/training_set.parquet")