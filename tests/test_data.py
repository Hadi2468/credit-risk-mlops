import pandas as pd
import sqlite3


RAW = "data/raw"
FEATURES_FILE = "data/features/user_features.parquet"
ONLINE_DB = "feature_repo/data/online_store.db"
TRAINING_FILE = "data/training/training_set.parquet"

N_USERS = 2000
N_SNAPSHOTS = 8
N_FEATURES = 7


def test_payment_id_is_unique():
    payments = pd.read_parquet(f"{RAW}/payments.parquet")
    assert payments["payment_id"].is_unique, "duplicate payment_id: the same payment was loaded twice"


def test_delay_days_not_negative():
    payments = pd.read_parquet(f"{RAW}/payments.parquet")
    delays = payments["delay_days"].dropna()
    assert (delays >= 0).all(), "negative delay_days found"


def test_every_payment_has_a_known_user():
    payments = pd.read_parquet(f"{RAW}/payments.parquet")
    users = pd.read_parquet(f"{RAW}/users.parquet")
    unknown = ~payments["user_id"].isin(users["user_id"])
    assert unknown.sum() == 0, f"{unknown.sum()} payments belong to unknown users"


def test_feature_table_has_one_row_per_user_per_snapshot():
    features = pd.read_parquet(FEATURES_FILE)
    assert len(features) == N_USERS * N_SNAPSHOTS, f"expected {N_USERS * N_SNAPSHOTS} rows, got {len(features)}"
    duplicated = features.duplicated(subset=["user_id", "event_timestamp"]).sum()
    assert duplicated == 0, f"{duplicated} duplicate (user_id, event_timestamp) rows"


def test_online_store_is_filled():
    conn = sqlite3.connect(ONLINE_DB)
    rows = conn.execute("SELECT COUNT(*) FROM credit_risk_user_payment_features").fetchone()[0]
    conn.close()
    assert rows == N_USERS * N_FEATURES, f"expected {N_USERS * N_FEATURES} online rows, got {rows}"


def test_no_future_payments_in_training_set():
    training = pd.read_parquet(TRAINING_FILE)[["loan_id", "user_id", "num_payments"]]
    loans = pd.read_parquet(f"{RAW}/loans.parquet")[["loan_id", "application_date"]]
    payments = pd.read_parquet(f"{RAW}/payments.parquet")[["user_id", "payment_date"]]

    # 1 every payment of the loan's user, next to the loan's application date
    pairs = loans.merge(training[["loan_id", "user_id"]], on="loan_id").merge(payments, on="user_id")

    # 2 count only the payments before the application date
    allowed = pairs[pairs["payment_date"] < pairs["application_date"]].groupby("loan_id").size()

    # 3 compare with what the training set saw
    check = training.set_index("loan_id").join(allowed.rename("allowed"))
    check["allowed"] = check["allowed"].fillna(0)
    leaked = check[check["num_payments"] > check["allowed"]]

    assert len(leaked) == 0, f"{len(leaked)} loans saw payments after their application date"
    