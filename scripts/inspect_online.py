import sqlite3

conn = sqlite3.connect("data/online_store.db")
table = "credit_risk_user_payment_features"

print("tables:", conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall())
print("columns:", [row[1] for row in conn.execute(f"PRAGMA table_info({table})")])
print("rows:", conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

for row in conn.execute(f"SELECT feature_name, event_ts, created_ts FROM {table} LIMIT 7"):
    print(row)

conn.close()