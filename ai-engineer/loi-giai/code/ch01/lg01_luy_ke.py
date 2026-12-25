"""Bài 6: doanh thu lũy kế theo tháng của từng khách bằng window function.

Chạy:  python loi-giai/code/ch01/lg01_luy_ke.py
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch01"))
from pipeline import clean, make_raw  # noqa: E402

RUNNING_TOTAL = """
WITH monthly AS (
    SELECT customer, strftime('%Y-%m', date) AS month, SUM(amount) AS total
    FROM orders
    GROUP BY customer, month
)
SELECT customer, month, total,
       SUM(total) OVER (PARTITION BY customer ORDER BY month) AS running_total
FROM monthly
ORDER BY customer, month;
"""


def running_total(df):
    con = sqlite3.connect(":memory:")
    try:
        df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_sql("orders", con, index=False)
        return pd.read_sql(RUNNING_TOTAL, con)
    finally:
        con.close()


if __name__ == "__main__":
    data, _ = clean(make_raw())
    result = running_total(data)
    print(result[result["customer"] == "An"].to_string(index=False))
