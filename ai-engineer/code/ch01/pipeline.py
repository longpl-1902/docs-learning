"""Pipeline dữ liệu nhỏ nhưng đủ chuẩn: thô -> sạch -> SQLite -> truy vấn.

Chạy:  python code/ch01/pipeline.py
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CleanReport:
    """Mọi dòng bị loại phải được đếm. Tổng phải khớp với đầu vào."""

    rows_in: int
    duplicates: int
    bad_amount: int
    bad_date: int
    rows_out: int


def make_raw(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Sinh dữ liệu bẩn có kiểm soát: trùng dòng, tiền dạng chữ, ngày hỏng."""
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 180, n), unit="D")
    amount = rng.lognormal(mean=13, sigma=0.8, size=n).round(-3).astype(int)
    df = pd.DataFrame(
        {
            "order_id": np.arange(n),
            "customer": rng.choice(["  An", "an", "Bình ", "BÌNH", "Chi", "Dũng"], n),
            # Kiểu viết tiền ở Việt Nam: 1.250.000
            "amount": [f"{a:,}".replace(",", ".") for a in amount],
            "date": dates.strftime("%d/%m/%Y"),
        }
    )
    df.loc[rng.choice(n, n // 50, replace=False), "amount"] = "không rõ"
    df.loc[rng.choice(n, n // 50, replace=False), "date"] = "31/02/2026"
    dup = df.sample(n // 20, random_state=seed)
    return pd.concat([df, dup], ignore_index=True)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleanReport]:
    """Hàm thuần: không sửa `raw`, cùng đầu vào luôn cho cùng đầu ra."""
    df = raw.drop_duplicates(subset="order_id").copy()
    duplicates = len(raw) - len(df)

    df["customer"] = df["customer"].str.strip().str.lower().str.capitalize()
    # Chỉ nhận số nguyên, hoặc dấu chấm ngăn đúng từng nhóm ba chữ số. "1250.5" là hỏng.
    text = df["amount"].astype(str)
    valid = text.str.fullmatch(r"-?(\d+|\d{1,3}(\.\d{3})+)", na=False)
    df["amount"] = pd.to_numeric(
        text.where(valid).str.replace(".", "", regex=False), errors="coerce"
    )
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")

    bad_amount = df["amount"].isna()
    bad_date = df["date"].isna() & ~bad_amount  # tránh đếm một dòng hai lần
    out = df[~bad_amount & ~bad_date].reset_index(drop=True)
    out["amount"] = out["amount"].astype("int64")

    report = CleanReport(
        len(raw), duplicates, int(bad_amount.sum()), int(bad_date.sum()), len(out)
    )
    return out, report


TOP_PER_MONTH = """
WITH monthly AS (
    SELECT strftime('%Y-%m', date) AS month, customer, SUM(amount) AS total
    FROM orders
    GROUP BY month, customer
)
SELECT month, customer, total
FROM (
    SELECT *, RANK() OVER (PARTITION BY month ORDER BY total DESC) AS rnk
    FROM monthly
)
WHERE rnk = 1
ORDER BY month;
"""


def top_customer_per_month(df: pd.DataFrame) -> pd.DataFrame:
    con = sqlite3.connect(":memory:")
    try:
        df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_sql("orders", con, index=False)
        return pd.read_sql(TOP_PER_MONTH, con)
    finally:
        con.close()


if __name__ == "__main__":
    data, rep = clean(make_raw())
    print(rep)
    print(top_customer_per_month(data).to_string(index=False))
