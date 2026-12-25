"""Bài 5: thêm bước loại đơn có số tiền âm, vẫn đếm đủ mọi dòng.

Đây là `clean` và `CleanReport` của chương, sửa thẳng bốn chỗ (đánh dấu MỚI).

Chạy:  python loi-giai/code/ch01/lg01_loc_so_am.py
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch01"))
from pipeline import make_raw  # noqa: E402


@dataclass(frozen=True)
class CleanReport:
    rows_in: int
    duplicates: int
    bad_amount: int
    bad_date: int
    negative_amount: int  # MỚI
    rows_out: int


def clean(raw):
    df = raw.drop_duplicates(subset="order_id").copy()
    duplicates = len(raw) - len(df)

    df["customer"] = df["customer"].str.strip().str.lower().str.capitalize()
    text = df["amount"].astype(str)
    valid = text.str.fullmatch(r"-?(\d+|\d{1,3}(\.\d{3})+)", na=False)
    df["amount"] = pd.to_numeric(
        text.where(valid).str.replace(".", "", regex=False), errors="coerce"
    )
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")

    bad_amount = df["amount"].isna()
    bad_date = df["date"].isna() & ~bad_amount
    negative = (df["amount"] < 0) & ~bad_amount & ~bad_date  # MỚI
    out = df[~bad_amount & ~bad_date & ~negative].reset_index(drop=True)  # MỚI
    out["amount"] = out["amount"].astype("int64")

    report = CleanReport(
        len(raw),
        duplicates,
        int(bad_amount.sum()),
        int(bad_date.sum()),
        int(negative.sum()),  # MỚI
        len(out),
    )
    return out, report


def make_raw_with_negatives():
    raw = make_raw()
    raw.loc[raw["order_id"] < 30, "amount"] = "-500.000"  # ghi đè có chủ đích, kể cả bản trùng
    return raw


if __name__ == "__main__":
    _, r = clean(make_raw_with_negatives())
    print(r)
    total = r.duplicates + r.bad_amount + r.bad_date + r.negative_amount + r.rows_out
    print(f"đầu vào={r.rows_in}  tổng các nhóm={total}")
