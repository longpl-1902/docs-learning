import pandas as pd
from pipeline import clean, make_raw, top_customer_per_month


def test_every_dropped_row_is_accounted_for():
    _, r = clean(make_raw())
    assert r.rows_in == r.duplicates + r.bad_amount + r.bad_date + r.rows_out


def test_clean_does_not_mutate_input_and_is_deterministic():
    raw = make_raw()
    before = raw.copy()
    a, _ = clean(raw)
    b, _ = clean(raw)
    pd.testing.assert_frame_equal(raw, before)
    pd.testing.assert_frame_equal(a, b)


def test_names_are_merged_and_money_is_parsed():
    raw = pd.DataFrame(
        {
            "order_id": [1, 2],
            "customer": ["  An", "AN"],
            "amount": ["1.250.000", "500"],
            "date": ["01/02/2026", "02/02/2026"],
        }
    )
    df, _ = clean(raw)
    assert df["customer"].unique().tolist() == ["An"]
    assert df["amount"].tolist() == [1_250_000, 500]
    assert df["date"].dt.month.tolist() == [2, 2]  # 01/02 là ngày 1 tháng 2


def test_ambiguous_amount_is_counted_not_guessed():
    amounts = ["1.250.000", "500", "-500", "1250.5", "12.50"]
    raw = pd.DataFrame(
        {"order_id": range(5), "customer": "An", "amount": amounts, "date": "01/02/2026"}
    )
    df, r = clean(raw)
    assert df["amount"].tolist() == [1_250_000, 500, -500]
    assert (r.bad_amount, r.rows_out) == (2, 3)


def test_sql_agrees_with_pandas():
    df, _ = clean(make_raw())
    sql = top_customer_per_month(df).set_index("month")["total"]
    g = df.groupby([df["date"].dt.strftime("%Y-%m"), "customer"])["amount"].sum()
    assert sql.to_dict() == g.groupby(level=0).max().to_dict()
