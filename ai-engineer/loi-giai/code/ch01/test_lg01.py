import numpy as np
from lg01_knn import knn_predict
from lg01_loc_so_am import clean, make_raw_with_negatives
from lg01_luy_ke import running_total
from lg01_softmax import softmax
from lg01_standardize import standardize
from lg01_top_k import top_k
from pipeline import clean as chapter_clean
from pipeline import make_raw
from sklearn.neighbors import KNeighborsClassifier


def test_top_k_orders_by_count():
    assert top_k("b a b c b a".split(), 2) == ["b", "a"]


def test_top_k_breaks_ties_alphabetically():
    assert top_k(["c", "a", "b"], 2) == ["a", "b"]


def test_top_k_edge_cases():
    assert top_k([], 3) == []
    assert top_k(["a"], 0) == []
    assert top_k(["a"], 9) == ["a"]


def test_standardize_handles_constant_column_and_keeps_input():
    X = np.array([[1.0, 0.1], [2.0, 0.1], [3.0, 0.1]])
    before = X.copy()
    Z = standardize(X)
    assert np.allclose(Z.mean(axis=0), 0) and np.allclose(Z[:, 0].std(), 1)
    assert np.allclose(Z[:, 1], 0)
    assert np.array_equal(X, before)


def test_softmax_does_not_overflow():
    P = softmax([[1000.0, 1001.0]])
    assert np.isfinite(P).all()
    assert np.allclose(P, softmax([[0.0, 1.0]]))
    assert np.allclose(P.sum(axis=1), 1)


def test_knn_matches_sklearn():
    rng = np.random.default_rng(0)
    Xtr, Xte = rng.normal(size=(80, 3)), rng.normal(size=(20, 3))
    ytr = rng.integers(0, 3, 80)
    ref = KNeighborsClassifier(5, algorithm="brute").fit(Xtr, ytr).predict(Xte)
    assert np.array_equal(knn_predict(Xtr, ytr, Xte), ref)


def test_negative_rows_are_removed_and_counted():
    out, r = clean(make_raw_with_negatives())
    assert r.negative_amount > 0 and (out["amount"] >= 0).all()
    assert r.rows_in == r.duplicates + r.bad_amount + r.bad_date + r.negative_amount + r.rows_out


def test_without_negatives_same_output_as_chapter():
    out, r = clean(make_raw())
    expected, _ = chapter_clean(make_raw())
    assert r.negative_amount == 0
    assert out.equals(expected)


def test_running_total_matches_pandas():
    df, _ = clean(make_raw_with_negatives())
    got = running_total(df)
    g = df.groupby(["customer", df["date"].dt.strftime("%Y-%m")])["amount"].sum()
    assert got["running_total"].tolist() == g.groupby(level=0).cumsum().tolist()
