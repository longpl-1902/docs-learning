"""Phát hiện drift: PSI (lệch nhiều hay ít) và kiểm định KS (có lệch hay không).

Ngưỡng PSI 0,1 / 0,25 là quy ước kinh nghiệm, không phải định luật.
Cả hai chỉ nhìn đầu vào, nên không thấy được concept drift: muốn thấy phải có nhãn.
Giá trị thiếu được đếm riêng, PSI và KS chỉ chạy trên phần có giá trị.

Chạy:  python code/ch08/drift.py
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from train_model import FEATURES, make_data, train, true_prob


MAX_MISSING_GAP = 0.05  # tỷ lệ thiếu đổi quá 5 điểm phần trăm thì cảnh báo (tự chỉnh theo bài toán)
CEIL_N, CEIL_SEED = 400_000, 7777


def psi_ty_le(p, q, eps=1e-6):
    """PSI giữa hai bộ tỷ lệ theo ô. eps chặn log(0) khi một ô rỗng."""
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi(ref, cur, bins=10):
    """PSI của một đặc trưng, chia ô theo phân vị của ref. Hai ô ngoài cùng mở ra vô cực.

    Bỏ giá trị thiếu (xem ks_report). Một bên không còn giá trị nào thì trả nan.
    """
    ref, cur = pd.Series(ref).dropna().to_numpy(), pd.Series(cur).dropna().to_numpy()
    if not len(ref) or not len(cur):
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    count = lambda x: np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x)
    return psi_ty_le(count(ref), count(cur))


def ks_report(ref, cur, alpha=0.05):
    """Kiểm từng cột, hiệu chỉnh Bonferroni: ngưỡng p = alpha / số cột.

    ks_bao: KS thấy phân phối (của phần có giá trị) đã lệch.
    thieu_bat_thuong: tỷ lệ thiếu đổi quá MAX_MISSING_GAP.
    drift: một trong hai, hoặc không còn giá trị nào để so.
    """
    threshold = alpha / ref.shape[1]
    rows = []
    for name in ref.columns:
        a, b = ref[name].dropna(), cur[name].dropna()
        missing_ref, missing_cur = float(ref[name].isna().mean()), float(cur[name].isna().mean())
        empty = not len(a) or not len(b)
        result = None if empty else ks_2samp(a, b)
        ks_flag = bool(result and result.pvalue < threshold)
        missing_flag = abs(missing_cur - missing_ref) > MAX_MISSING_GAP
        rows.append({"feature": name,
                     "ks": None if empty else float(result.statistic), "p": None if empty else float(result.pvalue),
                     "ks_bao": ks_flag, "thieu_ref": missing_ref, "thieu_cur": missing_cur,
                     "thieu_bat_thuong": missing_flag, "drift": ks_flag or missing_flag or empty})
    return rows


def ceiling(shift=0.0, concept=False):
    """Accuracy kỳ vọng cao nhất có thể: trung bình max(p, 1-p) trên mẫu lớn.

    Chỉ tính được vì dữ liệu giả lập cho biết xác suất thật p.
    """
    X, _ = make_data(CEIL_N, CEIL_SEED, shift=shift, concept=concept)
    p = true_prob(X, concept)
    return float(np.maximum(p, 1 - p).mean())


def main():
    model, _ = train(0)
    scenarios = [  # (tên, cỡ mẫu, tham số của cur, cột bị hỏng và tỷ lệ mất)
        ("A/A: cùng phân phối", 5000, {}, None),
        ("Lệch đầu vào (shift=0.6)", 5000, {"shift": 0.6}, None),
        ("Concept drift: X như cũ, quan hệ X -> y đổi", 5000, {"concept": True}, None),
        ("Mẫu rất lớn, lệch rất nhỏ (shift=0.05)", 200_000, {"shift": 0.05}, None),
        ("Cột hỏng: 40% ngay_con_lai bị mất", 5000, {}, ("ngay_con_lai", 0.4)),
    ]
    print("Dữ liệu GIẢ LẬP. KS dùng Bonferroni: báo khi p < 0.05/5 = 0.01.")
    print("Quy ước PSI: < 0.1 ổn, 0.1-0.25 theo dõi, > 0.25 lệch đáng kể.")
    for i, (name, n, change, broken) in enumerate(scenarios):
        ref, yref = make_data(n, seed=100 + 2 * i)
        cur, ycur = make_data(n, seed=101 + 2 * i, **change)
        if broken:
            column, share = broken
            cur.loc[cur.sample(frac=share, random_state=0).index, column] = np.nan
        print(f"\n== {name}, n={n} mỗi bên")
        print(f"{'đặc trưng':<22}{'PSI':>8}{'KS':>8}{'p':>11}  KS báo")
        rows = ks_report(ref, cur)
        for row in rows:
            f = row["feature"]
            stats = f"{'--':>8}{'--':>11}" if row["ks"] is None else f"{row['ks']:>8.4f}{row['p']:>11.2e}"
            print(f"{f:<22}{psi(ref[f], cur[f]):>8.4f}{stats}  {'CÓ' if row['ks_bao'] else '-'}")
        missing = [r for r in rows if r["thieu_bat_thuong"]]
        for r in missing:
            print(f"CẢNH BÁO thiếu dữ liệu: {r['feature']} ref={r['thieu_ref']:.1%} cur={r['thieu_cur']:.1%}")
        if not missing:
            print(f"thiếu dữ liệu: không cột nào đổi quá {MAX_MISSING_GAP:.0%}")

        acc = lambda X, y: (model.predict(X[FEATURES]) == y).mean()
        complete = cur.notna().all(axis=1)
        print(f"accuracy (cần nhãn): ref={acc(ref, yref):.4f}  cur={acc(cur[complete], ycur[complete.to_numpy()]):.4f}")
        if not complete.all():
            print(f"  model không nhận NaN: {1 - complete.mean():.1%} số dòng không chấm được, cur tính trên phần còn lại")
        best_ref, best_cur = ceiling(), ceiling(change.get("shift", 0.0), change.get("concept", False))
        noise = 1.96 * np.sqrt(best_cur * (1 - best_cur) / complete.sum())
        print(f"trần kỳ vọng       : ref={best_ref:.4f}  cur={best_cur:.4f}  "
              f"(accuracy đo trên {complete.sum()} mẫu dao động khoảng ±{noise:.3f} (95%))")


if __name__ == "__main__":
    main()
