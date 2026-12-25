"""Bài 2: tính PSI tay với 3 khoảng rồi đối chiếu với psi_ty_le.

Chạy:  python loi-giai/code/ch08/lg08_psi.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch08"))
from drift import psi_ty_le

REF = [200, 500, 300]  # số mẫu mỗi khoảng lúc huấn luyện
CUR = [50, 250, 200]  # số mẫu mỗi khoảng tuần này


def terms(ref, cur):
    """Từng số hạng (q - p) * ln(q / p)."""
    p, q = np.array(ref) / sum(ref), np.array(cur) / sum(cur)
    return [(float(a), float(b), float((b - a) * np.log(b / a))) for a, b in zip(p, q)]


def main():
    rows = terms(REF, CUR)
    for i, (p, q, term) in enumerate(rows, 1):
        print(f"khoảng {i}: p={p:.2f} q={q:.2f}  (q-p)={q - p:+.2f}  ln(q/p)={np.log(q / p):+.6f}  số hạng={term:.6f}")
    print(f"PSI cộng tay  = {sum(t for _, _, t in rows):.6f}")
    print(f"psi_ty_le     = {psi_ty_le(np.array(REF) / sum(REF), np.array(CUR) / sum(CUR)):.6f}")
    noise = (len(REF) - 1) * (1 / sum(REF) + 1 / sum(CUR))
    print(f"mức PSI do nhiễu khi không drift, xấp xỉ (số ô - 1)(1/n + 1/m) = {noise:.4f}")


if __name__ == "__main__":
    main()
