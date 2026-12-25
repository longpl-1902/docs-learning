"""Bài 6: bảng nhầm lẫn của judge trên 100 nhãn người. Số liệu là giả định để luyện tính.

Chạy:  python loi-giai/code/ch07/lg07_judge.py
"""
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch07"))

from eval_stats import cohen_kappa, corrected_rate, corrected_rate_ci, wilson

TP, FN, FP, TN = 54, 6, 10, 30  # người đạt/judge đạt, đạt/không, không/đạt, không/không
N_ALL, PASS_ALL = 1000, 680  # judge chấm 1000 câu chưa có nhãn, báo đạt 680


def labels():
    human = np.repeat([True, True, False, False], [TP, FN, FP, TN])
    judge = np.repeat([True, False, True, False], [TP, FN, FP, TN])
    return human, judge


def main():
    human, judge = labels()
    sens, spec = TP / (TP + FN), TN / (TN + FP)
    print(f"sens={sens:.3f}  spec={spec:.3f}  đồng thuận thô={(TP + TN) / 100:.2f}  kappa={cohen_kappa(human, judge):.3f}")
    observed = PASS_ALL / N_ALL
    judge_all = np.arange(N_ALL) < PASS_ALL
    point, lo, hi = corrected_rate_ci(judge_all, judge, human, n_boot=4000)
    print(f"judge báo {observed:.1%}; công thức: ({observed:.2f} + {spec:.2f} - 1) / ({sens:.2f} + {spec:.2f} - 1) "
          f"= {corrected_rate(observed, sens, spec):.1%}")
    print(f"hiệu chỉnh {point:.1%}  95% CI=[{lo:.1%}, {hi:.1%}]")
    lo, hi = wilson(TP + FN, 100)
    print(f"chỉ 100 nhãn người: {(TP + FN) / 100:.1%}  Wilson 95% CI=[{lo:.1%}, {hi:.1%}]")


if __name__ == "__main__":
    main()
