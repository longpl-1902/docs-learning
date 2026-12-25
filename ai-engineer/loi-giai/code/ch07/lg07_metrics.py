"""Bài 2: recall@3, MRR và nDCG@3 tính tay, đối chiếu với hàm của chương.

Chạy:  python loi-giai/code/ch07/lg07_metrics.py
"""
from math import log2
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch07"))

from search import mrr, ndcg_at_k, recall_at_k

RANKED = ["d", "a", "e", "b", "c"]
RELEVANT = ["a", "b"]


def by_hand():
    recall = 1 / 2  # top 3 là d, a, e: chỉ thấy a trong hai mục đúng
    reciprocal = 1 / 2  # mục đúng đầu tiên ở hạng 2
    dcg = 1 / log2(2 + 1)  # một mục đúng ở hạng 2
    ideal = 1 / log2(1 + 1) + 1 / log2(2 + 1)  # xếp hoàn hảo: hạng 1 và 2
    return recall, reciprocal, dcg / ideal


def main():
    lib = recall_at_k(RANKED, RELEVANT, 3), mrr(RANKED, RELEVANT), ndcg_at_k(RANKED, RELEVANT, 3)
    for name, hand, value in zip(("recall@3", "MRR", "nDCG@3"), by_hand(), lib):
        print(f"{name:9s} tay={hand:.4f}  hàm={value:.4f}")


if __name__ == "__main__":
    main()
