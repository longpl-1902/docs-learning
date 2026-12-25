"""Bài 1: tính tay BM25 cho ba tài liệu, rồi đối chiếu với lớp BM25 của chương.

Chạy:  python loi-giai/code/ch07/lg07_bm25.py
"""
from math import log
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch07"))

from search import BM25, tokenize

DOCS = ["dầm thép dầm", "cột thép", "sàn bê tông dự ứng lực"]
QUERY = "dầm thép"


def by_hand(docs, query, k1=1.5, b=0.75):
    """Viết đúng công thức, không dùng numpy. Trả về một điểm cho mỗi tài liệu."""
    words = [tokenize(d) for d in docs]
    avg = sum(map(len, words)) / len(words)
    scores = [0.0] * len(docs)
    for term in set(tokenize(query)):
        n = sum(term in w for w in words)
        idf = log(1 + (len(docs) - n + 0.5) / (n + 0.5))
        for i, w in enumerate(words):
            tf = w.count(term)
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(w) / avg))
    return scores


def main():
    for doc, hand, lib in zip(DOCS, by_hand(DOCS, QUERY), BM25(DOCS).scores(QUERY)):
        print(f"{len(tokenize(doc))} từ  tay={hand:.4f}  BM25={lib:.4f}  {doc!r}")
    for term in ("dầm", "thép"):
        n = sum(term in tokenize(d) for d in DOCS)
        print(f"idf({term}) = {log(1 + (3 - n + 0.5) / (n + 0.5)):.4f}, có trong {n}/3 tài liệu")


if __name__ == "__main__":
    main()
