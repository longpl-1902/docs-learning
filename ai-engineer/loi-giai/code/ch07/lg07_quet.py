"""Bài 4: quét max_chars và overlap trên câu dev. Không đụng tới câu test.

Chạy:  python loi-giai/code/ch07/lg07_quet.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch07"))

from chunking import chunk_by_section, load_corpus, section_spans
from search import HERE, Index, evaluate, load_questions


def sweep(sizes=(120, 160, 220, 600), overlaps=(0, 40)):
    docs = load_corpus(HERE / "corpus")
    dev = [q for q in load_questions() if q["muc_dung"] and q["id"] % 2 == 0]
    rows = []
    for size in sizes:
        for overlap in overlaps:
            chunks = [c for d, doc in docs.items() for c in chunk_by_section(d, doc, size, overlap)]
            result = evaluate(Index(chunks, dim=8), docs, dev, "hybrid")
            rows.append((size, overlap, len(chunks), int(result[:, 3].sum()), len(dev), result[:, 2].mean()))
    return rows


def main():
    docs = load_corpus(HERE / "corpus")
    longest = max(b - a for doc in docs.values() for _, a, b in section_spans(doc.text))
    print(f"mục dài nhất: {longest} ký tự")
    print("max_chars  overlap  số chunk  trúng trong 1500 ký tự  nDCG@5 (không so ngang)")
    for size, overlap, n, found, total, ndcg in sweep():
        print(f"{size:9d}  {overlap:7d}  {n:8d}  {f'{found}/{total}':>22s}  {ndcg:6.3f}")


if __name__ == "__main__":
    main()
