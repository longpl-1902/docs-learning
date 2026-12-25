"""Bài 1: k từ phổ biến nhất, hòa thì theo bảng chữ cái.

Chạy:  python loi-giai/code/ch01/lg01_top_k.py
"""
from collections import Counter


def top_k(words, k):
    if k < 0:
        raise ValueError(f"k phải >= 0, nhận {k}")
    # khóa sắp xếp: số lần giảm dần (đổi dấu), rồi từ tăng dần
    ranked = sorted(Counter(words).items(), key=lambda kv: (-kv[1], kv[0]))
    return [word for word, _ in ranked[:k]]


if __name__ == "__main__":
    words = "mèo chó vịt mèo chó mèo gà".split()
    print(top_k(words, 3))
    print(Counter(words).most_common(3), "<- most_common hòa theo thứ tự xuất hiện")
