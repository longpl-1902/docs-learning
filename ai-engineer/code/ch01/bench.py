"""So vòng lặp Python với NumPy. Dự đoán kết quả trước khi chạy.

Chạy:  python code/ch01/bench.py
"""
from time import perf_counter

import numpy as np


def matmul_loop(a, b):
    n, k, m = len(a), len(b), len(b[0])
    out = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0.0
            for t in range(k):
                s += a[i][t] * b[t][j]
            out[i][j] = s
    return out


if __name__ == "__main__":
    n = 200
    rng = np.random.default_rng(0)
    a, b = rng.random((n, n)), rng.random((n, n))
    al, bl = a.tolist(), b.tolist()

    t = perf_counter()
    slow = matmul_loop(al, bl)
    t_loop = perf_counter() - t

    a @ b  # làm nóng, để lần đo sau không tính chi phí khởi tạo
    t = perf_counter()
    for _ in range(100):
        fast = a @ b
    t_np = (perf_counter() - t) / 100

    assert np.allclose(slow, fast)
    print(f"n={n}  loop={t_loop*1e3:.0f} ms  numpy={t_np*1e3:.3f} ms  nhanh gấp {t_loop/t_np:,.0f} lần")
