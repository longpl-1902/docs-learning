"""Bài 4: Adam viết bằng NumPy, so từng bước với torch.optim.Adam.

Chạy:  python loi-giai/code/ch04/lg04_adam.py
"""
import numpy as np
import torch


class Adam:
    def __init__(self, params, lr=1e-2, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.betas, self.eps = params, lr, betas, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        b1, b2 = self.betas
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m[:] = b1 * m + (1 - b1) * g
            v[:] = b2 * v + (1 - b2) * g * g
            m_hat = m / (1 - b1**self.t)  # bù việc m, v bắt đầu từ 0
            v_hat = v / (1 - b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)  # eps nằm NGOÀI căn


def compare(steps=200, seed=0):
    """Hồi quy tuyến tính trên dữ liệu giả. Trả về sai lệch tham số lớn nhất ở từng bước."""
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(64, 5)), rng.normal(size=64)
    w, b = rng.normal(size=5), np.zeros(1)
    tw, tb = (torch.tensor(p.copy(), requires_grad=True) for p in (w, b))
    ours, ref = Adam([w, b]), torch.optim.Adam([tw, tb], lr=1e-2)
    diffs = []
    for _ in range(steps):
        err = X @ w + b - y
        ours.step([2 * X.T @ err / len(y), np.array([2 * err.mean()])])
        ref.zero_grad()
        ((torch.tensor(X) @ tw + tb - torch.tensor(y)) ** 2).mean().backward()
        ref.step()
        diffs.append(max(np.abs(w - tw.detach().numpy()).max(), np.abs(b - tb.detach().numpy()).max()))
    return diffs


if __name__ == "__main__":
    d = compare()
    for t in (1, 10, 100, 200):
        print(f"bước {t:3d}  sai lệch lớn nhất={d[t - 1]:.1e}")
