"""Bài 1: thêm tanh, exp, mean vào bộ autograd của chương 04.

Chạy:  python loi-giai/code/ch04/lg04_autograd_ops.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch04"))
from autograd import Tensor  # noqa: E402


def tanh(self):
    out = Tensor(np.tanh(self.data), (self,))

    def back():
        self.grad += out.grad * (1 - out.data**2)

    out._backward = back
    return out


def exp(self):
    out = Tensor(np.exp(self.data), (self,))

    def back():
        self.grad += out.grad * out.data

    out._backward = back
    return out


def mean(self):
    """Trung bình mọi phần tử, trả về một số."""
    out = Tensor(self.data.mean(), (self,))

    def back():
        self.grad += out.grad / self.data.size  # mỗi phần tử góp 1/n

    out._backward = back
    return out


# Gắn thêm vào lớp Tensor, tương đương với việc viết ba phương thức này trong autograd.py.
Tensor.tanh, Tensor.exp, Tensor.mean = tanh, exp, mean

if __name__ == "__main__":
    x = Tensor([[0.0, 1.0], [-1.0, 2.0]])
    y = x.tanh().exp().mean()
    y.backward()
    print(f"y = {y.data:.4f}")
    print(np.round(x.grad, 4))
