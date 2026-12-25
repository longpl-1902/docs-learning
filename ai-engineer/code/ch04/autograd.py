"""Bộ máy autograd trên mảng NumPy, khoảng 70 dòng. Đây là lõi ý tưởng của PyTorch.

Chạy:  python code/ch04/autograd.py
"""
import numpy as np


def unbroadcast(g, shape):
    """Broadcasting nhân bản dữ liệu ở lượt tiến, nên lượt lùi phải cộng dồn lại."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class Tensor:
    def __init__(self, data, parents=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._parents, self._backward = parents, lambda: None

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def back():
            self.grad += unbroadcast(out.grad, self.data.shape)
            other.grad += unbroadcast(out.grad, other.data.shape)

        out._backward = back
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def back():
            self.grad += unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += unbroadcast(out.grad * self.data, other.data.shape)

        out._backward = back
        return out

    def __matmul__(self, other):  # chỉ hỗ trợ ma trận 2 chiều
        out = Tensor(self.data @ other.data, (self, other))

        def back():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = back
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0), (self,))

        def back():
            self.grad += out.grad * (self.data > 0)

        out._backward = back
        return out

    def cross_entropy(self, y):
        n = len(y)
        z = self.data - self.data.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        out = Tensor(-logp[np.arange(n), y].mean(), (self,))

        def back():
            g = np.exp(logp)
            g[np.arange(n), y] -= 1
            self.grad += out.grad * g / n

        out._backward = back
        return out

    def backward(self):
        order, seen = [], set()

        def visit(t):  # thứ tự topo: mọi cha đứng trước con
            if id(t) not in seen:
                seen.add(id(t))
                for p in t._parents:
                    visit(p)
                order.append(t)

        visit(self)
        self.grad = np.ones_like(self.data)
        for t in reversed(order):
            t._backward()


if __name__ == "__main__":
    from sklearn.datasets import make_moons

    X, y = make_moons(400, noise=0.15, random_state=0)
    rng = np.random.default_rng(0)
    W1, b1 = Tensor(rng.normal(size=(2, 32)) * np.sqrt(2 / 2)), Tensor(np.zeros(32))
    W2, b2 = Tensor(rng.normal(size=(32, 2)) * np.sqrt(2 / 32)), Tensor(np.zeros(2))
    params = [W1, b1, W2, b2]
    for step in range(501):
        logits = (Tensor(X) @ W1 + b1).relu() @ W2 + b2
        loss = logits.cross_entropy(y)
        for p in params:
            p.grad = np.zeros_like(p.data)
        loss.backward()
        for p in params:
            p.data -= 0.5 * p.grad
        if step % 100 == 0:
            acc = (logits.data.argmax(1) == y).mean()
            print(f"bước {step:3d}  loss={loss.data:.4f}  accuracy={acc:.3f}")
