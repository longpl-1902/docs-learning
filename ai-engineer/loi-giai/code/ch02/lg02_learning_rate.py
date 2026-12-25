"""Bài 3: learning rate nào còn hội tụ trên L(w) = 5w^2.

Chạy:  python loi-giai/code/ch02/lg02_learning_rate.py
"""


def descend(lr, steps=100, w=1.0):
    for _ in range(steps):
        w -= lr * 10 * w                           # L'(w) = 10w
    return w


if __name__ == "__main__":
    for lr in (0.05, 0.1, 0.19, 0.2, 0.21):
        print(f"lr={lr:<5}  hệ số mỗi bước={1 - 10 * lr:+.2f}  |w| sau 100 bước={abs(descend(lr)):.1e}")
