"""Độ lệch chuẩn của tín hiệu qua 30 lớp ReLU với các cách khởi tạo khác nhau.

Chạy:  python code/ch04/init_demo.py
"""
import torch


def layer_stds(scale, depth=30, width=256, norm=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(512, width, generator=g)
    stds = []
    for _ in range(depth):
        x = torch.relu(x @ (torch.randn(width, width, generator=g) * scale))
        if norm:
            x = torch.nn.functional.layer_norm(x, (width,))
        stds.append(x.std().item())
    return stds


if __name__ == "__main__":
    w = 256
    for name, scale, norm in [
        ("quá nhỏ (0.01)", 0.01, False),
        ("quá lớn (1/sqrt(n)*3)", 3 / w**0.5, False),
        ("He: sqrt(2/n)", (2 / w) ** 0.5, False),
        ("quá nhỏ + LayerNorm", 0.01, True),
    ]:
        s = layer_stds(scale, norm=norm)
        print(f"{name:24s} lớp 1={s[0]:.2e}  lớp 10={s[9]:.2e}  lớp 30={s[29]:.2e}")
