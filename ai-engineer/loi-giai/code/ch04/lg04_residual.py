"""Bài 6: chuẩn gradient ở lớp đầu của mạng 30 lớp, có và không có kết nối tắt.

Chạy:  python loi-giai/code/ch04/lg04_residual.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepNet(nn.Module):
    def __init__(self, residual, he=False, norm=False, depth=30, width=64):
        super().__init__()
        self.residual = residual
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(width) if norm else nn.Identity() for _ in range(depth))
        self.final = nn.LayerNorm(width) if norm else nn.Identity()
        self.head = nn.Linear(width, 10)
        if he:
            for layer in self.layers:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        for layer, norm in zip(self.layers, self.norms):
            h = F.relu(layer(norm(x)))
            x = x + h if self.residual else h
        return self.head(self.final(x))


def first_layer_grad_norm(seed=0, **kwargs):
    torch.manual_seed(seed)
    model = DeepNet(**kwargs)
    x, y = torch.randn(128, 64), torch.randint(0, 10, (128,))
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    return model.layers[0].weight.grad.norm().item(), loss.item()


if __name__ == "__main__":
    for name, kw in [
        ("khởi tạo mặc định, không nối tắt", dict(residual=False)),
        ("khởi tạo mặc định, có nối tắt", dict(residual=True)),
        ("He, không nối tắt", dict(residual=False, he=True)),
        ("He, có nối tắt", dict(residual=True, he=True)),
        ("He, nối tắt + LayerNorm", dict(residual=True, he=True, norm=True)),
    ]:
        g, loss = first_layer_grad_norm(**kw)
        print(f"{name:34s} |g lớp 1|={g:.2e}  loss đầu={loss:.3g}")
