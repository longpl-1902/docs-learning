"""Bài 5: BatchNorm cho đầu vào (n, d), đủ hai chế độ train và eval.

Chạy:  python loi-giai/code/ch04/lg04_batchnorm.py
"""
import torch
import torch.nn as nn


class BatchNorm(nn.Module):
    def __init__(self, d, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        # buffer: lưu cùng model nhưng không phải tham số học bằng gradient
        self.register_buffer("running_mean", torch.zeros(d))
        self.register_buffer("running_var", torch.ones(d))

    def forward(self, x):
        if self.training:
            if len(x) < 2:  # phương sai của một mẫu không xác định, PyTorch cũng ném lỗi
                raise ValueError("chế độ train cần ít nhất 2 mẫu")
            mean, var = x.mean(0), x.var(0, unbiased=False)  # chuẩn hóa bằng phương sai chia n
            with torch.no_grad():
                m = self.momentum
                self.running_mean.mul_(1 - m).add_(m * mean)
                self.running_var.mul_(1 - m).add_(m * x.var(0, unbiased=True))  # PyTorch: chia n-1
        else:
            mean, var = self.running_mean, self.running_var
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


if __name__ == "__main__":
    torch.manual_seed(0)
    ours, ref = BatchNorm(4), nn.BatchNorm1d(4)
    for _ in range(20):
        x = torch.randn(8, 4) * 3 + 5
        ours(x), ref(x)
    ours.eval(), ref.eval()
    x = torch.randn(8, 4) * 3 + 5
    print(f"eval, sai lệch lớn nhất so với PyTorch: {(ours(x) - ref(x)).abs().max().item():.1e}")
    one = x[:1]
    print("eval, một mẫu đứng riêng hay trong batch cho cùng kết quả:", torch.allclose(ours(one), ours(x)[:1]))
    ours.train()
    print("train, mẫu đầu trong batch 8:", ours(x)[0].detach().numpy().round(2))
    print("train, mẫu đầu trong batch 3:", ours(x[:3])[0].detach().numpy().round(2))
