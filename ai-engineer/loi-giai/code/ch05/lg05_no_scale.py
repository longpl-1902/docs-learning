"""Bài 1: bỏ phép chia căn d_k.

Chạy:  python loi-giai/code/ch05/lg05_no_scale.py
"""
import torch
from lg05_common import build, make_data, print_side_by_side, train_and_track


def max_weight(d, scale, n=1000, keys=8, seed=0):
    """Trọng số attention lớn nhất (trung bình) khi q, k có phương sai 1."""
    g = torch.Generator().manual_seed(seed)
    q, k = torch.randn(n, 1, d, generator=g), torch.randn(n, keys, d, generator=g)
    score = (q * k).sum(-1)
    return (score / d**0.5 if scale else score).softmax(-1).max(-1).values.mean().item()


@torch.no_grad()
def at_init(data):
    """Điểm attention chưa chia căn của khối đầu, lúc chưa train: (độ lệch chuẩn, trọng số lớn nhất)."""
    model = build().eval()
    x = data[:512, :-1]
    h = model.blocks[0].ln1(model.tok(x) + model.pos(torch.arange(x.size(1))))
    attn = model.blocks[0].attn
    q, k, _ = (t.view(*x.shape, attn.h, -1).transpose(1, 2) for t in attn.qkv(h).chunk(3, -1))
    score = q @ k.transpose(-2, -1)
    last = score[:, :, -1]  # hàng cuối nhìn được mọi vị trí
    return last.std().item(), last.softmax(-1).max(-1).values.mean().item()


if __name__ == "__main__":
    for d in (32, 64, 512):
        print(f"d_k={d:3d}  trọng số lớn nhất: có chia={max_weight(d, True):.2f}  không chia={max_weight(d, False):.2f}")
    train, test = make_data("+")
    std, top = at_init(test)
    print(f"model lúc khởi tạo, không chia: độ lệch chuẩn của điểm={std:.2f}  trọng số lớn nhất={top:.2f} (8 vị trí)")
    histories = [train_and_track(build(scale=s), train, test) for s in (True, False)]
    print_side_by_side(["có chia", "không chia"], histories)
