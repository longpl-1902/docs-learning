"""Bài 2: bỏ mặt nạ nhân quả.

Chạy:  python loi-giai/code/ch05/lg05_no_mask.py
"""
import copy

import torch
from lg05_common import build, make_data, print_side_by_side, train_and_track


@torch.no_grad()
def future_leaks(model):
    """Đổi các token sau vị trí 5, xem logits của 5 vị trí đầu có đổi không."""
    model.eval()
    idx = torch.randint(0, 13, (4, 9), generator=torch.Generator().manual_seed(0))
    changed = idx.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 13
    return not torch.allclose(model(idx)[0][:, :5], model(changed)[0][:, :5], atol=1e-6)


@torch.no_grad()
def cache_matches(model):
    """So ở float64: sai số làm tròn nhỏ hẳn so với lỗi thật, nên ngưỡng 1e-9 là đủ."""
    model = copy.deepcopy(model).double().eval()
    idx = torch.randint(0, 13, (4, 9), generator=torch.Generator().manual_seed(0))
    out, caches = model(idx[:, :4])
    outs = [out]
    for t in range(4, 9):
        out, caches = model(idx[:, t : t + 1], caches)
        outs.append(out)
    return torch.allclose(torch.cat(outs, 1), model(idx)[0], rtol=0, atol=1e-9)


if __name__ == "__main__":
    train, test = make_data("+")
    models = [build(causal=c) for c in (True, False)]
    histories = [train_and_track(m, train, test, stop_at=300) for m in models]
    print_side_by_side(["có mặt nạ", "không mặt nạ"], histories)
    for name, m in zip(["có mặt nạ", "không mặt nạ"], models):
        print(f"{name:13s} tương lai lọt về quá khứ: {future_leaks(m)}  KV cache khớp: {cache_matches(m)}")
