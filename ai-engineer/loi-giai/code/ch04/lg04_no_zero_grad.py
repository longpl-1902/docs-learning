"""Bài 3: bỏ zero_grad() thì chuyện gì xảy ra.

Chạy:  python loi-giai/code/ch04/lg04_no_zero_grad.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch04"))
from train_digits import SmallCNN, evaluate, load  # noqa: E402


def run(zero_grad, clip=True, epochs=15, lr=3e-3):
    """Trả về (val_loss, val_acc, chuẩn gradient) sau mỗi epoch. clip=True giống vòng train của chương."""
    torch.manual_seed(0)
    (Xtr, ytr), (Xva, yva), _ = load(0)
    model = SmallCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    history = []
    for _ in range(epochs):
        model.train()
        for i in torch.randperm(len(ytr)).split(64):
            if zero_grad:
                opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(Xtr[i]), ytr[i]).backward()
            if clip:  # co .grad TẠI CHỖ nếu chuẩn lớn hơn 1
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        norm = torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item()
        history.append((*evaluate(model, Xva, yva), norm))
    return history


if __name__ == "__main__":
    runs = [run(True), run(False), run(False, clip=False)]
    print("      |     có zero_grad    |  bỏ, còn clip       |  bỏ cả clip")
    print("epoch |   loss   acc    |g| |   loss   acc    |g| |   loss   acc    |g|")
    for e in (0, 1, 2, 4, 9, 14):
        cells = [f"{h[e][0]:6.4f} {h[e][1]:.3f} {h[e][2]:6.2f}" for h in runs]
        print(f"{e:5d} | " + " | ".join(cells))
