"""Bài 7: năm lỗi mẫu cài vào vòng huấn luyện chữ số, kèm triệu chứng đo được.

Chạy:  python loi-giai/code/ch04/lg04_bugs.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch04"))
from train_digits import SmallCNN, load  # noqa: E402

BUGS = {
    "none": "không có lỗi",
    "softmax": "1. softmax trước cross_entropy",
    "shuffle": "2. xáo nhãn lệch với ảnh",
    "no_step": "3. quên opt.step()",
    "no_eval": "4. quên model.eval()",
    "prep": "5. tiền xử lý lệch khi đánh giá",
}


def run(bug, epochs=10):
    torch.manual_seed(0)
    (Xtr, ytr), (Xva, yva), _ = load(0)
    if bug == "shuffle":
        ytr = ytr[torch.randperm(len(ytr))]
    if bug == "prep":
        Xva = Xva * 2 - 1  # nơi đánh giá chuẩn hóa về [-1, 1], nơi train dùng [0, 1]
    model = SmallCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(epochs):
        model.train()
        total = 0.0
        for i in torch.randperm(len(ytr)).split(64):
            opt.zero_grad()
            out = model(Xtr[i])
            if bug == "softmax":
                out = out.softmax(1)
            loss = F.cross_entropy(out, ytr[i])
            loss.backward()
            if bug != "no_step":
                opt.step()
            total += loss.item() * len(i)
    if bug != "no_eval":
        model.eval()
    with torch.no_grad():
        a, b = (model(Xva).argmax(1) for _ in range(2))
    acc = (a == yva).float().mean().item()
    return total / len(ytr), acc, int((a != b).sum())


if __name__ == "__main__":
    for bug, name in BUGS.items():
        loss, acc, changed = run(bug)
        print(f"{name:32s} train_loss={loss:.3f}  val_acc={acc:.3f}  đổi dự đoán giữa 2 lần chạy={changed}")
