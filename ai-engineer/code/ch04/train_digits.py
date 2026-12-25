"""Vòng huấn luyện PyTorch đủ chuẩn: seed, chia ba tập, dừng sớm, giữ model tốt nhất.

Chạy:  python code/ch04/train_digits.py
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Config:
    lr: float = 3e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 6
    seed: int = 0


class SmallCNN(nn.Module):
    def __init__(self, p_drop=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)   # (B, 16, 8, 8)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)  # (B, 32, 4, 4) sau khi pool
        self.drop = nn.Dropout(p_drop)
        self.fc = nn.Linear(32 * 2 * 2, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc(self.drop(x.flatten(1)))


def load(seed):
    X, y = load_digits(return_X_y=True)
    X = torch.tensor(X, dtype=torch.float32).view(-1, 1, 8, 8) / 16.0
    y = torch.tensor(y)
    idx = range(len(y))
    tr, tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=seed)
    return [(X[i], y[i]) for i in (tr, va, te)]


@torch.no_grad()
def evaluate(model, X, y):
    model.eval()  # tắt dropout
    logits = model(X)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def overfit_one_batch(model, X, y, steps=300, lr=1e-2):
    """Phép thử đầu tiên cho mọi model: phải nhớ được 32 mẫu. Không được thì code có lỗi."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model(X), y)
        loss.backward()
        opt.step()
    return evaluate(model, X, y)


def train(cfg: Config, verbose=True):
    torch.manual_seed(cfg.seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load(cfg.seed)
    model = SmallCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_state, wait = float("inf"), None, 0

    for epoch in range(cfg.max_epochs):
        model.train()
        for i in torch.randperm(len(ytr)).split(cfg.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(Xtr[i]), ytr[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_loss, val_acc = evaluate(model, Xva, yva)
        if verbose and epoch % 5 == 0:
            print(f"epoch {epoch:2d}  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")
        if val_loss < best:
            best, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait == cfg.patience:
                break

    model.load_state_dict(best_state)
    return model, best, evaluate(model, Xte, yte)[1]


if __name__ == "__main__":
    torch.manual_seed(0)
    (Xtr, ytr), *_ = load(0)
    print("loss lúc đầu nên gần ln(10)=2.303:", round(evaluate(SmallCNN(), Xtr, ytr)[0], 3))
    print("nhớ một lô 32 mẫu, accuracy:", overfit_one_batch(SmallCNN(p_drop=0.0), Xtr[:32], ytr[:32])[1])
    accs = [train(Config(seed=s), verbose=(s == 0))[2] for s in range(3)]
    t = torch.tensor(accs)
    print(f"test accuracy qua 3 seed: {t.mean():.3f} ± {t.std():.3f}")
