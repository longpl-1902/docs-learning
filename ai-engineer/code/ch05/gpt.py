"""GPT nhỏ, viết từ đầu, học phép cộng hai số có hai chữ số.

Chọn phép cộng vì đo được chính xác: khoảng 20% phép tính bị giữ lại, model chưa từng thấy.
a+b và b+a luôn nằm cùng một phía, nên model không thấy trước đáp án qua cặp đảo.
Chạy:  python code/ch05/gpt.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CHARS = "0123456789+-="
STOI = {c: i for i, c in enumerate(CHARS)}
PROMPT_LEN = 6  # "12+07="
CKPT = Path(__file__).resolve().parents[2] / "runs" / "gpt_add.pt"


@dataclass(frozen=True)
class GPTConfig:
    vocab: int = len(CHARS)
    block: int = 9
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 128


class CausalSelfAttention(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.h = c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        if cache is not None:  # nối thêm K, V của các token đã xử lý
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        S = k.size(2)
        att = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))  # (B, h, T, S)
        # Hàng i ứng với vị trí S-T+i, chỉ được nhìn các vị trí <= chính nó.
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out), (k, v)


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.attn = CausalSelfAttention(c)
        self.mlp = nn.Sequential(nn.Linear(c.d_model, 4 * c.d_model), nn.GELU(), nn.Linear(4 * c.d_model, c.d_model))

    def forward(self, x, cache=None):
        a, cache = self.attn(self.ln1(x), cache)  # trao đổi thông tin giữa các token
        x = x + a
        return x + self.mlp(self.ln2(x)), cache  # xử lý riêng từng token


class GPT(nn.Module):
    def __init__(self, c: GPTConfig = GPTConfig()):
        super().__init__()
        self.c = c
        self.tok, self.pos = nn.Embedding(c.vocab, c.d_model), nn.Embedding(c.block, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln, self.head = nn.LayerNorm(c.d_model), nn.Linear(c.d_model, c.vocab, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, caches=None):
        past = caches[0][0].size(2) if caches else 0
        x = self.tok(idx) + self.pos(torch.arange(past, past + idx.size(1), device=idx.device))
        new = []
        for i, b in enumerate(self.blocks):
            x, c = b(x, caches[i] if caches else None)
            new.append(c)
        return self.head(self.ln(x)), new

    @torch.no_grad()
    def generate(self, idx, n):
        """Giải mã tham lam với KV cache: sau lượt đầu, mỗi bước chỉ đưa vào MỘT token."""
        logits, caches = self(idx)
        for step in range(n):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], 1)
            if step < n - 1:
                logits, caches = self(nxt, caches)
        return idx


def make_data(op="+"):
    """Trả về (train, test) gồm mọi cặp (a, b). Đáp án viết ngược để model tính hàng đơn vị trước.

    Chia theo cặp KHÔNG thứ tự: cả a+b lẫn |a-b| đều đối xứng, nên nếu b+a nằm trong train
    thì a+b trong test không còn là phép tính chưa thấy.
    """
    pairs = [(a, b) for a in range(100) for b in range(a, 100)]
    train, test = [], []
    for i in torch.randperm(len(pairs), generator=torch.Generator().manual_seed(0)).tolist():
        a, b = pairs[i]
        side = train if len(train) < 8000 else test  # khoảng 80% mẫu vào train
        for x, y in [(a, b)] if a == b else [(a, b), (b, a)]:
            r = x + y if op == "+" else abs(x - y)
            side.append([STOI[ch] for ch in f"{x:02d}{op}{y:02d}=" + f"{r:03d}"[::-1]])
    return torch.tensor(train), torch.tensor(test)


def loss_fn(model, batch):
    logits, _ = model(batch[:, :-1])
    target = batch[:, 1:].clone()
    target[:, : PROMPT_LEN - 1] = -100  # chỉ tính loss trên phần trả lời
    return F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100)


@torch.no_grad()
def exact_match(model, data):
    model.eval()
    return (model.generate(data[:, :PROMPT_LEN], 3) == data).all(1).float().mean().item()


def fit(model, train, steps, lr, params=None, log=None, seed=0):
    params = [p for p in (params or model.parameters())]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)  # thứ tự batch
    model.train()
    for step in range(steps):
        batch = train[torch.randint(len(train), (256,), generator=g)]
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if log:
            log(step, loss.item())
    return model


if __name__ == "__main__":
    torch.manual_seed(0)
    train, test = make_data("+")
    model = GPT()
    print(f"tham số: {sum(p.numel() for p in model.parameters()):,}")
    print(f"loss đầu={loss_fn(model, train[:512]).item():.3f}  (kỳ vọng ln 13={math.log(13):.3f})")

    def log(step, loss):
        if step % 200 == 0:
            acc = exact_match(model, test)
            model.train()
            print(f"bước {step:4d}  loss={loss:.4f}  đúng hoàn toàn trên phép tính chưa thấy={acc:.1%}", flush=True)

    fit(model, train, steps=800, lr=2e-3, log=log)
    print(f"cuối cùng: train={exact_match(model, train):.1%}  test={exact_match(model, test):.1%}")
    # Còn một đối xứng: đổi chỗ hai chữ số hàng đơn vị (12+07 và 17+02) cho cùng tổng.
    seen = {tuple(row[:PROMPT_LEN]) for row in train.tolist()}
    fresh = torch.tensor([tuple(row[i] for i in (0, 4, 2, 3, 1, 5)) not in seen for row in test.tolist()])
    print(f"test không có bản đổi hàng đơn vị trong train: {fresh.sum()} mẫu, đúng {exact_match(model, test[fresh]):.1%}")
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CKPT)
