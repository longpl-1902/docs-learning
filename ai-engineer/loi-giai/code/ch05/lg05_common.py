"""Phần dùng chung của lời giải chương 05: attention có công tắc và vòng đo độ chính xác."""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch05"))
from gpt import CKPT, GPT, CausalSelfAttention, exact_match, fit, loss_fn, make_data  # noqa: E402,F401


def rope(x, start):
    """Xoay từng cặp chiều của x (B, h, T, d) một góc tỷ lệ với vị trí."""
    T, d = x.shape[-2], x.shape[-1]
    freq = 10000.0 ** (-torch.arange(0, d, 2, dtype=x.dtype, device=x.device) / d)
    angle = torch.arange(start, start + T, device=x.device)[:, None] * freq  # (T, d/2)
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class FlexAttention(CausalSelfAttention):
    """Như attention của chương, thêm ba công tắc: chia căn d_k, mặt nạ nhân quả, RoPE."""

    scale, causal, use_rope = True, True, False

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        past = cache[0].size(2) if cache is not None else 0
        if self.use_rope:  # xoay TRƯỚC khi nối, để K trong cache đã mang đúng vị trí của nó
            q, k = rope(q, past), rope(k, past)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        S = k.size(2)
        att = q @ k.transpose(-2, -1)
        if self.scale:
            att = att / math.sqrt(k.size(-1))
        if self.causal:
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
            att = att.masked_fill(~mask, float("-inf"))
        out = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out), (k, v)


class NoPosition(nn.Module):
    def forward(self, idx):
        return 0.0


def build(scale=True, causal=True, use_rope=False, seed=0):
    """GPT của chương với attention đã thay công tắc. Cùng seed thì cùng trọng số ban đầu."""
    torch.manual_seed(seed)
    model = GPT()
    for block in model.blocks:
        attn = block.attn
        attn.__class__ = FlexAttention  # giữ nguyên trọng số, chỉ đổi cách forward
        attn.scale, attn.causal, attn.use_rope = scale, causal, use_rope
    if use_rope:
        model.pos = NoPosition()
    return model


class _Stop(Exception):
    pass


def train_and_track(model, train, test, steps=800, lr=2e-3, every=100, stop_at=None):
    """Train như gpt.py. Trả về danh sách (bước, loss, đúng hoàn toàn trên test).

    stop_at dừng sớm nhưng VẪN giữ lịch learning rate của `steps` bước, nên các số trước đó không đổi.
    """
    history = []

    def log(step, loss):
        done = step + 1
        if done % every == 0:
            history.append((done, loss, exact_match(model, test)))
            model.train()
        if done == stop_at:
            raise _Stop

    try:
        fit(model, train, steps=steps, lr=lr, log=log)
    except _Stop:
        pass
    return history


def print_side_by_side(names, histories):
    print("bước | " + " | ".join(f"{n:^22s}" for n in names))
    for rows in zip(*histories):
        print(f"{rows[0][0]:4d} | " + " | ".join(f"loss={r[1]:.4f} đúng={r[2]:6.1%}" for r in rows))
