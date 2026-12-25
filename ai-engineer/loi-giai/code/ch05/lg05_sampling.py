"""Bài 6: temperature và top-p cho generate.

Cần chạy trước:  python code/ch05/gpt.py
Chạy:            python loi-giai/code/ch05/lg05_sampling.py
"""
from collections import Counter

import torch
from lg05_common import CKPT, GPT


def filtered_probs(logits, temperature=1.0, top_p=1.0):
    """Xác suất sau khi chia temperature rồi cắt top-p. logits: (B, vocab), temperature > 0."""
    probs = (logits / temperature).softmax(-1)
    ordered, order = probs.sort(-1, descending=True)
    # giữ token nếu tổng xác suất ĐỨNG TRƯỚC nó còn dưới p, nên token đầu luôn được giữ
    ordered = ordered.masked_fill(ordered.cumsum(-1) - ordered >= top_p, 0.0)
    out = torch.zeros_like(probs).scatter(-1, order, ordered)
    return out / out.sum(-1, keepdim=True)


@torch.no_grad()
def generate(model, idx, n, temperature=1.0, top_p=1.0, generator=None):
    """Như GPT.generate, vẫn dùng KV cache. temperature=0 nghĩa là tham lam."""
    logits, caches = model(idx)
    for step in range(n):
        last = logits[:, -1]
        if temperature == 0:
            nxt = last.argmax(-1, keepdim=True)
        else:
            nxt = torch.multinomial(filtered_probs(last, temperature, top_p), 1, generator=generator)
        idx = torch.cat([idx, nxt], 1)
        if step < n - 1:
            logits, caches = model(nxt, caches)
    return idx


if __name__ == "__main__":
    from gpt import CHARS, STOI

    if not CKPT.exists():
        raise SystemExit("Chưa có model gốc. Chạy trước: python code/ch05/gpt.py")
    model = GPT()
    model.load_state_dict(torch.load(CKPT, weights_only=True))
    model.eval()
    idx = torch.tensor([[STOI[c] for c in "47+38="]]).repeat(1000, 1)
    print("1000 lần sinh cho 47+38 (đáp án 085, viết ngược là 580)")
    for temperature, top_p in [(0, 1.0), (1, 1.0), (3, 1.0), (5, 1.0), (5, 0.9)]:
        out = generate(model, idx, 3, temperature, top_p, torch.Generator().manual_seed(0))
        texts = Counter("".join(CHARS[i] for i in row[6:]) for row in out.tolist())
        print(f"temperature={temperature}  top_p={top_p}:  đúng={texts['580'] / 1000:6.1%}  số chuỗi khác nhau={len(texts)}")
