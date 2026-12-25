"""Nạp model cộng đã train, dùng cho bài 7 và bài 8."""
import torch
from lg05_common import CKPT, GPT


def load_base():
    if not CKPT.exists():
        raise SystemExit("Chưa có model gốc. Chạy trước: python code/ch05/gpt.py")
    torch.manual_seed(0)
    model = GPT()
    model.load_state_dict(torch.load(CKPT, weights_only=True))
    return model
