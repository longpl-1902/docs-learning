"""Bài 8: mở khóa riêng embedding của dấu '-' khi train LoRA.

Cần chạy trước:  python code/ch05/gpt.py
Chạy:            python loi-giai/code/ch05/lg05_minus_embedding.py
"""
import torch
import torch.nn as nn
from lg05_common import exact_match, fit, make_data
from lg05_lora_common import load_base
from gpt import STOI
from lora import add_lora, still_subtracts


class OneTokenDelta(nn.Module):
    """Embedding đóng băng, cộng thêm một vector học được CHỈ cho một token.

    Không bật requires_grad cho cả bảng: weight decay của AdamW sẽ làm đổi mọi hàng,
    kể cả hàng có gradient bằng 0.
    """

    def __init__(self, base: nn.Embedding, token: int):
        super().__init__()
        self.base, self.token = base, token
        self.delta = nn.Parameter(torch.zeros(base.embedding_dim))

    def forward(self, idx):
        return self.base(idx) + (idx == self.token).unsqueeze(-1) * self.delta


if __name__ == "__main__":
    _, add_test = make_data("+")
    sub_train, sub_test = make_data("-")
    for unfreeze in (False, True):
        model = load_base()
        params = add_lora(model, 8)
        if unfreeze:
            model.tok = OneTokenDelta(model.tok, STOI["-"])
            params = params + [model.tok.delta]
        fit(model, sub_train, steps=800, lr=5e-3, params=params)
        name = "mở khóa dấu -" if unfreeze else "chỉ LoRA     "
        print(f"{name}:  trừ={exact_match(model, sub_test):6.1%}  cộng={exact_match(model, add_test):6.1%}  "
              f"đổi dấu vẫn trừ={still_subtracts(model, add_test, sub_test):6.1%}", flush=True)
