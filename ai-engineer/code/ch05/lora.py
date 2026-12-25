"""LoRA từ đầu: dạy model cộng làm phép trừ mà không đụng vào trọng số gốc.

Cần chạy trước:  python code/ch05/gpt.py
Chạy:            python code/ch05/lora.py
                 python code/ch05/lora.py --r 16
                 python code/ch05/lora.py --steps 1600 --seed 1
"""
import argparse
import math

import torch
import torch.nn as nn
from gpt import CKPT, GPT, PROMPT_LEN, exact_match, fit, make_data


class LoRALinear(nn.Module):
    """y = Wx + (alpha/r) * B A x, với W đóng băng."""

    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base, self.scale, self.enabled = base, alpha / r, True
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))  # B=0: lúc đầu giống hệt model gốc
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        return y + self.scale * (x @ self.A.T @ self.B.T) if self.enabled else y

    def merged(self):
        """Gộp vào trọng số gốc để suy luận không tốn thêm chi phí."""
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        out.weight.data = self.base.weight.data + self.scale * self.B.data @ self.A.data
        if self.base.bias is not None:
            out.bias.data = self.base.bias.data.clone()
        return out


def add_lora(model, r=8):
    for p in model.parameters():
        p.requires_grad_(False)
    for b in model.blocks:
        b.attn.qkv, b.attn.proj = LoRALinear(b.attn.qkv, r), LoRALinear(b.attn.proj, r)
        b.mlp[0], b.mlp[2] = LoRALinear(b.mlp[0], r), LoRALinear(b.mlp[2], r)
    return [p for p in model.parameters() if p.requires_grad]


def set_lora(model, on):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = on


@torch.no_grad()
def still_subtracts(model, add_data, sub_data):
    """Giữ nguyên hai số, đổi dấu '-' thành '+': bao nhiêu câu model vẫn trả |a-b|?

    add_data và sub_data cùng thứ tự cặp (a, b). Chỉ tính các câu mà hai đáp án khác nhau.
    """
    model.eval()
    differ = (add_data[:, PROMPT_LEN:] != sub_data[:, PROMPT_LEN:]).any(1)
    out = model.generate(add_data[differ, :PROMPT_LEN], 3)
    return (out[:, PROMPT_LEN:] == sub_data[differ, PROMPT_LEN:]).all(1).float().mean().item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=8, help="hạng của LoRA")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=0, help="khởi tạo LoRA và thứ tự batch")
    args = ap.parse_args()
    if not CKPT.exists():
        raise SystemExit("Chưa có model gốc. Chạy trước: python code/ch05/gpt.py")
    torch.manual_seed(args.seed)
    _, add_test = make_data("+")
    sub_train, sub_test = make_data("-")
    model = GPT()
    model.load_state_dict(torch.load(CKPT, weights_only=True))
    total = sum(p.numel() for p in model.parameters())
    print(f"model gốc:  cộng={exact_match(model, add_test):.1%}  trừ={exact_match(model, sub_test):.1%}")

    params = add_lora(model, args.r)
    n = sum(p.numel() for p in params)
    print(f"hạng {args.r}, {args.steps} bước, seed {args.seed}, tham số LoRA: {n:,} = {n/total:.1%} model gốc")
    fit(model, sub_train, steps=args.steps, lr=args.lr, params=params, seed=args.seed)
    print(f"bật LoRA:   cộng={exact_match(model, add_test):.1%}  trừ={exact_match(model, sub_test):.1%}")
    print(f"trừ trên train={exact_match(model, sub_train):.1%}")
    print(f"đổi '-' thành '+': vẫn trả |a-b| ở {still_subtracts(model, add_test, sub_test):.1%} số câu")
    set_lora(model, False)
    print(f"tắt LoRA:   cộng={exact_match(model, add_test):.1%}  trừ={exact_match(model, sub_test):.1%}")
