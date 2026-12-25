"""Bài 7: trộn phép cộng vào dữ liệu LoRA, đo đánh đổi giữa hai kỹ năng.

Cần chạy trước:  python code/ch05/gpt.py
Chạy:            python loi-giai/code/ch05/lg05_mix.py
"""
from pathlib import Path

import torch
from lg05_common import exact_match, fit, make_data
from lg05_lora_common import load_base
from lora import add_lora, still_subtracts


def mix(sub, add, share):
    """Ghép thêm mẫu cộng sao cho phép cộng chiếm tỷ lệ `share` của tập train."""
    n = round(len(sub) * share / (1 - share))
    return torch.cat([sub, add[:n]])


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    add_train, add_test = make_data("+")
    sub_train, sub_test = make_data("-")
    rows = []
    for share in (0.0, 0.2, 0.5):
        model = load_base()
        params = add_lora(model, 8)
        data = mix(sub_train, add_train, share)
        fit(model, data, steps=800, lr=5e-3, params=params)
        rows.append((share, exact_match(model, add_test), exact_match(model, sub_test)))
        flip = still_subtracts(model, add_test, sub_test)
        print(f"phép cộng trong train={share:4.0%}:  cộng={rows[-1][1]:6.1%}  trừ={rows[-1][2]:6.1%}  đổi dấu vẫn trừ={flip:6.1%}", flush=True)

    plt.plot([r[1] for r in rows], [r[2] for r in rows], "o-")
    for share, a, s in rows:
        plt.annotate(f"{share:.0%}", (a, s))
    plt.xlabel("cộng đúng")
    plt.ylabel("trừ đúng")
    out = Path(__file__).resolve().parents[3] / "runs" / "lg05_mix.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=120)
    print("đã lưu biểu đồ vào runs/lg05_mix.png")
