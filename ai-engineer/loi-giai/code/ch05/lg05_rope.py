"""Bài 5: thay embedding vị trí bằng RoPE.

Chạy:  python loi-giai/code/ch05/lg05_rope.py
"""
from lg05_common import build, make_data, print_side_by_side, train_and_track
from lg05_no_mask import cache_matches, future_leaks

if __name__ == "__main__":
    train, test = make_data("+")
    models = [build(), build(use_rope=True)]
    histories = [train_and_track(m, train, test, stop_at=600) for m in models]
    print_side_by_side(["vị trí học được", "RoPE"], histories)
    for name, m in zip(["vị trí học được", "RoPE"], models):
        print(f"{name:16s} tương lai lọt về quá khứ: {future_leaks(m)}  KV cache khớp: {cache_matches(m)}")
