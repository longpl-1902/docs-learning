"""Bài 4: đáp án viết theo thứ tự thường thay vì ngược.

Chạy:  python loi-giai/code/ch05/lg05_forward_answer.py
"""
from lg05_common import build, make_data, print_side_by_side, train_and_track


PROMPT = 6  # độ dài "12+07="


def forward_order(data):
    """Lật ba chữ số của đáp án: hàng trăm sinh trước."""
    out = data.clone()
    out[:, PROMPT:] = data[:, PROMPT:].flip(1)
    return out


def first_step_reaching(history, target=0.95):
    return next((step for step, _, acc in history if acc >= target), None)


if __name__ == "__main__":
    train, test = make_data("+")
    histories = [
        train_and_track(build(), tr, te, every=50, stop_at=400)
        for tr, te in ((train, test), (forward_order(train), forward_order(test)))
    ]
    print_side_by_side(["viết ngược", "viết thường"], histories)
    for name, h in zip(["viết ngược", "viết thường"], histories):
        print(f"{name}: bước đầu tiên đạt 95% = {first_step_reaching(h)}")
