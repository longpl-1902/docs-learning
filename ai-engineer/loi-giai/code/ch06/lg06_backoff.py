"""Bài 3: thời gian chờ tối đa của retry_call.

Chạy:  python loi-giai/code/ch06/lg06_backoff.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch06"))
from retry import LoiHTTP, retry_call  # noqa: E402


class XuiNhat:
    """rng luôn trả cận trên, tức lần nào cũng chờ lâu nhất có thể."""

    def uniform(self, a: float, b: float) -> float:
        return b


def cho_toi_da(tries: int, base: float = 0.5, cap: float = 8.0, retry_after: str | None = None) -> list[float]:
    cho: list[float] = []

    def fn():
        raise LoiHTTP(503, retry_after)

    try:
        retry_call(fn, tries=tries, base=base, cap=cap, rng=XuiNhat(), sleep=cho.append)
    except LoiHTTP:
        pass
    return cho


if __name__ == "__main__":
    for tries in (4, 8):
        cho = cho_toi_da(tries)
        print(f"tries={tries}: {cho} tổng {sum(cho)} giây, trung bình khi có full jitter {sum(cho) / 2} giây")
    cho = cho_toi_da(4, retry_after="30")
    print(f"tries=4, Retry-After=30: {cho} tổng {sum(cho)} giây")
