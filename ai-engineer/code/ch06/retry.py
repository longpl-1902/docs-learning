"""Thử lại có trần: exponential backoff, full jitter, tôn trọng Retry-After.

Chạy:  python code/ch06/retry.py
"""
from __future__ import annotations

import math
import random
import time
from email.utils import parsedate_to_datetime

import httpx2

TRAN_RETRY_AFTER = 60.0  # server bảo chờ lâu hơn thế này thì bỏ cuộc, không chờ


class LoiHTTP(Exception):
    def __init__(self, status: int, retry_after: str | None = None):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.retry_after = retry_after


def nen_thu_lai(exc: Exception) -> bool:
    """Chỉ thử lại lỗi có thể tự khỏi: mạng, timeout, 408, 429 và 5xx."""
    if isinstance(exc, (ConnectionError, TimeoutError, httpx2.TransportError)):
        return True
    if isinstance(exc, httpx2.HTTPStatusError):
        status = exc.response.status_code
    elif isinstance(exc, LoiHTTP):
        status = exc.status
    else:
        return False
    return status in (408, 429) or 500 <= status < 600


def doc_retry_after(exc: Exception) -> float | None:
    """Số giây server yêu cầu chờ. Header là số giây hoặc một ngày giờ HTTP."""
    raw = getattr(exc, "retry_after", None)
    if isinstance(exc, httpx2.HTTPStatusError):
        raw = exc.response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        giay = float(raw)
    except ValueError:
        try:
            giay = parsedate_to_datetime(raw).timestamp() - time.time()
        except (TypeError, ValueError):
            return None
    return max(giay, 0.0) if math.isfinite(giay) else None


def retry_call(fn, *, tries=4, base=0.5, cap=8.0, rng=None, sleep=time.sleep, is_retryable=nen_thu_lai):
    """Gọi fn() tối đa `tries` lần. Chỉ dùng khi gọi lại fn là an toàn (idempotent)."""
    if tries < 1:
        raise ValueError("tries phải >= 1")
    rng = rng or random.Random()
    for lan in range(tries):
        try:
            return fn()
        except Exception as e:
            if lan == tries - 1 or not is_retryable(e):
                raise
            yeu_cau = doc_retry_after(e) or 0.0
            if yeu_cau > TRAN_RETRY_AFTER:
                raise  # không gọi lại sớm hơn server yêu cầu
            # Full jitter, cộng lên trên phần server đòi: client nhận cùng một số vẫn không về cùng lúc.
            sleep(yeu_cau + rng.uniform(0, min(cap, base * 2**lan)))


def demo() -> None:
    def chay(ten: str, loi: list[Exception]) -> None:
        cho: list[float] = []
        goi = [0]

        def fn():
            goi[0] += 1
            if loi:
                raise loi.pop(0)
            return "ok"

        try:
            ket_qua = retry_call(fn, rng=random.Random(0), sleep=cho.append)
        except LoiHTTP as e:
            ket_qua = str(e)
        print(f"{ten:<26} gọi {goi[0]} lần, chờ {[round(c, 3) for c in cho]} -> {ket_qua}")

    chay("503 hai lần rồi thành công", [LoiHTTP(503), LoiHTTP(503)])
    chay("503 mãi", [LoiHTTP(503) for _ in range(10)])
    chay("429 kèm Retry-After: 2", [LoiHTTP(429, "2")])
    chay("400", [LoiHTTP(400)])


if __name__ == "__main__":
    demo()
