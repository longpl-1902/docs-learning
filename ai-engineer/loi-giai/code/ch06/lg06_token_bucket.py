"""Bài 4: giới hạn tốc độ theo người dùng bằng token bucket.

Chạy:  python loi-giai/code/ch06/lg06_token_bucket.py
"""
import math
import secrets
import threading
import time
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException


class TokenBucket:
    """Mỗi người một xô chứa tối đa `burst` thẻ, được đổ thêm `rate` thẻ mỗi giây."""

    def __init__(self, rate: float, burst: int, now=time.monotonic):
        self.rate, self.burst, self.now = rate, burst, now
        self._xo: dict[str, tuple[float, float]] = {}  # user -> (số thẻ, lúc cập nhật)
        self._khoa = threading.Lock()  # handler def chạy trên nhiều luồng

    def xin(self, user: str) -> float:
        """Trả 0 nếu được đi, ngược lại là số giây phải chờ để có đủ một thẻ."""
        with self._khoa:
            luc = self.now()
            the, truoc = self._xo.get(user, (self.burst, luc))
            the = min(self.burst, the + (luc - truoc) * self.rate)
            if the >= 1:
                self._xo[user] = (the - 1, luc)
                return 0.0
            self._xo[user] = (the, luc)
            return (1 - the) / self.rate


def tao_app(bucket: TokenBucket, tokens: dict[str, str]) -> FastAPI:
    app = FastAPI()

    def nguoi_dung(authorization: Annotated[str, Header()] = "") -> str:
        for token, ten in tokens.items():
            if secrets.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
                return ten
        raise HTTPException(401, headers={"WWW-Authenticate": "Bearer"})

    def trong_han_muc(user: Annotated[str, Depends(nguoi_dung)]) -> str:
        cho = bucket.xin(user)  # sau xác thực: hạn mức tính theo người, không theo chuỗi client gửi
        if cho:
            raise HTTPException(429, "quá hạn mức", headers={"Retry-After": str(math.ceil(cho))})
        return user

    @app.post("/viec")
    def viec(user: Annotated[str, Depends(trong_han_muc)]):
        return {"user": user}

    return app


def demo() -> None:
    gio = [0.0]
    bucket = TokenBucket(rate=0.5, burst=3, now=lambda: gio[0])
    for t in (0, 0, 0, 0, 1, 2, 100, 100, 100, 100):
        gio[0] = t
        cho = bucket.xin("an")
        print(f"t={t:>3}s  an: {'được' if not cho else f'429, chờ {cho:.1f}s'}")


if __name__ == "__main__":
    demo()
