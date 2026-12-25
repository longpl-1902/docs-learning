"""Bài 7: client ngắt kết nối thì server ngừng sinh token.

Chạy:  python loi-giai/code/ch06/lg06_ngat_ket_noi.py
"""
from __future__ import annotations

import contextlib
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx2
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch06"))
from api import create_app  # noqa: E402
from store import JobStore  # noqa: E402
from token_gia import sinh_token  # noqa: E402


@contextlib.contextmanager
def chay_trong_luong(app):
    """uvicorn thật trên một luồng phụ, để đọc được biến đếm ngay trong tiến trình này."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2))
    luong = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    luong.start()
    try:
        han = time.monotonic() + 10
        while not server.started:
            if not luong.is_alive() or time.monotonic() > han:
                raise RuntimeError("server không khởi động được")
            time.sleep(0.02)
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        luong.join(timeout=15)
        sock.close()


def thi_nghiem(n: int = 200, doc: int = 3) -> tuple[int, bool]:
    """Đọc `doc` mẩu rồi đóng kết nối. Trả (số mẩu server đã sinh, generator đã đóng chưa)."""
    so_mau = [0]
    da_dong = threading.Event()

    async def dem(so: int):
        try:
            async for mau in sinh_token(so):
                so_mau[0] += 1
                yield mau
        finally:  # chạy cả khi bị hủy: chỗ để đóng lời gọi tới model
            da_dong.set()

    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(JobStore(Path(tmp) / "jobs.db"), {"t": "an"}, sinh=dem)
        with chay_trong_luong(app) as url:
            da_doc = 0
            with httpx2.stream("GET", f"{url}/stream?n={n}", headers={"Authorization": "Bearer t"},
                               trust_env=False, timeout=10) as r:
                for dong in r.iter_lines():
                    if dong.startswith("data:"):
                        da_doc += 1
                        if da_doc == doc:
                            break
            dong_chua = da_dong.wait(timeout=5)
            time.sleep(0.3)  # nếu vẫn đang sinh, biến đếm sẽ còn tăng
            return so_mau[0], dong_chua


if __name__ == "__main__":
    so, dong = thi_nghiem()
    print(f"client đọc 3 mẩu rồi ngắt; server sinh {so}/200 mẩu; generator đã đóng: {dong}")
