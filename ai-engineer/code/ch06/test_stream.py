"""Streaming qua uvicorn thật. TestClient gom đủ phản hồi rồi mới trả, nên không kiểm được.

Chạy:  pytest code/ch06/test_stream.py -q
"""
import socket
import time

import httpx2
import pytest

from loadtest import server_dang_chay
from token_gia import CHO_GIUA


@pytest.fixture(scope="module")
def server():
    with server_dang_chay() as ket_noi:
        yield ket_noi


def test_chunks_arrive_gradually(server):
    url, token = server
    n, luc = 30, []
    with httpx2.stream("GET", f"{url}/stream?n={n}", headers={"Authorization": f"Bearer {token}"},
                       timeout=20, trust_env=False) as r:
        assert r.status_code == 200
        for dong in r.iter_lines():
            if dong.startswith("data:"):
                luc.append(time.perf_counter())
    assert len(luc) == n + 1  # n mẩu và sự kiện done
    # Server nghỉ (n-1)*CHO_GIUA giữa mẩu đầu và mẩu cuối. Nếu bị gom lại, khoảng này gần 0.
    assert luc[-1] - luc[0] >= 0.5 * (n - 1) * CHO_GIUA


def test_server_is_stopped_even_when_the_block_raises():
    with pytest.raises(ZeroDivisionError):
        with server_dang_chay() as (url, _):
            1 / 0
    cong = int(url.rsplit(":", 1)[1])
    with pytest.raises(OSError):  # không còn ai nghe ở cổng đó
        socket.create_connection(("127.0.0.1", cong), timeout=0.5)
