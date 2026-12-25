"""Đo tải một server uvicorn thật: 'def' so với 'async def' bị chặn, và streaming.

Chạy:  python code/ch06/loadtest.py
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import math
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx2

VIEC = 0.1  # giây "làm việc" chặn luồng trong mỗi yêu cầu
SO_YEU_CAU, DONG_THOI = 60, 20  # giữ dưới cỡ threadpool mặc định (khoảng 40 luồng)


def app_do_tai():
    """App của chương cộng hai route chỉ để đo."""
    from api import app_from_env

    app = app_from_env()

    @app.get("/chan-def")
    def chan_def():  # FastAPI chạy hàm def trong threadpool
        time.sleep(VIEC)
        return {}

    @app.get("/chan-async")
    async def chan_async():  # chạy thẳng trên event loop, sleep này chặn tất cả
        time.sleep(VIEC)
        return {}

    return app


def serve(factory: str, port_file: str) -> None:
    """Chạy trong tiến trình con: tự chọn cổng, báo lại, thoát khi cha đóng stdin."""
    import uvicorn

    module, ten = factory.split(":")
    app = getattr(importlib.import_module(module), ten)()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))  # hệ điều hành cấp cổng trống và ta giữ luôn, không bị ai cướp
    server = uvicorn.Server(uvicorn.Config(app, timeout_graceful_shutdown=2))

    def canh_cha():
        sys.stdin.buffer.read()  # trả về khi cha đóng ống, kể cả khi cha bị giết
        server.should_exit = True
        time.sleep(4)
        os._exit(1)

    threading.Thread(target=canh_cha, daemon=True).start()
    tam = Path(port_file + ".tmp")
    tam.write_text(str(sock.getsockname()[1]))
    tam.replace(port_file)
    server.run(sockets=[sock])


def dung(proc: subprocess.Popen) -> None:
    with contextlib.suppress(OSError):
        proc.stdin.close()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        if os.name == "nt":  # venv trên Windows có thể sinh thêm tiến trình con
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        proc.kill()
        proc.wait()


@contextlib.contextmanager
def server_dang_chay(factory: str = "api:app_from_env", cho_toi_da: float = 30):
    """Bật server trong tiến trình con, trả (url, token), luôn dọn khi ra khỏi khối with."""
    token = secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as tmp:
        port_file, log_file = Path(tmp) / "port", Path(tmp) / "server.log"
        env = {**os.environ, "JOBS_DB": str(Path(tmp) / "jobs.db"), "API_TOKENS": f"{token}:tai", "PYTHONUTF8": "1"}
        with open(log_file, "wb") as log:  # ghi ra file: PIPE không ai đọc sẽ đầy và treo server
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--serve", factory, str(port_file)],
                stdin=subprocess.PIPE, stdout=log, stderr=log, env=env,
            )
            try:
                han = time.monotonic() + cho_toi_da
                while True:
                    if proc.poll() is not None or time.monotonic() > han:
                        raise RuntimeError("server không khởi động được:\n" + log_file.read_text(errors="replace"))
                    if port_file.exists():
                        url = f"http://127.0.0.1:{port_file.read_text()}"
                        with contextlib.suppress(httpx2.TransportError):
                            if httpx2.get(url + "/healthz", timeout=1, trust_env=False).status_code == 200:
                                break
                    time.sleep(0.05)
                yield url, token
            finally:
                dung(proc)


def phan_vi(mau: list[float], p: float) -> float:
    """Phân vị kiểu nearest-rank."""
    xep = sorted(mau)
    return xep[max(math.ceil(p / 100 * len(xep)) - 1, 0)]


def tom_tat(mau: list[float]) -> str:
    return f"n={len(mau):<3} p50={phan_vi(mau, 50) * 1000:7.1f} ms  p95={phan_vi(mau, 95) * 1000:7.1f} ms"


async def do_mot_duong(client: httpx2.AsyncClient, duong: str) -> None:
    cong = asyncio.Semaphore(DONG_THOI)
    tre: list[float] = []
    tre_healthz: list[float] = []
    xong = asyncio.Event()

    async def mot_yeu_cau():
        async with cong:
            t0 = time.perf_counter()
            (await client.get(duong)).raise_for_status()
            tre.append(time.perf_counter() - t0)

    async def tham_do(hen: float):
        (await client.get("/healthz")).raise_for_status()
        tre_healthz.append(time.perf_counter() - hen)

    async def nhip_healthz():
        # Gửi theo lịch cố định, không đợi câu trước, và tính giờ từ lúc ĐÁNG LẼ được gửi.
        cac, hen = [], time.perf_counter()
        while not xong.is_set():
            cac.append(asyncio.create_task(tham_do(hen)))
            hen += 0.02
            await asyncio.sleep(max(hen - time.perf_counter(), 0))
        await asyncio.gather(*cac)

    nhip = asyncio.create_task(nhip_healthz())
    t0 = time.perf_counter()
    try:
        await asyncio.gather(*(mot_yeu_cau() for _ in range(SO_YEU_CAU)))
    finally:
        tong = time.perf_counter() - t0
        xong.set()
        await nhip
    print(f"{duong:<12} tổng {tong:5.2f} s")
    print(f"  yêu cầu    {tom_tat(tre)}")
    print(f"  /healthz   {tom_tat(tre_healthz)}")


async def do_streaming(client: httpx2.AsyncClient, so_luot: int = 20, n: int = 20) -> None:
    cong = asyncio.Semaphore(10)
    dau: list[float] = []
    het: list[float] = []

    async def mot_luot():
        async with cong:
            t0, thay_dau = time.perf_counter(), False
            async with client.stream("GET", "/stream", params={"n": n}) as r:
                r.raise_for_status()
                async for dong in r.aiter_lines():
                    if dong.startswith("data:") and not thay_dau:
                        dau.append(time.perf_counter() - t0)
                        thay_dau = True
            het.append(time.perf_counter() - t0)

    await asyncio.gather(*(mot_luot() for _ in range(so_luot)))
    print(f"/stream      {n} mẩu giả mỗi lượt, 10 lượt cùng lúc")
    print(f"  mẩu đầu    {tom_tat(dau)}")
    print(f"  toàn bộ    {tom_tat(het)}")


async def chay_tai(url: str, token: str) -> None:
    gioi_han = httpx2.Limits(max_connections=200, max_keepalive_connections=200)
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx2.AsyncClient(base_url=url, headers=headers, timeout=30, limits=gioi_han, trust_env=False) as client:
        for duong in ("/chan-def", "/chan-async"):
            await do_mot_duong(client, duong)
        await do_streaming(client)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"{SO_YEU_CAU} yêu cầu, {DONG_THOI} cùng lúc, mỗi yêu cầu chặn {VIEC * 1000:.0f} ms")
    with server_dang_chay("loadtest:app_do_tai") as (url, token):
        asyncio.run(chay_tai(url, token))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve(*sys.argv[2:4])
    else:
        main()
