"""Worker: nhận một job, chạy handler, ghi kết quả. Giao việc ÍT NHẤT một lần.

Chạy:  python code/ch06/worker.py                      (demo at-least-once)
       python code/ch06/worker.py --db runs/jobs.db    (worker chạy mãi, Ctrl+C để dừng)
       python code/ch06/worker.py --mo-phong           (chọn max_tries bằng mô phỏng sự cố)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sqlite3
import sys
import tempfile
import time
import traceback
from pathlib import Path

import httpx2

from retry import LoiHTTP, nen_thu_lai
from store import MAX_TRIES, Job, JobStore, ma_hoa_ket_qua
from token_gia import TU

log = logging.getLogger("ch06.worker")
CHO_GOC, CHO_TRAN = 10.0, 600.0  # giây chờ giữa hai lượt của cùng một job


def la_loi_vinh_vien(e: Exception) -> bool:
    """Chạy lại cũng hỏng y như cũ. Lỗi lạ thì coi là tạm thời: thử thừa rẻ hơn mất việc."""
    if isinstance(e, (httpx2.HTTPStatusError, LoiHTTP)):
        return not nen_thu_lai(e)  # 4xx, trừ 408 và 429
    if isinstance(e, json.JSONDecodeError):
        return False  # model trả JSON hỏng, lần sau có thể khác
    return isinstance(e, (ValueError, TypeError, KeyError))  # dữ liệu hoặc code sai


def run_once(store: JobStore, handler, worker: str, *, lease_s: float = 30,
             max_tries: int = MAX_TRIES, rng=random) -> bool:
    """Làm tối đa một job. Trả False nếu không có việc.

    handler phải idempotent (chạy lại không gây thêm hậu quả). Lâu hơn lease_s thì phải gọi store.extend.
    """
    job = store.claim(worker, lease_s)
    if job is None:
        return False
    if job.attempt > max_tries:  # job làm chết worker nhiều lần thì fail() không bao giờ được gọi
        store.fail(job, "quá số lần thử", max_tries)
        return True
    try:
        result = handler(job)
        ma_hoa_ket_qua(result)  # kết quả hỏng là lỗi của job, không được làm chết worker
    except Exception as e:  # KeyboardInterrupt, mất điện: không bắt được, lease sẽ lo
        # File, dòng và loại lỗi để bạn sửa được handler. Không ghi message: có thể chứa dữ liệu người dùng.
        vi_tri = "".join(traceback.format_tb(e.__traceback__))
        log.error("job=%s lượt=%s lỗi %s\n%s", job.id, job.attempt, type(e).__name__, vi_tri)
        luot = 1 if la_loi_vinh_vien(e) else max_tries
        cho = rng.uniform(0, min(CHO_TRAN, CHO_GOC * 2 ** (job.attempt - 1)))
        store.fail(job, type(e).__name__, luot, cho)  # không lưu message: có thể chứa dữ liệu người dùng
        return True
    store.finish(job, result)  # False nghĩa là đã mất lượt, kết quả bị bỏ
    return True


def chay_mai(store: JobStore, handler, worker: str, *, lease_s: float = 30, nghi: float = 1.0) -> None:
    """Vòng lặp của một worker thật. Ctrl+C thì trả về."""
    try:
        while True:
            try:
                co_viec = run_once(store, handler, worker, lease_s=lease_s)
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) and "busy" not in str(e):
                    raise  # ví dụ file cũ thiếu cột: chờ mãi cũng không khỏi
                print("kho đang bận, thử lại", flush=True)
                co_viec = False
            if not co_viec:
                time.sleep(nghi)
    except KeyboardInterrupt:
        print("dừng. Job đang dở (nếu có) được nhận lại khi hết lease.", flush=True)


class MatLuot(Exception):
    """extend trả False: worker khác đã nhận job, hoặc job bị hủy."""


def xu_ly_gia(store: JobStore, lease_s: float, giay_moi_mau: float):
    """Handler mô phỏng một model: mỗi mẩu mất một lúc, sau mỗi mẩu thì gia hạn lease."""

    def handler(job: Job) -> str:
        print(f"job {job.id[:6]}: bắt đầu, lượt {job.attempt}", flush=True)
        mau = []
        for i in range(job.payload.get("max_tokens", 50)):
            time.sleep(giay_moi_mau)
            if not store.extend(job, lease_s):
                raise MatLuot
            mau.append(TU[i % len(TU)])
        print(f"job {job.id[:6]}: xong", flush=True)
        return " ".join(mau)

    return handler


def mo_phong_su_co() -> None:
    """20 job, dịch vụ phía sau hỏng 60 giây. Đồng hồ giả, một worker."""

    def dem(store: JobStore, status: str) -> int:
        with store._conn() as c:
            return c.execute("SELECT COUNT(*) FROM jobs WHERE status = ?", (status,)).fetchone()[0]

    def thu(max_tries: int, seed: int) -> int:
        gio = [0.0]
        rng = random.Random(seed)

        def handler(job: Job) -> str:
            if gio[0] < 60:
                raise ConnectionError
            return "ok"

        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp) / "jobs.db", now=lambda: gio[0])
            for _ in range(20):
                store.submit("an", {})
            while gio[0] < 3600:
                if not run_once(store, handler, "w", max_tries=max_tries, rng=rng):
                    if dem(store, "queued") == 0:
                        break
                    gio[0] += 5
            return dem(store, "done")

    for max_tries in (3, 5, 8):
        print(f"max_tries={max_tries}: số job done trên 20, qua 3 seed = {[thu(max_tries, s) for s in range(3)]}")


class ChetDotNgot(BaseException):
    """Giả lập tiến trình bị giết: không except Exception nào bắt được."""


def demo() -> None:
    gio = [0.0]
    hai_lan: list[str] = []  # "email đã gửi": tác dụng phụ không idempotent
    mot_lan: dict[str, str] = {}  # ghi theo job.id: chạy lại chỉ ghi đè

    def handler(job: Job) -> str:
        hai_lan.append(job.id)
        mot_lan[job.id] = "đã gửi"
        if job.attempt == 1:
            raise ChetDotNgot  # làm xong việc nhưng chết trước khi finish
        return "xong"

    with tempfile.TemporaryDirectory() as tmp:
        store = JobStore(Path(tmp) / "jobs.db", now=lambda: gio[0])
        job = store.submit("an", {"prompt": "gửi báo cáo"})
        try:
            run_once(store, handler, "w1")
        except ChetDotNgot:
            print(f"w1 chết giữa chừng   : status={store.get(job.id, 'an').status}")
        print(f"w2 xin việc ngay     : {run_once(store, handler, 'w2')}")
        gio[0] += 31
        print(f"w2 xin việc sau lease: {run_once(store, handler, 'w2')}")
        xong = store.get(job.id, "an")
        print(f"cuối cùng            : status={xong.status} attempt={xong.attempt}")
        print(f"tác dụng phụ kiểu nối thêm : {len(hai_lan)} lần")
        print(f"tác dụng phụ theo khóa     : {len(mot_lan)} lần")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="worker của chương 06")
    p.add_argument("--db", help="file SQLite mà API đang dùng (JOBS_DB)")
    p.add_argument("--lease", type=float, default=30, help="giây")
    p.add_argument("--giay", type=float, default=0.2, help="giây cho mỗi mẩu giả")
    p.add_argument("--mo-phong", action="store_true")
    a = p.parse_args()
    if a.mo_phong:
        logging.disable(logging.CRITICAL)  # lỗi ở đây là cố ý
        mo_phong_su_co()
    elif a.db:
        store, ten = JobStore(a.db), f"w{os.getpid()}"
        print(f"worker {ten} đang chờ việc, Ctrl+C để dừng", flush=True)
        chay_mai(store, xu_ly_gia(store, a.lease, a.giay), ten, lease_s=a.lease)
    else:
        demo()


if __name__ == "__main__":
    main()
