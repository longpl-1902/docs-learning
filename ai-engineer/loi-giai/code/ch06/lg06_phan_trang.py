"""Bài 2: phân trang danh sách job bằng cursor.

Chạy:  python loi-giai/code/ch06/lg06_phan_trang.py
"""
from __future__ import annotations

import base64
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch06"))
from store import Job, JobStore, _job  # noqa: E402


class CursorSai(ValueError):
    """Cursor do client gửi lên không đọc được (đổi thành mã 400 ở tầng HTTP)."""


def ma_hoa(job: Job) -> str:
    return base64.urlsafe_b64encode(json.dumps([job.created_at, job.id]).encode()).decode()


def giai_ma(cursor: str) -> tuple[float, str]:
    try:
        luc, job_id = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        job_id.encode()  # không phải chuỗi, hoặc có surrogate, thì hỏng ngay ở đây
        return float(luc), job_id
    except (ValueError, TypeError, AttributeError, OverflowError, RecursionError) as e:
        raise CursorSai(cursor) from e


def liet_ke(store: JobStore, owner: str, cursor: str | None = None, limit: int = 20) -> tuple[list[Job], str | None]:
    """Job mới nhất trước. Trả (một trang, cursor của trang sau hoặc None)."""
    if not 1 <= limit <= 100:
        raise ValueError("limit phải từ 1 đến 100")
    sql, args = "SELECT * FROM jobs WHERE owner = ?", [owner]
    if cursor is not None:
        sql += " AND (created_at, id) < (?, ?)"  # "sau mục cuối đã thấy", không phải "bỏ qua k dòng"
        args += giai_ma(cursor)
    sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
    with store._conn() as c:
        rows = c.execute(sql, [*args, limit + 1]).fetchall()  # lấy dư một dòng để biết còn trang sau
    trang = [_job(r) for r in rows[:limit]]
    return trang, ma_hoa(trang[-1]) if len(rows) > limit else None


def demo() -> None:
    gio = [0.0]

    def them(store, ten):
        gio[0] += 1
        store.submit("an", {"ten": ten})

    with tempfile.TemporaryDirectory() as tmp:
        store = JobStore(Path(tmp) / "jobs.db", now=lambda: gio[0])
        for ten in "ABCDE":
            them(store, ten)
        trang1, sau = liet_ke(store, "an", limit=2)
        print("trang 1          :", [j.payload["ten"] for j in trang1])
        them(store, "F")  # job mới đến giữa hai lần gọi
        with store._conn() as c:
            rows = c.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 2 OFFSET 2").fetchall()
        print("trang 2 (OFFSET) :", [_job(r).payload["ten"] for r in rows])
        trang2, _ = liet_ke(store, "an", sau, limit=2)
        print("trang 2 (cursor) :", [j.payload["ten"] for j in trang2])


if __name__ == "__main__":
    demo()
