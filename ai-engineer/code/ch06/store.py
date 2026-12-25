"""Kho job trên một file SQLite, an toàn khi nhiều worker cùng tranh việc.

Chạy:  python code/ch06/store.py
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

# Số lượt trước khi bỏ cuộc. Cùng với backoff, phải đủ để sống qua một sự cố ngắn (worker.py --mo-phong).
MAX_TRIES = 8

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    owner       TEXT NOT NULL,
    idem_key    TEXT,
    payload     TEXT NOT NULL,
    status      TEXT NOT NULL,
    attempt     INTEGER NOT NULL,
    worker      TEXT,
    lease_until REAL,
    result      TEXT,
    error       TEXT,
    created_at  REAL NOT NULL,
    run_after   REAL NOT NULL DEFAULT 0,  -- chưa tới giờ này thì chưa nhận lại
    UNIQUE (owner, idem_key)
);
CREATE INDEX IF NOT EXISTS jobs_open ON jobs (created_at, id) WHERE status IN ('queued', 'running');
CREATE INDEX IF NOT EXISTS jobs_by_owner ON jobs (owner, created_at, id);
"""

# Một câu lệnh duy nhất: chọn và đánh dấu xảy ra trong cùng một lần giữ khóa ghi.
CLAIM = """
UPDATE jobs SET status = 'running', worker = ?, attempt = attempt + 1, lease_until = ?
WHERE id = (
    SELECT id FROM jobs
    WHERE status IN ('queued', 'running')
      AND CASE status WHEN 'queued' THEN run_after ELSE lease_until END <= ?
    ORDER BY created_at, id LIMIT 1
)
RETURNING *
"""

# Chỉ người đang giữ đúng lượt (worker VÀ attempt) mới được ghi.
STILL_MINE = "WHERE id = ? AND status = 'running' AND worker = ? AND attempt = ?"


class IdempotencyConflict(Exception):
    """Cùng Idempotency-Key nhưng nội dung khác."""


@dataclass(frozen=True)
class Job:
    id: str
    owner: str
    payload: dict
    status: str  # queued | running | done | failed
    attempt: int
    worker: str | None
    lease_until: float | None
    result: object
    error: str | None
    created_at: float


def _job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"], owner=row["owner"], payload=json.loads(row["payload"]), status=row["status"],
        attempt=row["attempt"], worker=row["worker"], lease_until=row["lease_until"],
        result=None if row["result"] is None else json.loads(row["result"]),
        error=row["error"], created_at=row["created_at"],
    )


def ma_hoa_ket_qua(result: object) -> str:
    """JSON mà API chắc chắn trả lại được. Ném TypeError hoặc ValueError nếu không."""
    text = json.dumps(result, ensure_ascii=False, allow_nan=False)  # NaN không phải JSON
    text.encode()  # nửa cặp surrogate không mã hóa được thành UTF-8
    return text


class JobStore:
    """Mỗi thao tác mở một kết nối riêng, nên dùng được từ nhiều luồng và nhiều tiến trình."""

    def __init__(self, path: str | Path, now=time.time):
        self.path = str(path)
        self.now = now
        with self._conn() as c:
            for lan in range(50):
                try:
                    c.execute("PRAGMA journal_mode=WAL")  # người đọc không chặn người ghi
                    break
                except sqlite3.OperationalError:  # nhiều tiến trình cùng khởi tạo một file mới
                    if lan == 49:
                        raise
                    time.sleep(0.02)
            c.executescript(SCHEMA)

    @contextlib.contextmanager
    def _conn(self):
        # isolation_level=None: mỗi câu lệnh là một transaction, trừ khi tự viết BEGIN.
        c = sqlite3.connect(self.path, isolation_level=None)
        try:
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA busy_timeout=5000")  # chờ tối đa 5 giây nếu người khác đang ghi
            yield c
        finally:
            c.close()  # "with connection" của sqlite3 không đóng kết nối

    def submit(self, owner: str, payload: dict, idem_key: str | None = None) -> Job:
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        job_id = uuid.uuid4().hex
        with self._conn() as c:
            # Ràng buộc UNIQUE quyết định ai thắng, không phải một câu SELECT kiểm tra trước.
            c.execute(
                "INSERT INTO jobs (id, owner, idem_key, payload, status, attempt, created_at)"
                " VALUES (?, ?, ?, ?, 'queued', 0, ?) ON CONFLICT (owner, idem_key) DO NOTHING",
                (job_id, owner, idem_key, body, self.now()),
            )
            if idem_key is None:
                row = c.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            else:
                row = c.execute("SELECT * FROM jobs WHERE owner = ? AND idem_key = ?", (owner, idem_key)).fetchone()
        if row["payload"] != body:
            raise IdempotencyConflict(idem_key)
        return _job(row)

    def claim(self, worker: str, lease_s: float = 30) -> Job | None:
        now = self.now()
        with self._conn() as c:
            # fetchall để câu lệnh chạy hết và commit ngay.
            rows = c.execute(CLAIM, (worker, now + lease_s, now)).fetchall()
        return _job(rows[0]) if rows else None

    def extend(self, job: Job, lease_s: float = 30) -> bool:
        """Gia hạn lease. False nghĩa là đã mất lượt: handler phải dừng."""
        with self._conn() as c:
            cur = c.execute(
                "UPDATE jobs SET lease_until = ? " + STILL_MINE,
                (self.now() + lease_s, job.id, job.worker, job.attempt),
            )
            return cur.rowcount == 1

    def finish(self, job: Job, result: object) -> bool:
        body = ma_hoa_ket_qua(result)
        with self._conn() as c:
            cur = c.execute(
                "UPDATE jobs SET status = 'done', result = ?, error = NULL, lease_until = NULL " + STILL_MINE,
                (body, job.id, job.worker, job.attempt),
            )
            return cur.rowcount == 1

    def fail(self, job: Job, error: str, max_tries: int = MAX_TRIES, cho_s: float = 0) -> bool:
        """Còn lượt thì về hàng đợi, sau cho_s giây mới được nhận lại."""
        with self._conn() as c:
            cur = c.execute(
                "UPDATE jobs SET status = CASE WHEN attempt >= ? THEN 'failed' ELSE 'queued' END,"
                " error = ?, run_after = ?, worker = NULL, lease_until = NULL " + STILL_MINE,
                (max_tries, error, self.now() + cho_s, job.id, job.worker, job.attempt),
            )
            return cur.rowcount == 1

    def get(self, job_id: str, owner: str) -> Job | None:
        # Lọc owner ngay trong câu truy vấn: job của người khác giống hệt job không tồn tại.
        with self._conn() as c:
            row = c.execute("SELECT * FROM jobs WHERE id = ? AND owner = ?", (job_id, owner)).fetchone()
        return _job(row) if row else None


def demo() -> None:
    gio = [1000.0]  # đồng hồ giả: tua được, không phải sleep
    with tempfile.TemporaryDirectory() as tmp:
        store = JobStore(Path(tmp) / "jobs.db", now=lambda: gio[0])
        a = store.submit("an", {"prompt": "tóm tắt"}, idem_key="k1")
        b = store.submit("an", {"prompt": "tóm tắt"}, idem_key="k1")
        print(f"gửi hai lần cùng khóa     : cùng một job = {a.id == b.id}")

        w1 = store.claim("w1", lease_s=30)
        print(f"w1 nhận job               : attempt={w1.attempt}")
        gio[0] += 10
        print(f"sau 10 giây, w2 xin việc  : {store.claim('w2', lease_s=30)}")
        gio[0] += 25
        w2 = store.claim("w2", lease_s=30)
        print(f"sau 35 giây, w2 xin việc  : attempt={w2.attempt}")
        print(f"w1 tỉnh lại và finish     : {store.finish(w1, 'kết quả cũ')}")
        print(f"w2 finish                 : {store.finish(w2, 'kết quả mới')}")
        print(f"kết quả được lưu          : {store.get(a.id, 'an').result}")
        print(f"binh đọc job của an       : {store.get(a.id, 'binh')}")

        with store._conn() as c:
            for ten, sql, args in [
                ("claim", CLAIM, ("w", 0, 0)),
                ("get  ", "SELECT * FROM jobs WHERE id = ? AND owner = ?", ("x", "an")),
            ]:
                ke_hoach = [r["detail"] for r in c.execute("EXPLAIN QUERY PLAN " + sql, args)]
                print(f"kế hoạch {ten}: " + " | ".join(ke_hoach))


if __name__ == "__main__":
    demo()
