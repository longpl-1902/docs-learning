"""Bài 5: hủy job an toàn, không sửa code chương.

Chạy:  python loi-giai/code/ch06/lg06_huy.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch06"))
from store import Job, JobStore  # noqa: E402


class KhoCoHuy(JobStore):
    def cancel(self, job_id: str, owner: str) -> bool:
        """Hủy job chưa kết thúc của chính mình. Một câu UPDATE, nên không chen ngang được."""
        with self._conn() as c:
            cur = c.execute(
                "UPDATE jobs SET status = 'cancelled', worker = NULL, lease_until = NULL"
                " WHERE id = ? AND owner = ? AND status IN ('queued', 'running')",
                (job_id, owner),
            )
            return cur.rowcount == 1

    def con_giu_viec(self, job: Job) -> bool:
        """Handler gọi giữa các bước: False thì dừng lại."""
        hien_tai = self.get(job.id, job.owner)
        return hien_tai is not None and (hien_tai.status, hien_tai.attempt) == ("running", job.attempt)


def demo() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = KhoCoHuy(Path(tmp) / "jobs.db")
        job_id = store.submit("an", {"buoc": 5}).id
        job = store.claim("w1")
        da_lam = 0
        for _ in range(job.payload["buoc"]):
            if not store.con_giu_viec(job):
                break
            da_lam += 1
            if da_lam == 2:
                print("binh hủy job của an :", store.cancel(job_id, "binh"))
                print("an hủy job          :", store.cancel(job_id, "an"))
        print("số bước đã làm      :", da_lam)
        print("worker finish       :", store.finish(job, "xong"))
        print("trạng thái cuối     :", store.get(job_id, "an").status)
        print("worker khác xin việc:", store.claim("w2"))


if __name__ == "__main__":
    demo()
