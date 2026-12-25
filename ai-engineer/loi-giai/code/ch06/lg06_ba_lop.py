"""Bài 6: ba lớp cùng thử 3 lần thành 27 lần gọi, và hai cách sửa.

Chạy:  python loi-giai/code/ch06/lg06_ba_lop.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch06"))
from retry import LoiHTTP, nen_thu_lai, retry_call  # noqa: E402


def dem_lan_goi(so_lan_moi_lop: list[int], ngan_sach: int | None = None) -> int:
    """Dịch vụ đáy luôn trả 503. Đếm số lần nó bị gọi cho MỘT yêu cầu của người dùng."""
    goi = [0]
    con_lai = [ngan_sach]

    def day():
        goi[0] += 1
        raise LoiHTTP(503)

    def duoc_thu_lai(e: Exception) -> bool:
        if not nen_thu_lai(e):
            return False
        if con_lai[0] is None:
            return True
        if con_lai[0] == 0:
            return False
        con_lai[0] -= 1  # mọi lớp rút chung một ngân sách
        return True

    fn = day
    for tries in so_lan_moi_lop:
        fn = lambda trong=fn, t=tries: retry_call(trong, tries=t, sleep=lambda s: None, is_retryable=duoc_thu_lai)
    try:
        fn()
    except LoiHTTP:
        pass
    return goi[0]


if __name__ == "__main__":
    print("ba lớp, mỗi lớp 3 lần     :", dem_lan_goi([3, 3, 3]))
    print("chỉ một lớp được thử lại  :", dem_lan_goi([1, 1, 3]))
    print("ba lớp, ngân sách chung 2 :", dem_lan_goi([3, 3, 3], ngan_sach=2))
