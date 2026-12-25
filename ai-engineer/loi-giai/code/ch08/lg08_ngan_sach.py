"""Bài 1: ngân sách lỗi 99,5% trong 28 ngày.

Chạy:  python loi-giai/code/ch08/lg08_ngan_sach.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code" / "ch08"))
from slo import budget_used, burn_rate, error_budget

SLO, DAYS = 0.995, 28


def main():
    budget = error_budget(SLO, DAYS)
    print(f"ngân sách: (1 - {SLO}) x {DAYS} x 1440 = {budget:.1f} phút hỏng hoàn toàn")
    print(f"tính theo request, 3 triệu request mỗi kỳ: được hỏng {(1 - SLO) * 3_000_000:.0f} request")
    burn = burn_rate(bad=2, total=100, slo=SLO)
    print(f"lỗi 2%: burn rate = {burn:.1f}, hết ngân sách sau {DAYS / burn:.1f} ngày")
    print(f"burn rate 14.4 trong 1 giờ, kỳ {DAYS} ngày: tiêu {budget_used(14.4, 1, DAYS):.2%}")


if __name__ == "__main__":
    main()
