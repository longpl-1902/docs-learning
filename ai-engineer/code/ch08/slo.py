"""SLO, error budget và cảnh báo theo tốc độ đốt ngân sách (burn rate) với nhiều cửa sổ.

Burn rate 1 nghĩa là tiêu vừa hết ngân sách đúng lúc hết kỳ. Một luật chỉ kêu khi CẢ cửa sổ dài
(đủ bằng chứng) lẫn cửa sổ ngắn (vẫn đang xảy ra) cùng vượt ngưỡng. Bộ ngưỡng dưới đây theo
Google SRE Workbook, cho kỳ 30 ngày.

Chạy:  python code/ch08/slo.py
"""
import numpy as np

RULES = [  # (tên, cửa sổ dài, cửa sổ ngắn, ngưỡng burn rate); cửa sổ tính bằng phút
    ("page nhanh (1h & 5m)", 60, 5, 14.4),
    ("page chậm (6h & 30m)", 360, 30, 6.0),
    ("ticket (3d & 6h)", 3 * 1440, 360, 1.0),
]
DAY = 1440


def error_budget(slo, days):
    """Số phút được phép hỏng hoàn toàn trong kỳ."""
    return (1 - slo) * days * DAY


def burn_rate(bad, total, slo):
    """Tỷ lệ lỗi chia cho tỷ lệ lỗi cho phép. Không có request thì coi là 0."""
    return 0.0 if total == 0 else (bad / total) / (1 - slo)


def budget_used(burn, hours, days=30):
    """Phần ngân sách của kỳ bị tiêu nếu đốt ở tốc độ burn trong số giờ đó."""
    return burn * hours / (days * 24)


def multiwindow_alert(bad, total, slo, rules=RULES):
    """bad, total: số request theo từng phút, phút cuối là hiện tại. Trả về tên các luật đang kêu."""
    def burn(window):
        return burn_rate(np.sum(bad[-window:]), np.sum(total[-window:]), slo)

    return [name for name, long, short, limit in rules if burn(long) >= limit and burn(short) >= limit]


def main():
    slo, per_minute = 0.999, 1000
    print(f"SLO {slo:.1%}, kỳ 30 ngày: ngân sách {error_budget(slo, 30):.1f} phút hỏng hoàn toàn")
    print(f"burn 14.4 trong 1 giờ tiêu {budget_used(14.4, 1):.1%} ngân sách 30 ngày")

    healthy = 3 * DAY  # 3 ngày khỏe mạnh trước khi có chuyện, để cửa sổ dài có đủ dữ liệu
    length = healthy + 3 * DAY
    total = np.full(length, per_minute)
    incident = np.zeros(length)
    incident[healthy:healthy + 10] = 0.5 * per_minute
    leak = np.zeros(length)
    leak[healthy:] = 0.002 * per_minute

    for title, bad in (("Sự cố ngắn mạnh: lỗi 50% trong 10 phút", incident),
                       ("Rò rỉ chậm: lỗi 0.2% liên tục 3 ngày", leak)):
        fired = {name: [] for name, *_ in RULES}
        for now in range(healthy, length):
            for name in multiwindow_alert(bad[: now + 1], total[: now + 1], slo):
                fired[name].append(now - healthy + 1)
        used = bad.sum() / total[0] / error_budget(slo, 30)
        print(f"\n== {title}")
        print(f"ngân sách 30 ngày đã tiêu: {used:.1%}")
        for name, minutes in fired.items():
            when = f"kêu ở phút {minutes[0]}, kêu lần cuối ở phút {minutes[-1]}" if minutes else "không kêu"
            print(f"  {name:<22} {when}")


if __name__ == "__main__":
    main()
