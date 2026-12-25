"""Lấy mẫu log production để chấm lại: lấy dư ca đáng ngờ, rồi đánh trọng số để không bị lệch.

Lấy mẫu phân tầng: mỗi nhóm lấy ngẫu nhiên n_h trong N_h ca, nên xác suất được chọn đúng bằng
n_h/N_h và trọng số là N_h/n_h. Nhóm phải dựa trên tín hiệu có sẵn lúc ghi log (người dùng bấm
báo lỗi), không dựa trên nhãn đúng/sai vì lúc đó chưa có nhãn.

Che dữ liệu trước khi lưu. Regex sẽ bỏ sót, nên đây không thay được phân quyền và hạn lưu trữ.

Chạy:  python code/ch08/sampling.py
"""
import re

import numpy as np

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\w+])(?:\+84|0)(?:[ .-]?\d){9}(?!\d)")


def che_nhay_cam(text):
    return PHONE.sub("[SĐT]", EMAIL.sub("[EMAIL]", text))


def sample_traffic(logs, n, weights, seed):
    """Chọn khoảng n log. weights: {nhóm: hệ số ưu tiên > 0}, so với tỷ lệ tự nhiên của nhóm.

    Trả về bản sao đã che, thêm "trong_so". Nhóm nhỏ hơn phần được chia thì lấy hết,
    khi đó tổng số mẫu ít hơn n.
    """
    groups = {}
    for record in logs:
        groups.setdefault(record["nhom"], []).append(record)
    if any(weights.get(name, 0) <= 0 for name in groups):
        raise ValueError("mọi nhóm phải có hệ số > 0, nếu không sẽ không ước lượng được cả traffic")
    total = sum(weights[name] * len(rows) for name, rows in groups.items())
    rng = np.random.default_rng(seed)
    sample = []
    for name, rows in sorted(groups.items()):
        k = min(len(rows), max(1, round(n * weights[name] * len(rows) / total)))
        for i in rng.choice(len(rows), size=k, replace=False):
            sample.append({**rows[i], "noi_dung": che_nhay_cam(rows[i]["noi_dung"]), "trong_so": len(rows) / k})
    return sample


def uoc_luong_co_trong_so(sample, key="dung"):
    """Ước lượng tỷ lệ của key trên TOÀN BỘ traffic từ mẫu đã lấy."""
    return float(np.average([r[key] for r in sample], weights=[r["trong_so"] for r in sample]))


def make_logs(n=10_000, seed=0):
    """Log GIẢ LẬP: 5% bị người dùng báo lỗi; nhóm đó đúng khoảng 40%, còn lại khoảng 95%."""
    rng = np.random.default_rng(seed)
    logs = []
    for i in range(n):
        bao_loi = rng.random() < 0.05
        logs.append({
            "nhom": "bao_loi" if bao_loi else "binh_thuong",
            "noi_dung": f"Yêu cầu {i}: liên hệ user{i}@example.com hoặc 0900 000 000",
            "dung": bool(rng.random() < (0.40 if bao_loi else 0.95)),
        })
    return logs


def main():
    logs = make_logs()
    truth = np.mean([r["dung"] for r in logs])
    weights = {"bao_loi": 19, "binh_thuong": 1}
    sample = sample_traffic(logs, 400, weights, seed=1)
    flagged = sum(r["nhom"] == "bao_loi" for r in sample)
    print(f"Log GIẢ LẬP: {len(logs)} ca, {sum(r['nhom'] == 'bao_loi' for r in logs)} ca bị báo lỗi.")
    print(f"Mẫu {len(sample)} ca, trong đó {flagged} ca bị báo lỗi (lấy dư).")
    print(f"ví dụ sau khi che: {sample[0]['noi_dung']}")
    print(f"\ntỷ lệ đúng thật trên toàn traffic : {truth:.4f}")
    print(f"trung bình thô của mẫu (lệch)     : {np.mean([r['dung'] for r in sample]):.4f}")
    print(f"ước lượng có trọng số             : {uoc_luong_co_trong_so(sample):.4f}")

    raw, weighted, uniform = [], [], []
    for seed in range(200):
        s = sample_traffic(logs, 400, weights, seed)
        raw.append(np.mean([r["dung"] for r in s]))
        weighted.append(uoc_luong_co_trong_so(s))
        even = sample_traffic(logs, 400, {"bao_loi": 1, "binh_thuong": 1}, seed)
        uniform.append(uoc_luong_co_trong_so(even))
    print("\nLặp 200 lần lấy mẫu:")
    print(f"thô         : trung bình {np.mean(raw):.4f}, độ lệch chuẩn {np.std(raw):.4f}")
    print(f"có trọng số : trung bình {np.mean(weighted):.4f}, độ lệch chuẩn {np.std(weighted):.4f}")
    print(f"không lấy dư (phân tầng theo tỷ lệ): trung bình {np.mean(uniform):.4f}, độ lệch chuẩn {np.std(uniform):.4f}")


if __name__ == "__main__":
    main()
