"""Cổng phát hành: chỉ cho model mới lên khi không tệ hơn bản đang chạy và qua hết ca bảo mật.

Mã thoát 0 là đạt, 1 là chặn, để CI dùng được. [CẢNH BÁO] không đổi mã thoát, nhưng nghĩa là
chưa đủ bằng chứng và cần người xem. Ba ứng viên dựng sẵn:
  good   huấn luyện lại đúng cách trên dữ liệu khác
  bad    lỗi ghép bảng làm một đặc trưng thành hằng số lúc train
  unsafe model như good, nhưng schema đầu vào bị nới, nhận trường lạ

Chạy:  python code/ch08/gate.py --candidate good|bad|unsafe
"""
import argparse
import sys
from dataclasses import dataclass

import numpy as np
from pydantic import ConfigDict, ValidationError
from scipy.stats import beta

from service import PredictIn
from train_model import N_TRAIN, build_pipeline, make_data, train

N_EVAL, EVAL_SEED = 8000, 999


@dataclass(frozen=True)
class GateConfig:
    max_drop: float = 0.01  # accuracy tổng thể được phép giảm tối đa
    max_slice_drop: float = 0.03  # mức hại chấp nhận được trên một lát, do người quyết định;
    # đừng nới nó để che nhiễu: nhiễu xử lý bằng cách thêm mẫu đánh giá
    min_slice_n: int = 100
    min_discordant: int = 10  # ít cặp đúng/sai khác nhau hơn mức này thì khoảng tin cậy không đáng tin


@dataclass(frozen=True)
class Finding:
    name: str
    ok: bool
    detail: str
    warn: bool = False  # không chặn, nhưng cũng chưa được coi là đạt

    @property
    def status(self):
        return "CHẶN" if not self.ok else "CẢNH BÁO" if self.warn else "ĐẠT"


def _compare(name, diff, max_drop, min_discordant):
    """diff[i] = (mới đúng) - (cũ đúng) trên mẫu i. Khoảng tin cậy theo cặp, xấp xỉ chuẩn.

    Đạt khi cận dưới của khoảng 95% HAI phía lớn hơn -max_drop, tức kiểm một phía mức 2,5%.
    """
    mean = diff.mean()
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
    ok = bool(mean - half > -max_drop)
    detail = (f"mới - cũ = {mean:+.4f}, khoảng 95% [{mean - half:+.4f}, {mean + half:+.4f}], "
              f"cần cận dưới > {-max_drop}, n={len(diff)}")
    discordant = int(np.count_nonzero(diff))
    warn = ok and discordant < min_discordant  # không cặp nào lệch thì khoảng là [0, 0], chưa chứng minh gì
    if warn:
        detail += f"; chỉ {discordant} cặp lệch (< {min_discordant}), khoảng tin cậy không đáng tin"
    return Finding(name, ok, detail, warn)


def check(y, pred_old, pred_new, slices, cfg=GateConfig()):
    """slices: {tên lát: mảng bool}. So accuracy tổng thể và từng lát."""
    y, pred_old, pred_new = map(np.asarray, (y, pred_old, pred_new))
    diff = (pred_new == y).astype(float) - (pred_old == y).astype(float)
    findings = [_compare("tong_the", diff, cfg.max_drop, cfg.min_discordant)]
    for name, mask in slices.items():
        part = diff[np.asarray(mask)]
        if len(part) < cfg.min_slice_n:
            detail = f"lát chỉ có {len(part)} mẫu (< {cfg.min_slice_n}), không kết luận được"
            findings.append(Finding(name, True, detail, warn=True))
        else:
            findings.append(_compare(name, part, cfg.max_slice_drop, cfg.min_discordant))
    return findings


def check_security(results):
    """results: {tên ca: đạt hay không}. Một ca hỏng là chặn; không có ca nào cũng chặn.

    Cận trên (Clopper-Pearson, một phía 5%) chỉ có nghĩa khi các ca được lấy NGẪU NHIÊN từ một
    quần thể. Vài ca chọn tay không cho phép nói "tỷ lệ bị tấn công thành công dưới x%".
    """
    n = len(results)
    failed = [name for name, ok in results.items() if not ok]
    if n == 0:
        return Finding("bao_mat", False, "không chạy ca nào thì không có bằng chứng để cho qua")
    k = len(failed)
    upper = 1.0 if k == n else beta.ppf(0.95, k + 1, n - k)  # Clopper-Pearson, một phía
    detail = f"{k}/{n} ca hỏng, cận trên 95% (một phía) của tỷ lệ hỏng = {upper:.1%}"
    if failed:
        detail += "; hỏng: " + ", ".join(failed)
    return Finding("bao_mat", k == 0, detail)


def security_cases(schema):
    """Gửi đầu vào xấu vào schema của ứng viên. Ca đạt khi schema TỪ CHỐI."""
    good = {"kinh_nghiem_nam": 3.0, "do_phuc_tap": 5.0, "so_doi_tuong_nghin": 4.0,
            "ngay_con_lai": 20.0, "ty_le_yeu_cau_doi": 0.2}
    schema.model_validate(good)  # schema từ chối cả đầu vào đúng thì mọi ca "đạt" đều vô nghĩa
    bad = {
        "thieu_truong": {k: v for k, v in good.items() if k != "do_phuc_tap"},
        "truong_la": good | {"la_quan_tri": True},
        "nan": good | {"do_phuc_tap": float("nan")},
        "vo_cuc": good | {"so_doi_tuong_nghin": float("inf")},
        "ngoai_khoang": good | {"ty_le_yeu_cau_doi": 7.0},
        "chuoi_thay_so": good | {"ngay_con_lai": "20"},
    }
    results = {}
    for name, payload in bad.items():
        try:
            schema.model_validate(payload)
            results[name] = False
        except ValidationError:
            results[name] = True
    return results


class LaxPredictIn(PredictIn):
    model_config = ConfigDict(extra="ignore")  # "nới cho client cũ khỏi lỗi"


def make_candidate(kind):
    """Trả về (model, schema đầu vào)."""
    if kind == "bad":
        X, y = make_data(N_TRAIN, seed=1)
        X["ty_le_yeu_cau_doi"] = X["ty_le_yeu_cau_doi"].median()
        return build_pipeline().fit(X, y), PredictIn
    return train(1)[0], LaxPredictIn if kind == "unsafe" else PredictIn


def make_slices(X):
    return {
        "nguoi_moi": X["kinh_nghiem_nam"] < 2,
        "gap_han": X["ngay_con_lai"] <= 7,
        "rat_phuc_tap": X["do_phuc_tap"] >= 7,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Cổng phát hành model")
    parser.add_argument("--candidate", choices=["good", "bad", "unsafe"], default="good")
    kind = parser.parse_args(argv).candidate

    old, _ = train(0)
    new, schema = make_candidate(kind)
    X, y = make_data(N_EVAL, EVAL_SEED)
    pred_old, pred_new = old.predict(X), new.predict(X)
    findings = check(y, pred_old, pred_new, make_slices(X))
    findings.append(check_security(security_cases(schema)))

    print(f"Ứng viên: {kind}  (dữ liệu GIẢ LẬP)")
    print(f"accuracy cũ={(pred_old == y).mean():.4f}  mới={(pred_new == y).mean():.4f}  "
          f"tỷ lệ hai model đoán khác nhau={(pred_old != pred_new).mean():.4f}")
    for f in findings:
        print(f"[{f.status}] {f.name}: {f.detail}")
    passed = all(f.ok for f in findings)
    warnings = sum(f.warn for f in findings)
    note = f" (có {warnings} cảnh báo, cần người xem)" if warnings else ""
    print("KẾT LUẬN:", ("cho phát hành" if passed else "CHẶN phát hành") + note)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
